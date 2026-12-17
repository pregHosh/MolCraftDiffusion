"""Flow-matching transport of MDGen: the GVP path, the loss and the samplers.

Follows ``mdgen/transport`` (MIT; notice in ``LICENSE``), itself the SiT
codebase (Ma et al., 2024, https://github.com/willisma/SiT) restricted to the
only configuration MDGen uses: velocity prediction on the trigonometric
("GVP") path with ``t ~ U(0, 1)``.

Path
----
``x_t = sin(pi t / 2) x_1 + cos(pi t / 2) x_0`` with ``x_0 ~ N(0, I)`` the
noise and ``x_1`` the data, so ``t = 0`` is noise and ``t = 1`` is data, and
the target velocity is ``u_t = d x_t / d t``. The loss is the squared error
averaged over the unmasked entries of each sample.

Samplers
--------
- :func:`sample_euler` is a fixed-step left Euler on ``linspace(0, 1, N)``
  (the design variant: 49 steps for ``N = 50``), via the platform's
  :func:`~MolecularDiffusion.modules.models.goflow.flow.euler_integrate`.
- :func:`sample_dopri5` is an adaptive Dormand-Prince 5(4) integrator written
  here (torchdiffeq is not a dependency). It differs from ``torchdiffeq``'s
  ``dopri5`` as called by upstream in ways that change the numbers but not
  the method: the embedded error estimate is Hairer's (as in scipy's
  ``RK45``; torchdiffeq uses Shampine's), the step controller is the textbook
  one (safety 0.9, growth at most 10x, shrink at most 5x), the last step is
  clamped to land on ``t = 1`` instead of interpolating a dense output, and
  only ``x(1)`` is returned. ``atol = 1e-6`` and ``rtol = 1e-3`` are upstream's
  tolerances, with the RMS norm over the whole state tensor.
  ``num_steps`` has no meaning here; it only sets the Euler grid.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional

from MolecularDiffusion.modules.models.goflow.flow import euler_integrate
from MolecularDiffusion.modules.models.mdgen.dirichlet import (
    NUM_CLASSES,
    t_to_alpha,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_HALF_PI = math.pi / 2
_MAX_STEPS = 2000
_SAFETY = 0.9
_MAX_GROWTH = 10.0
_MAX_SHRINK = 0.2
_EXPONENT = 1.0 / 5.0

# Dormand-Prince 5(4): nodes, stage coefficients, 5th-order weights and the
# error weights (5th minus Hairer's 4th-order solution; same as scipy RK45).
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_B = _A[6]
_E = (
    71 / 57600,
    0.0,
    -71 / 16695,
    71 / 1920,
    -17253 / 339200,
    22 / 525,
    -1 / 40,
)


def mean_flat(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean over all non-batch dimensions.

    Args:
        x: ``(B, *)`` values.
        mask: ``(B, *)`` weights (1 where ``x`` counts).

    Returns:
        ``(B,)`` means ``sum(x * mask) / sum(mask)`` per sample.
    """
    dims = list(range(1, x.dim()))
    return torch.sum(x * mask, dim=dims) / torch.sum(mask, dim=dims)


def gvp_path(
    t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Point and velocity of the trigonometric path.

    Args:
        t: ``(B,)`` times in ``[0, 1]``.
        x0: ``(B, *)`` noise.
        x1: ``(B, *)`` data.

    Returns:
        ``(x_t, u_t)`` with ``x_t = sin(pi t / 2) x1 + cos(pi t / 2) x0`` and
        ``u_t`` its time derivative.
    """
    t = t.view(t.shape[0], *([1] * (x1.dim() - 1)))
    angle = t * _HALF_PI
    alpha, d_alpha = torch.sin(angle), _HALF_PI * torch.cos(angle)
    sigma, d_sigma = torch.cos(angle), -_HALF_PI * torch.sin(angle)
    return alpha * x1 + sigma * x0, d_alpha * x1 + d_sigma * x0


def training_losses(  # noqa: PLR0913 - mirrors the upstream call
    model: Callable[..., torch.Tensor],
    x1: torch.Tensor,
    loss_mask: torch.Tensor,
    model_kwargs: dict[str, Any],
    *,
    aatype1: torch.Tensor | None = None,
    design: bool = False,
    alpha_max: float = 8.0,
    discrete_loss_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Velocity loss of one batch (and the sequence loss for design).

    Args:
        model: The network, ``model(x_t, t, **model_kwargs)``.
        x1: ``(B, T, L, D)`` data tokens, without the simplex channels.
        loss_mask: ``(B, T, L, D)`` 1 where the velocity is supervised.
        model_kwargs: Conditioning arguments of the network.
        aatype1: ``(B, L)`` true residue types (design).
        design: Also sample a Dirichlet state for the sequence and add the
            cross-entropy of the predicted logits.
        alpha_max: Dirichlet concentration at ``t = 1`` (design).
        discrete_loss_weight: Weight of the cross-entropy against the
            velocity loss (design).

    Returns:
        A dict with ``loss`` ``(B,)`` (the training objective), ``t``,
        ``pred``, and for design ``loss_continuous``, ``loss_discrete`` and
        ``logits``.

    Raises:
        ValueError: If ``design`` is set without ``aatype1``.
    """
    t = torch.rand((x1.shape[0],)).to(x1)
    x0 = torch.randn_like(x1)
    xt, ut = gvp_path(t, x0, x1)
    seq = None
    if design:
        if aatype1 is None:
            msg = "design training needs aatype1"
            raise ValueError(msg)
        one_hot = functional.one_hot(aatype1, num_classes=NUM_CLASSES)
        alphas, _ = t_to_alpha(t, alpha_max)
        alphas = 1 + one_hot * (alphas[:, None, None] - 1)
        x_d = torch.distributions.Dirichlet(alphas).sample()
        x_d = x_d[:, None].expand(-1, xt.shape[1], -1, -1)
        xt = torch.cat([xt, x_d], dim=-1)
        seq = aatype1[:, None, :].expand(-1, xt.shape[1], -1)
    output = model(xt, t, **model_kwargs)
    terms: dict[str, torch.Tensor] = {"t": t}
    if seq is not None:
        logits = output[..., -NUM_CLASSES:]
        output = output[..., :-NUM_CLASSES]
    terms["pred"] = output
    terms["loss"] = mean_flat((output - ut) ** 2, loss_mask)
    if seq is not None:
        loss_d = functional.cross_entropy(
            logits.reshape(-1, NUM_CLASSES), seq.reshape(-1)
        )
        terms["loss_continuous"] = terms["loss"]
        terms["loss"] = (
            loss_d * discrete_loss_weight
            + (1 - discrete_loss_weight) * terms["loss"]
        )
        terms["loss_discrete"] = loss_d
        terms["logits"] = logits
    return terms


def sample_euler(
    ode_func: Callable[[Any, torch.Tensor], torch.Tensor],
    x_init: torch.Tensor,
    num_steps: int = 50,
) -> torch.Tensor:
    """Left-Euler integration from ``t = 0`` to ``t = 1`` on a uniform grid.

    Args:
        ode_func: ``(t, x) -> dx/dt`` with ``t`` a 0-d tensor.
        x_init: State at ``t = 0``.
        num_steps: Grid points of ``linspace(0, 1, num_steps)`` (so
            ``num_steps - 1`` steps), upstream's ``num_steps`` default 50.

    Returns:
        The state at ``t = 1``.
    """
    grid = torch.linspace(0, 1, num_steps, device=x_init.device)
    return euler_integrate(ode_func, x_init, grid)


def _rms(x: torch.Tensor) -> float:
    """Root mean square of all entries.

    Args:
        x: Any tensor.

    Returns:
        The RMS as a Python float.
    """
    return float(x.pow(2).mean().sqrt())


def _initial_step(
    ode_func: Callable[[float, torch.Tensor], torch.Tensor],
    y0: torch.Tensor,
    f0: torch.Tensor,
    t0: float,
    scale: torch.Tensor,
) -> float:
    """Pick the first step size (Hairer, Norsett, Wanner II.4).

    Args:
        ode_func: ``(t, x) -> dx/dt``.
        y0: Initial state.
        f0: ``ode_func(t0, y0)``.
        t0: Initial time.
        scale: ``atol + rtol * |y0|``.

    Returns:
        A first step size.
    """
    d0, d1 = _rms(y0 / scale), _rms(f0 / scale)
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1  # noqa: PLR2004
    f1 = ode_func(t0 + h0, y0 + h0 * f0)
    d2 = _rms((f1 - f0) / scale) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:  # noqa: PLR2004
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** _EXPONENT
    return min(100 * h0, h1)


def sample_dopri5(  # noqa: PLR0913 - integrator settings
    ode_func: Callable[[float, torch.Tensor], torch.Tensor],
    x_init: torch.Tensor,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-3,
    t0: float = 0.0,
    t1: float = 1.0,
    max_steps: int = _MAX_STEPS,
) -> torch.Tensor:
    """Adaptive Dormand-Prince 5(4) integration from ``t0`` to ``t1``.

    Args:
        ode_func: ``(t, x) -> dx/dt`` with ``t`` a Python float.
        x_init: State at ``t0``.
        atol: Absolute tolerance.
        rtol: Relative tolerance.
        t0: Start time.
        t1: End time.
        max_steps: Accepted plus rejected steps before giving up.

    Returns:
        The state at ``t1``.

    Raises:
        RuntimeError: If the step budget is exhausted or the step
            collapses.
    """
    y = x_init
    t = t0
    f = ode_func(t, y)
    h = _initial_step(ode_func, y, f, t, atol + rtol * y.abs())
    for _ in range(max_steps):
        last = h >= t1 - t
        h = t1 - t if last else h
        ks = [f]
        incr = 0 * f
        for stage in range(1, 7):
            incr = sum(
                (a * k for a, k in zip(_A[stage], ks, strict=True)), 0 * f
            )
            ks.append(ode_func(t + _C[stage] * h, y + h * incr))
        y_new = y + h * incr
        err = h * sum((e * k for e, k in zip(_E, ks, strict=True)), 0 * f)
        tol = atol + rtol * torch.maximum(y.abs(), y_new.abs())
        ratio = _rms(err / tol)
        accepted = ratio <= 1.0
        if accepted:
            y, f, t = y_new, ks[6], (t1 if last else t + h)
            if last:
                return y
        grow = _MAX_GROWTH if ratio == 0.0 else _SAFETY * ratio**-_EXPONENT
        h *= max(_MAX_SHRINK, min(grow, _MAX_GROWTH if accepted else 1.0))
        if h < 1e-12 * max(1.0, abs(t)):
            msg = f"dopri5 step size collapsed at t={t}"
            raise RuntimeError(msg)
    msg = f"dopri5 needed more than {max_steps} steps (t={t})"
    raise RuntimeError(msg)
