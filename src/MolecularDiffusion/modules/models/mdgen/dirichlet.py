"""Dirichlet flow matching for the sequence (design) head of MDGen.

Ported from ``mdgen/utils.py`` (``simplex_proj``,
``DirichletConditionalFlow``), ``mdgen/transport/transport.py``
(``t_to_alpha``) and the second half of
``LatentMDGenModel.forward_inference`` (MIT; notice in ``LICENSE``). The
method is Dirichlet Flow Matching (Stark et al., 2024, arXiv:2402.05841):
residue identities live on the 20-simplex, the probability path at time ``t``
is ``Dirichlet(1 + (alpha(t) - 1) * one_hot)`` with ``alpha`` growing linearly
from 1 to ``alpha_max``, and the network predicts class logits from which the
flow is built analytically.

The conditional-flow factor is evaluated on the CPU with scipy
(regularised incomplete beta functions tabulated on a ``alpha`` grid), so the
design model needs scipy; it is a core dependency of the platform.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from scipy import special  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

NUM_CLASSES = 20
_ATOL = 1e-4
_N_BS = 1000


def t_to_alpha(
    t: torch.Tensor, alpha_max: float
) -> tuple[torch.Tensor, float]:
    """Concentration of the Dirichlet path at time ``t``.

    Args:
        t: Time in ``[0, 1]``.
        alpha_max: Concentration at ``t = 1``.

    Returns:
        ``(alpha(t), d alpha / d t)``, where
        ``alpha(t) = 1 + t (alpha_max - 1)``.
    """
    return 1 * (1 - t) + t * alpha_max, alpha_max - 1


def simplex_proj(seq: torch.Tensor) -> torch.Tensor:
    """Project the last axis onto the probability simplex.

    Algorithm of Wang and Carreira-Perpinan (arXiv:1309.1541).

    Args:
        seq: ``(*, K)`` vectors.

    Returns:
        ``(*, K)`` non-negative vectors summing to one.
    """
    y = seq.reshape(-1, seq.shape[-1])
    n, k = y.shape
    x, _ = torch.sort(y, dim=-1, descending=True)
    x_cumsum = torch.cumsum(x, dim=-1) - 1
    div_seq = torch.arange(1, k + 1, dtype=y.dtype, device=y.device)
    xtmp = x_cumsum / div_seq.unsqueeze(0)
    greater_than_xtmp = (x > xtmp).sum(dim=1, keepdim=True)
    row_indices = torch.arange(n, dtype=torch.long, device=y.device)
    selected = xtmp[row_indices.unsqueeze(1), greater_than_xtmp - 1]
    return torch.max(y - selected, torch.zeros_like(y)).view(seq.shape)


class DirichletConditionalFlow:
    """Tabulated conditional flow factor of the Dirichlet path.

    ``c_factor`` is the scalar that turns the class posterior into a flow on
    the simplex (Dirichlet FM, appendix); it needs the derivative of the
    regularised incomplete beta function with respect to ``alpha``, which is
    tabulated once on ``alphas`` by finite differences.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        alpha_min: float = 1.0,
        alpha_max: float = 100.0,
        alpha_spacing: float = 0.01,
    ) -> None:
        """Tabulate the beta CDF over ``alpha`` and the simplex coordinate.

        Args:
            num_classes: Simplex dimension ``K``.
            alpha_min: Smallest concentration.
            alpha_max: Largest concentration.
            alpha_spacing: Grid step of the concentration.
        """
        self.alphas = np.arange(
            alpha_min, alpha_max + alpha_spacing, alpha_spacing
        )
        self.bs = np.linspace(0, 1, _N_BS)
        beta_cdfs = special.betainc(
            self.alphas[:, None], num_classes - 1, self.bs[None, :]
        )
        self.beta_cdfs_derivative = np.diff(beta_cdfs, axis=0) / alpha_spacing
        self.alpha_spacing = alpha_spacing
        self.num_classes = num_classes

    def c_factor(self, bs: np.ndarray, alpha: float) -> np.ndarray:
        """Flow factor at points ``bs`` of the simplex for ``alpha``.

        Entries where the Dirichlet density under- or overflows are set to 0,
        as upstream does ("the c factor is 0 near the edge of the simplex for
        high alpha"). Arithmetic keeps the dtype of ``bs`` (float32 for model
        activations), matching upstream's float32 underflow behaviour.

        Args:
            bs: ``(*, K)`` points on the simplex.
            alpha: Concentration (a Python float).

        Returns:
            ``(*, K)`` float64 factors.
        """
        k = self.num_classes
        beta = bs.dtype.type(special.beta(alpha, k - 1))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            beta_div = np.where(bs < 1, beta / ((1 - bs) ** (k - 1)), 0)
            powered = bs ** (alpha - 1)
            beta_div_full = np.where(powered > 0, beta_div / powered, 0)
            i_func = self.beta_cdfs_derivative[
                np.argmin(np.abs(alpha - self.alphas))
            ]
            interp = -np.interp(bs, self.bs, i_func)
            return interp * beta_div_full


def dirichlet_flow(  # noqa: PLR0913 - the flow needs all of these
    x_discrete: torch.Tensor,
    logits: torch.Tensor,
    t: torch.Tensor,
    condflow: DirichletConditionalFlow,
    *,
    alpha_max: float,
    temp: float = 1.0,
    allow_nan_cfactor: bool = False,
) -> torch.Tensor:
    """Velocity of the simplex coordinates from the predicted logits.

    Args:
        x_discrete: ``(B, T, L, K)`` current simplex state.
        logits: ``(B, T, L, K)`` network class logits.
        t: ``(B,)`` time (all equal).
        condflow: The tabulated conditional flow.
        alpha_max: Concentration at ``t = 1``.
        temp: Softmax temperature of the logits.
        allow_nan_cfactor: Replace NaN factors by 0 instead of raising.

    Returns:
        ``(B, T, L, K)`` velocity.

    Raises:
        RuntimeError: If the factor is NaN and ``allow_nan_cfactor`` is off.
    """
    ones = torch.ones_like(x_discrete[..., 0])
    if (
        not torch.allclose(x_discrete.sum(-1), ones, atol=_ATOL)
        or not (x_discrete >= 0).all()
    ):
        logger.warning(
            "Simplex state is off the simplex (min %s, %d negative entries).",
            x_discrete.min().item(),
            int((x_discrete < 0).sum()),
        )
    flow_probs = torch.softmax(logits / temp, -1)
    if (
        not torch.allclose(
            flow_probs.sum(-1), torch.ones_like(flow_probs[..., 0]), atol=_ATOL
        )
        or not (flow_probs >= 0).all()
    ):
        logger.warning("Class probabilities are off the simplex; projecting.")
        flow_probs = simplex_proj(flow_probs)

    alpha_t, dalpha_dt = t_to_alpha(t[0], alpha_max)
    alpha = float(alpha_t.item())
    if alpha > alpha_max:
        alpha = alpha_max - condflow.alpha_spacing
    c_factor = torch.from_numpy(
        condflow.c_factor(x_discrete.cpu().numpy(), alpha)
    ).to(x_discrete)
    if torch.isnan(c_factor).any():
        msg = (
            "NaN conditional flow factor "
            f"(state min {x_discrete.min().item()}, "
            f"probability min {flow_probs.min().item()})"
        )
        if not allow_nan_cfactor:
            raise RuntimeError(msg)
        logger.warning("%s; setting to 0", msg)
        c_factor = torch.nan_to_num(c_factor)

    eye = torch.eye(x_discrete.shape[-1]).to(x_discrete)
    cond_flows = (eye - x_discrete.unsqueeze(-1)) * c_factor.unsqueeze(-2)
    return (flow_probs.unsqueeze(-2) * cond_flows).sum(-1) * dalpha_dt
