"""Coordinate flow matching for LDDM (``lddm/model/flows.py``, b561661d).

Independent-coupling CFM with a Gaussian prior centred at the pocket centre
of mass: ``z_t = z0 + t (z1 - z0)``, target velocity ``(z1 - z_t) / (1 - t)``
divided by a fixed ``scale`` (2.7, the std of the difference of two unit
Gaussians plus the data spread), L1 or L2 loss, and an optional Gaussian
SDE during sampling (``noise_scale``; FK-Flow Appendix A.3).

ponytail: only the linear scheduler, ``predict_final=False`` and
``learn_scaled=False`` are ported: both released checkpoints train with
exactly that (``simulation_params.scheduler_x: None``). Add the other
schedulers when a checkpoint needs them.
"""

from __future__ import annotations

import math

import torch
from torch_scatter import scatter_add, scatter_mean


class CoordICFM:
    """Linear-schedule CFM over 3D coordinates."""

    dim = 3
    _SCALE = 2.7

    def __init__(
        self,
        loss_type: str | None = None,
        prior_scale: float = 1.0,
        sigma: float | None = None,
        noise_scale: float | None = None,
        scheduler_args: dict | None = None,
        predict_final: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        if scheduler_args and scheduler_args.get("type", "linear") != "linear":
            msg = "only the linear coordinate scheduler is ported"
            raise NotImplementedError(msg)
        if predict_final:
            msg = "predict_final is not ported"
            raise NotImplementedError(msg)
        self.sigma = sigma
        self.loss_type = loss_type
        self.prior_scale = prior_scale
        self.noise_scale = noise_scale
        # std of (z1 - z0) with a scaled prior; keeps targets ~unit scale
        self.scale = math.sqrt(prior_scale**2 - 1 + self._SCALE**2)
        self.last_com: torch.Tensor | None = None  # prior mean (score term)

    # kappa(t) = 1 - t  =>  flow_scaling = t, velocity_scaling = 1
    @staticmethod
    def flow_scaling(t: torch.Tensor) -> torch.Tensor:
        return t

    @staticmethod
    def velocity_scaling(t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t)

    def sample_z0(
        self, com: torch.Tensor, batch_mask: torch.Tensor
    ) -> torch.Tensor:
        """Gaussian prior around the pocket centre of mass."""
        z0 = torch.randn((len(batch_mask), self.dim), device=batch_mask.device)
        z0 = self.prior_scale * z0 + com[batch_mask]
        self.last_com = com
        return z0

    def sample_zt(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        zt_tangent = self.flow_scaling(t)[batch_mask] * (z1 - z0)
        if self.sigma is not None:
            zt_tangent = zt_tangent + self.sigma * torch.randn_like(zt_tangent)
        return z0 + zt_tangent

    def pred_to_vector_field(
        self, pred: torch.Tensor, t: torch.Tensor, batch_mask: torch.Tensor
    ) -> torch.Tensor:
        vel = self.scale * pred
        return self.velocity_scaling(t)[batch_mask] * vel

    def sample_zt_given_zs(
        self,
        zs: torch.Tensor,
        pred: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Euler (or Euler-Maruyama if ``noise_scale``) step from ``s`` to ``t``."""
        step = t - s
        vel = self.pred_to_vector_field(pred, s, batch_mask)
        if self.noise_scale is None:
            return zs + step[batch_mask] * vel
        # Score of the Gaussian path from the velocity (Sec. II.B of
        # arXiv:2509.01543, with a non-zero prior mean -> `last_com`).
        kappa_s = 1 - self.flow_scaling(s)
        kappa_dot_s = -1 * self.velocity_scaling(s)
        score = (
            -1
            * (
                ((1 - kappa_s) / kappa_dot_s)[batch_mask] * vel
                + zs
                - self.last_com[batch_mask]
            )
            / kappa_s[batch_mask]
        )
        sigma_s = self.noise_scale * (1 - s)
        drift = vel + (sigma_s**2)[batch_mask] / 2 * score
        diffusion = sigma_s[batch_mask]
        zt_tangent = drift * step[batch_mask] + diffusion * torch.sqrt(step)[
            batch_mask
        ] * torch.randn_like(zs)
        return zs + zt_tangent

    def get_z1_given_zt_and_pred(
        self,
        zt: torch.Tensor,
        pred: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Best guess of the final state (used for ``project_final``)."""
        vel = self.pred_to_vector_field(pred, t, batch_mask)
        vel = vel / torch.clamp(self.velocity_scaling(t), min=1e-3)[batch_mask]
        return zt + (1 - t)[batch_mask] * vel

    def reduce_loss(
        self,
        loss: torch.Tensor,
        batch_mask: torch.Tensor,
        reduce: str,
        batch_size: int,
    ) -> torch.Tensor:
        assert reduce in {"mean", "sum", "none"}
        if reduce == "mean":
            loss = scatter_mean(
                loss / self.dim, batch_mask, dim=0, dim_size=batch_size
            )
        elif reduce == "sum":
            loss = scatter_add(loss, batch_mask, dim=0, dim_size=batch_size)
        if 0 < loss.numel() < batch_size:
            # trailing samples have no unknown atoms and sit out the loss
            n_missing = batch_size - len(loss)
            loss = torch.cat(
                [
                    loss,
                    torch.zeros(
                        n_missing, device=loss.device, dtype=loss.dtype
                    ),
                ]
            )
        return loss

    def target_vector_field(
        self,
        zt: torch.Tensor,
        t: torch.Tensor,
        z1: torch.Tensor,
        batch_mask: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        zt_dot = (z1 - zt) / torch.clamp(1 - t, min=eps)[batch_mask]
        return zt_dot / self.scale

    def compute_loss(  # noqa: PLR0913
        self,
        pred: torch.Tensor,
        z1: torch.Tensor,
        zt: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
        reduce: str = "mean",
        known_mask: torch.Tensor | None = None,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Per-sample flow-matching loss (L1 norm or squared L2)."""
        target = self.target_vector_field(zt, t, z1, batch_mask)
        if self.loss_type == "L1":
            loss = torch.linalg.norm(pred - target, dim=-1)
        else:
            loss = torch.sum((pred - target) ** 2, dim=-1)
        bs = batch_size or int(batch_mask.max()) + 1
        if known_mask is not None:
            return self.reduce_loss(
                loss[~known_mask], batch_mask[~known_mask], reduce, bs
            )
        return self.reduce_loss(loss, batch_mask, reduce, bs)
