"""Discrete Markov bridge for atom and bond types (``lddm/model/
markov_bridge.py``, b561661d).

``Q_t = beta_t I + (1 - beta_t) 1 z1^T``: a state either stays or jumps to the
final class. The prior is uniform (bonds) or the dataset marginal (atoms).
With the linear schedule ``beta_bar_t = 1 - t`` and ``beta_t = (1 - t) /
(1 - t + h)``. The VLB loss is the per-step KL scaled by the number of
training steps ``T``.

ponytail: only the linear schedule is ported (both released checkpoints use
``scheduler_h/e: None``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch_scatter import scatter_add, scatter_mean

from .utils import bvm


class UniformPriorMarkovBridge:
    """Markov bridge with a uniform prior over ``dim`` classes."""

    def __init__(
        self,
        dim: int,
        num_steps: int,
        loss_type: str = "CE",
        scheduler_args: dict | None = None,
    ) -> None:
        assert loss_type in {"VLB", "CE"}
        if scheduler_args and scheduler_args.get("type", "linear") != "linear":
            msg = "only the linear discrete scheduler is ported"
            raise NotImplementedError(msg)
        self.dim = dim
        self.T = num_steps
        self.loss_type = loss_type

    # linear schedule
    @staticmethod
    def beta_bar(t: torch.Tensor) -> torch.Tensor:
        return 1 - t

    @staticmethod
    def beta(t: torch.Tensor, step_size: torch.Tensor) -> torch.Tensor:
        return (1 - t) / (1 - t + step_size)

    @staticmethod
    def sample_categorical(p: torch.Tensor) -> torch.Tensor:
        """One-hot samples from per-row probabilities ``p`` ``(n, dim)``."""
        sampled = torch.multinomial(p, 1).squeeze(-1)
        return F.one_hot(sampled, num_classes=p.size(1)).float()

    def p_z0(self, batch_mask: torch.Tensor) -> torch.Tensor:
        return (
            torch.ones((len(batch_mask), self.dim), device=batch_mask.device)
            / self.dim
        )

    def sample_z0(self, batch_mask: torch.Tensor) -> torch.Tensor:
        return self.sample_categorical(self.p_z0(batch_mask))

    def get_qt(
        self,
        t: torch.Tensor,
        s: torch.Tensor,
        z1: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """One-step transition matrix from ``s`` to ``t``."""
        b = self.beta(t, t - s).unsqueeze(-1)[batch_mask]
        eye = torch.eye(self.dim, device=t.device).unsqueeze(0)
        return b * eye + (1 - b) * z1.unsqueeze(1)

    def get_qt_bar(
        self, t: torch.Tensor, z1: torch.Tensor, batch_mask: torch.Tensor
    ) -> torch.Tensor:
        """Transition matrix from 0 to ``t``."""
        b = self.beta_bar(t).unsqueeze(-1)[batch_mask]
        eye = torch.eye(self.dim, device=t.device).unsqueeze(0)
        return b * eye + (1 - b) * z1.unsqueeze(1)

    def sample_zt(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.sample_categorical(
            bvm(z0, self.get_qt_bar(t, z1, batch_mask))
        )

    def p_zt_given_zs_and_z1(
        self,
        zs: torch.Tensor,
        z1: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``z1`` may be one-hot or class probabilities (marginalised)."""
        return bvm(zs, self.get_qt(t, s, z1, batch_mask))

    def sample_zt_given_zs(
        self,
        zs: torch.Tensor,
        z1_logits: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        batch_mask: torch.Tensor,
    ) -> torch.Tensor:
        p_z1 = z1_logits.softmax(dim=-1)
        return self.sample_categorical(
            self.p_zt_given_zs_and_z1(zs, p_z1, s, t, batch_mask)
        )

    def reduce_loss(
        self,
        loss: torch.Tensor,
        batch_mask: torch.Tensor,
        reduce: str,
        batch_size: int,
    ) -> torch.Tensor:
        assert reduce in {"mean", "sum", "none"}
        if reduce == "mean":
            loss = scatter_mean(loss, batch_mask, dim=0, dim_size=batch_size)
        elif reduce == "sum":
            loss = scatter_add(loss, batch_mask, dim=0, dim_size=batch_size)
        if 0 < loss.numel() < batch_size:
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

    def compute_loss(  # noqa: PLR0913
        self,
        pred_logits: torch.Tensor,
        zs: torch.Tensor,
        z1: torch.Tensor,
        batch_mask: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        reduce: str = "mean",
        known_mask: torch.Tensor | None = None,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Per-sample CE or (``T``-scaled) VLB loss."""
        if self.loss_type == "CE":
            loss = F.cross_entropy(pred_logits, z1, reduction="none")
        else:
            true_p = self.p_zt_given_zs_and_z1(zs, z1, s, t, batch_mask)
            pred_p = self.p_zt_given_zs_and_z1(
                zs, pred_logits.softmax(dim=-1), s, t, batch_mask
            )
            loss = self.T * F.kl_div(
                pred_p.log(), true_p, reduction="none"
            ).sum(dim=-1)
        bs = batch_size or int(batch_mask.max()) + 1
        if known_mask is not None:
            return self.reduce_loss(
                loss[~known_mask], batch_mask[~known_mask], reduce, bs
            )
        return self.reduce_loss(loss, batch_mask, reduce, bs)


class MarginalPriorMarkovBridge(UniformPriorMarkovBridge):
    """Markov bridge whose prior is the dataset class marginal."""

    def __init__(
        self,
        dim: int,
        prior_p: torch.Tensor,
        num_steps: int,
        loss_type: str = "CE",
        scheduler_args: dict | None = None,
    ) -> None:
        super().__init__(dim, num_steps, loss_type, scheduler_args)
        self.prior_p = prior_p

    def p_z0(self, batch_mask: torch.Tensor) -> torch.Tensor:
        device = batch_mask.device
        return torch.ones((len(batch_mask), self.dim), device=device) * (
            self.prior_p.view(1, -1).to(device)
        )
