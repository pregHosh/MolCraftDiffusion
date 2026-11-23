"""Continuous-discrete flow-matching ODE/CTMC integrator for EnsCond.

Ported from upstream ``enscondflow/eval/integrator.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``).
"""

from __future__ import annotations

from typing import Any

import torch

from MolecularDiffusion.modules.models.enscond.builder import (
    one_hot_encode_tensor,
)
from MolecularDiffusion.modules.models.enscond.vocab import (
    AtomVocab,
    BondVocab,
)


def categorical_step_probs(
    curr: torch.Tensor,
    pred_dist: torch.Tensor,
    t: torch.Tensor,
    step_size: float,
    cat_noise_level: float = 0.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Multiflow categorical transition probabilities (`integrator.py:148`)."""
    n_categories = pred_dist.size(-1)
    curr_u = curr.unsqueeze(-1)
    pred_probs_curr = torch.gather(pred_dist, -1, curr_u)

    ones = [1] * (len(pred_dist.shape) - 1)
    times = t.view(-1, *ones).clamp(min=eps, max=1.0 - eps)
    noise = torch.zeros_like(times)
    noise[times + step_size < 1.0] = cat_noise_level

    mult = (1 + noise + (noise * (n_categories - 1) * times)) / (1 - times)
    first_term = step_size * mult * pred_dist
    second_term = step_size * noise * pred_probs_curr
    step_probs = (first_term + second_term).clamp(max=1.0)

    step_probs.scatter_(-1, curr_u, 0.0)
    diags = (1.0 - step_probs.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    step_probs.scatter_(-1, curr_u, diags)
    return step_probs


class Integrator:
    """Euler continuous + multiflow discrete integrator (`integrator.py:7`)."""

    def __init__(
        self,
        steps: int,
        step_size: str = "decay",
        coord_noise_std: float = 0.0,
        cat_strategy: str = "sample",
        cat_noise_level: float = 0,
        coord_sch: str = "identity",
        atom_sch: str = "identity",
        bond_sch: str = "identity",
        corrector_sch_a: float = 0.0,
        corrector_sch_b: float = 0.0,
        eps: float = 1e-5,
    ) -> None:
        if cat_strategy not in ("sample", "mask", "velocity"):
            msg = (
                f"Categorical sampling strategy {cat_strategy!r} "
                "is not supported."
            )
            raise ValueError(msg)
        if cat_strategy == "mask" and (
            atom_sch != "identity" or bond_sch != "identity"
        ):
            msg = "Scheduling is not supported with mask sampling."
            raise ValueError(msg)

        self.steps = int(steps)
        self.step_size = step_size
        self.coord_noise_std = float(coord_noise_std)
        self.cat_strategy = cat_strategy
        self.cat_noise_level = cat_noise_level
        self.coord_sch = coord_sch
        self.atom_sch = atom_sch
        self.bond_sch = bond_sch
        self.corrector_sch_a = corrector_sch_a
        self.corrector_sch_b = corrector_sch_b
        self.atom_mask_idx = AtomVocab.get_index("MASK")
        self.bond_mask_idx = BondVocab.get_index("MASK")
        self.eps = eps

    @property
    def hparams(self) -> dict[str, Any]:
        """Upstream hyperparameter dict."""
        return {
            "integration-steps": self.steps,
            "step-size": self.step_size,
            "integration-coord-noise-std": self.coord_noise_std,
            "integration-cat-strategy": self.cat_strategy,
            "integration-cat-noise-level": self.cat_noise_level,
            "integration-coord-schedule": self.coord_sch,
            "integration-atom-schedule": self.atom_sch,
            "integration-bond-schedule": self.bond_sch,
            "corrector-schedule-a": self.corrector_sch_a,
            "corrector-schedule-b": self.corrector_sch_b,
        }

    def step(
        self,
        curr: dict[str, torch.Tensor],
        pred_dists: dict[str, torch.Tensor],
        t: torch.Tensor,
        step_size: float,
        coord_vel: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Take one continuous + discrete integration step."""
        curr_cs = curr["coords"]
        pred_cs = pred_dists["coords"]

        updated = self.step_graph(curr, pred_dists, t, step_size)
        coords = self.step_coords(
            curr_cs, pred_cs, t, step_size, coord_vel=coord_vel
        )
        updated["coords"] = coords
        if curr.get("res_names") is not None:
            updated["res_names"] = curr["res_names"]
        return updated

    def step_coords(
        self,
        curr_coords: torch.Tensor,
        pred_coords: torch.Tensor,
        t: torch.Tensor,
        step_size: float,
        coord_vel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance coordinates by one Euler step."""
        vel = pred_coords - curr_coords if coord_vel is None else coord_vel
        time_sch = self.schedule_time(self.coord_sch, t.view(-1, 1, 1))
        sch_deriv = self.schedule_time_derivative(
            self.coord_sch, t.view(-1, 1, 1)
        )
        vel = (vel * sch_deriv) / ((1 - time_sch) + self.eps)
        if self.coord_noise_std > 0.0:
            vel = vel + torch.randn_like(vel) * self.coord_noise_std
        return curr_coords + (step_size * vel)

    def step_graph(
        self,
        curr: dict[str, torch.Tensor],
        preds: dict[str, torch.Tensor],
        t: torch.Tensor,
        step_size: float,
    ) -> dict[str, torch.Tensor]:
        """Advance discrete ``atomics`` and ``bonds`` by one step."""
        curr_as = curr["atomics"]
        curr_bs = curr["bonds"]
        pred_as = preds["atomics"]
        pred_bs = preds["bonds"]

        if self.cat_strategy == "sample":
            if self.atom_sch != "identity":
                atomics = self._velocity_sample_step(
                    curr_as, pred_as, t, step_size, self.atom_sch
                )
            else:
                atomics = self._uniform_sample_step(
                    curr_as, pred_as, t, step_size
                )

            if self.bond_sch != "identity":
                bonds = self._velocity_sample_step(
                    curr_bs, pred_bs, t, step_size, self.bond_sch
                )
            else:
                bonds = self._uniform_sample_step(
                    curr_bs, pred_bs, t, step_size
                )
        elif self.cat_strategy == "mask":
            atomics = self._mask_sampling_step(
                curr_as, pred_as, t, step_size, self.atom_mask_idx
            )
            bonds = self._mask_sampling_step(
                curr_bs, pred_bs, t, step_size, self.bond_mask_idx
            )
        elif self.cat_strategy == "velocity":
            atomics = self._velocity_sample_step(
                curr_as, pred_as, t, step_size, self.atom_sch
            )
            bonds = self._velocity_sample_step(
                curr_bs, pred_bs, t, step_size, self.bond_sch
            )
        else:
            msg = f"Unsupported cat_strategy {self.cat_strategy!r}"
            raise ValueError(msg)

        updated: dict[str, torch.Tensor] = {
            "atomics": atomics,
            "bonds": bonds,
            "mask": curr["mask"],
        }
        if curr.get("charges") is not None:
            updated["charges"] = curr["charges"]
        return updated

    def _uniform_sample_step(
        self,
        curr: torch.Tensor,
        pred_dist: torch.Tensor,
        t: torch.Tensor,
        step_size: float,
    ) -> torch.Tensor:
        step_probs = categorical_step_probs(
            curr,
            pred_dist,
            t,
            step_size,
            cat_noise_level=self.cat_noise_level,
            eps=self.eps,
        )
        return torch.distributions.Categorical(step_probs).sample()

    def _mask_sampling_step(
        self,
        curr: torch.Tensor,
        pred_dist: torch.Tensor,
        t: torch.Tensor,
        step_size: float,
        mask_index: int,
    ) -> torch.Tensor:
        updated = curr.clone()
        pred = torch.distributions.Categorical(pred_dist).sample()
        ones = [1] * (len(pred.shape) - 1)
        times = t.view(-1, *ones)

        limit = step_size * (1 + (self.cat_noise_level * times)) / (1 - times)
        unmask = (torch.rand_like(pred.float()) < limit) & (
            updated == mask_index
        )
        mask = (
            torch.rand_like(pred.float()) < (step_size * self.cat_noise_level)
        ) & (updated != mask_index)
        mask[t + step_size >= 1.0] = False

        updated[unmask] = pred[unmask]
        updated[mask] = mask_index
        return updated

    def _velocity_sample_step(
        self,
        curr: torch.Tensor,
        pred_dist: torch.Tensor,
        t: torch.Tensor,
        step_size: float,
        sch: str,
    ) -> torch.Tensor:
        n_categories = pred_dist.size(-1)
        curr_dist = one_hot_encode_tensor(curr, n_categories)
        ones = [1] * (len(pred_dist.shape) - 1)
        times = t.view(-1, *ones).clamp(min=self.eps, max=1.0 - self.eps)

        beta_t = self.cat_noise_level * (
            torch.pow(times, self.corrector_sch_a)
            * torch.pow(1 - times, self.corrector_sch_b)
        )
        alpha_t = beta_t + 1

        time_sch = self.schedule_time(sch, times)
        sch_deriv = self.schedule_time_derivative(sch, times)

        forward_vel = (pred_dist - curr_dist) * (sch_deriv / (1 - time_sch))
        backward_vel = (curr_dist - (1.0 / n_categories)) * (
            sch_deriv / time_sch
        )
        prob_vel = (alpha_t * forward_vel) - (beta_t * backward_vel)
        step_dist = (curr_dist + (step_size * prob_vel)).clamp(min=0.0)
        return torch.distributions.Categorical(step_dist).sample()

    @staticmethod
    def schedule_time(sch: str, t: torch.Tensor) -> torch.Tensor:
        """Map ``t in [0, 1]`` through time schedule ``sch``."""
        if sch == "identity":
            return t
        if sch == "polydec":
            return (2.0 * t) - (t**2)
        if sch == "polyinc":
            return t**2
        msg = f"Unknown time schedule {sch!r}"
        raise ValueError(msg)

    @staticmethod
    def schedule_time_derivative(sch: str, t: torch.Tensor) -> torch.Tensor:
        """Derivative of ``schedule_time``."""
        if sch == "identity":
            return torch.ones_like(t)
        if sch == "polydec":
            return 2.0 * (1 - t)
        if sch == "polyinc":
            return 2.0 * t
        msg = f"Unknown time schedule {sch!r}"
        raise ValueError(msg)
