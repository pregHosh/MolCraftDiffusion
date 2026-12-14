"""Euler and Heun integrators for the LDDM generative process
(``lddm/model/samplers.py``, b561661d).

One step moves coordinates by a flow-matching Euler step, atom and bond types
by a Markov-bridge transition sampled from the predicted class
probabilities, then re-inserts the known (conditioning) values. The pocket is
never updated. With ``predict_confidence`` the integrators also accumulate
per-atom ``sigma_x`` (coordinate) and ``entropy_h`` (type) uncertainty.

ponytail: linear time grid and the final frame only (no trajectory export,
no ``project_final``); both are out of scope in the integration plan.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Categorical

from MolecularDiffusion.data.integrations.lddm_data_utils import Ligand

if TYPE_CHECKING:
    from .model import LDDMModel


class _Base:
    def __init__(self, model: LDDMModel) -> None:
        self.model = model

    def predict(
        self,
        zs_ligand: Ligand,
        zs_pocket: dict,
        s: torch.Tensor,
        known: tuple,
    ) -> dict:
        known_x, known_h, known_e = known
        pred, _ = self.model.dynamics(
            zs_ligand["x"], zs_ligand["h"], zs_ligand["mask"], zs_pocket, s,
            bonds_ligand=(zs_ligand["bonds"], zs_ligand["e"]),
            sc_transform=None,
            known_x=known_x, known_h=known_h, known_e=known_e,
        )  # fmt: skip
        return pred

    def update(
        self,
        zs_ligand: Ligand,
        pred: dict,
        s: torch.Tensor,
        t: torch.Tensor,
    ) -> Ligand:
        m = self.model
        zt = zs_ligand.deepcopy()
        zt["x"] = m.module_x.sample_zt_given_zs(
            zs_ligand["x"], pred["vel"], s, t, zs_ligand["mask"]
        )
        zt["h"] = m.module_h.sample_zt_given_zs(
            zs_ligand["h"], pred["logits_h"], s, t, zs_ligand["mask"]
        )
        zt["e"] = m.module_e.sample_zt_given_zs(
            zs_ligand["e"], pred["logits_e"], s, t, zs_ligand["bond_mask"]
        )
        return zt.insert_known_variables()

    def accumulate_uncertainty(  # noqa: PLR0913
        self,
        uncertainty: dict,
        pred: dict,
        s: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        known_x: torch.Tensor,
        known_h: torch.Tensor,
    ) -> None:
        dt = (t - s).view(-1)[mask]
        unc = pred["uncertainty_vel"]
        sigma2 = unc if self.model.uncertainty_is_variance else unc**2
        uncertainty["sigma_x_squared"] += (dt * sigma2) * (1 - known_x.float())
        uncertainty["entropy_h"] += (
            dt * Categorical(logits=pred["logits_h"]).entropy()
        ) * (1 - known_h.float())

    def step(
        self,
        zs_ligand: Ligand,
        zs_pocket: dict,
        s: torch.Tensor,
        t: torch.Tensor,
        known: tuple,
        uncertainty: dict | None,
    ) -> Ligand:
        raise NotImplementedError

    def __call__(
        self,
        ligand: Ligand,
        pocket: dict,
        timesteps: int,
        known_x: torch.Tensor,
        known_h: torch.Tensor,
        known_e: torch.Tensor,
        step_spacing: str = "linear",
    ) -> dict:
        """Integrate ``t = 0 -> 1`` in ``timesteps`` steps; final state."""
        if step_spacing != "linear":
            msg = "only linear step spacing is ported"
            raise NotImplementedError(msg)
        assert timesteps > 0
        device = ligand["x"].device
        n_samples = len(pocket["size"])
        n_atoms = len(ligand["mask"])
        known = (known_x, known_h, known_e)
        conf = self.model.predict_confidence
        unc = (
            {
                "sigma_x_squared": torch.zeros(n_atoms, device=device),
                "entropy_h": torch.zeros(n_atoms, device=device),
            }
            if conf
            else None
        )
        points = torch.linspace(0.0, 1.0, timesteps + 1)
        for i in range(timesteps):
            s = torch.full((n_samples, 1), float(points[i]), device=device)
            t = torch.full((n_samples, 1), float(points[i + 1]), device=device)
            ligand = self.step(ligand, pocket, s, t, known, unc)
            if conf:
                unc["sigma_x_squared"][known_x] = 0.0
                unc["entropy_h"][known_h] = 0.0
        out = {
            "x": ligand["x"].detach(),
            "h": ligand["h"].detach(),
            "e": ligand["e"].detach(),
        }
        if conf:
            out["sigma_x"] = unc["sigma_x_squared"].sqrt().detach()
            out["entropy_h"] = unc["entropy_h"].detach()
        return out


class ForwardEuler(_Base):
    """One network call per step."""

    def step(  # noqa: PLR0913
        self,
        zs_ligand: Ligand,
        zs_pocket: dict,
        s: torch.Tensor,
        t: torch.Tensor,
        known: tuple,
        uncertainty: dict | None,
    ) -> Ligand:
        pred = self.predict(zs_ligand, zs_pocket, s, known)
        zt = self.update(zs_ligand, pred, s, t)
        if uncertainty is not None:
            self.accumulate_uncertainty(
                uncertainty, pred, s, t, zt["mask"], known[0], known[1]
            )
        return zt


class HeunSampler(_Base):
    """Trapezoidal rule: average the predictions at ``s`` and at ``t``."""

    def step(  # noqa: PLR0913
        self,
        zs_ligand: Ligand,
        zs_pocket: dict,
        s: torch.Tensor,
        t: torch.Tensor,
        known: tuple,
        uncertainty: dict | None,
    ) -> Ligand:
        pred_1 = self.predict(zs_ligand, zs_pocket, s, known)
        z_tmp = self.update(zs_ligand, pred_1, s, t)
        pred_2 = self.predict(z_tmp, zs_pocket, t, known)
        keys = {"vel", "logits_h", "logits_e", "uncertainty_vel"} & set(pred_2)
        pred = {k: 0.5 * (pred_1[k] + pred_2[k]) for k in keys}
        zt = self.update(zs_ligand, pred, s, t)
        if self.model.dynamics.self_conditioning:
            # self-condition on the corrected prediction
            self.model.dynamics.prev_ligand = {
                k: v.clone() for k, v in pred.items()
            }
        if uncertainty is not None:
            self.accumulate_uncertainty(
                uncertainty, pred, s, t, zt["mask"], known[0], known[1]
            )
        return zt


SAMPLERS = {"ForwardEuler": ForwardEuler, "HeunSampler": HeunSampler}
