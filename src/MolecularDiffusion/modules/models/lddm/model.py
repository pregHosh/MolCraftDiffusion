"""LDDM: latent-free ligand diffusion in a protein pocket (Igashov et al.,
LPDI-EPFL/lddm, b561661d), ported from ``lddm/model/lightning.py``.

Coordinates follow CoordICFM flow matching, atom and bond types follow
Markov bridges, all from one heterogeneous ligand-pocket GVP-GNN that sees the
pocket as ``CA+`` nodes. The network is trained with *masked modelling*: per
BRICS fragment, positions and/or types are revealed (``context``,
``docking``) or hidden (``design``), so one set of weights does de novo
design, fragment growing/linking and docking. Virtual ``NOATOM`` nodes make
the molecule size learnable.

This module holds the maths (loss, size handling, sampling). Training
orchestration is the platform's; the Task wrapper is
``modules/tasks/conditional/lddm.py``.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch_scatter import scatter_add

from MolecularDiffusion.data.integrations.lddm_constants import (
    AA_DECODER,
    ATOM_DECODER,
    BOND_DECODER,
    MAX_ATOMS_PER_RESIDUE,
    NOATOM_IDX,
    RESIDUE_BOND_DECODER,
)
from MolecularDiffusion.data.integrations.lddm_data_utils import (
    AppendVirtualNodesInCoM,
    Ligand,
    Residues,
    batch_to_list,
    batch_to_list_for_indices,
    collate_entity,
    extract_substructure,
    split_entity,
)
from MolecularDiffusion.modules.models.diffsbdd.en_diffusion import (
    DistributionNodes,
)

from .dynamics_v1 import DynamicsHeteroV1
from .dynamics_v2 import DynamicsHeteroV2
from .flows import CoordICFM
from .markov_bridge import MarginalPriorMarkovBridge, UniformPriorMarkovBridge
from .molecule_builder import build_molecule
from .samplers import SAMPLERS
from .utils import num_nodes_to_batch_mask

logger = logging.getLogger(__name__)

DEFAULT_BACKBONE = {
    "n_layers": 5,
    "node_h_dim": [128, 32],
    "edge_h_dim": [128, 32],
    "dropout": 0.0,
    "vector_gate": True,
}
_UNCERTAINTY_ACT = {"softplus": F.softplus, "exp": torch.exp}


class LDDMModel(nn.Module):
    """Pocket-conditioned ligand generator. Defaults = ``lddm.ckpt``."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        dynamics_version: str = "hetero_v1",
        backbone_params: dict[str, Any] | None = None,
        num_rbf_time: int | None = 16,
        edge_cutoff_ligand: float | None = None,
        edge_cutoff_pocket: float | None = 10.0,
        edge_cutoff_interaction: float | None = 10.0,
        cycle_counts: bool = True,
        reflection_equivariant: bool = False,
        num_rbf: int | None = 16,
        d_max: float | None = 15.0,
        self_conditioning: bool = True,
        enable_masked_modeling: bool = True,
        uncertainty_act: str = "softplus",
        add_node_features_to_edges: bool = False,
        hide_uncertainty_sc: bool = True,
        predict_confidence: bool = True,
        uncertainty_is_variance: bool = False,
        n_steps: int = 5000,
        n_sampling_steps: int = 500,
        prior_h: str = "marginal",
        prior_e: str = "uniform",
        prior_scale_x: float = 1.0,
        sigma_x: float | None = None,
        noise_scale_x: float | None = None,
        sampler: str = "ForwardEuler",
        discrete_loss: str = "VLB",
        coord_loss_type: str | None = "L1",
        lambda_x: float = 1.0,
        lambda_h: float = 0.1,
        lambda_e: float = 0.1,
        regularize_uncertainty: float | None = 10.0,
        loss_reduce: str = "mean",
        virtual_nodes: tuple[int, int] | None = (0, 10),
        masking: dict[str, float] | None = None,
        max_n_lig: int = 107,
        max_n_pocket: int = 171,
    ) -> None:
        super().__init__()
        if dynamics_version not in {"hetero_v1", "hetero_v2"}:
            msg = f"dynamics_version must be hetero_v1/hetero_v2, got {dynamics_version!r}"
            raise ValueError(msg)
        self.atom_nf = len(ATOM_DECODER)
        self.bond_nf = len(BOND_DECODER)
        self.residue_nf = (len(AA_DECODER), MAX_ATOMS_PER_RESIDUE)
        self.predict_confidence = predict_confidence
        self.uncertainty_is_variance = uncertainty_is_variance
        self.train_steps = n_steps
        self.train_step_size = 1 / n_steps
        self.T = n_sampling_steps  # sampling steps (platform S20)
        self.prior_h_type, self.prior_e_type = prior_h, prior_e
        self.discrete_loss = discrete_loss
        self.prior_scale_x = prior_scale_x
        self.sigma_x = sigma_x
        self.noise_scale_x = noise_scale_x
        self.coord_loss_type = coord_loss_type
        self.lambda_x, self.lambda_h, self.lambda_e = (
            lambda_x,
            lambda_h,
            lambda_e,
        )
        self.regularize_uncertainty = regularize_uncertainty
        self.loss_reduce = loss_reduce
        self.virtual_nodes = tuple(virtual_nodes) if virtual_nodes else None
        self.masking = dict(
            masking or {"design": 1, "docking": 1, "context": 1}
        )
        if sampler not in SAMPLERS:
            msg = f"sampler must be one of {sorted(SAMPLERS)}, got {sampler!r}"
            raise ValueError(msg)
        self.sampler_name = sampler
        self.max_n_lig, self.max_n_pocket = max_n_lig, max_n_pocket

        common: dict[str, Any] = {
            "num_rbf_time": num_rbf_time,
            "model_params": dict(backbone_params or DEFAULT_BACKBONE),
            "edge_cutoff_ligand": edge_cutoff_ligand,
            "edge_cutoff_pocket": edge_cutoff_pocket,
            "edge_cutoff_interaction": edge_cutoff_interaction,
            "add_cycle_counts": cycle_counts,
            "reflection_equiv": reflection_equivariant,
            "d_max": d_max,
            "num_rbf_dist": num_rbf,
            "self_conditioning": self_conditioning,
            "predict_confidence": predict_confidence,
            "enable_masked_modeling": enable_masked_modeling,
            "uncertainty_act": _UNCERTAINTY_ACT[uncertainty_act],
        }
        args = (
            self.atom_nf,
            self.residue_nf,
            self.bond_nf,
            len(RESIDUE_BOND_DECODER),
        )
        if dynamics_version == "hetero_v1":
            self.dynamics: nn.Module = DynamicsHeteroV1(*args, **common)
        else:
            self.dynamics = DynamicsHeteroV2(
                *args,
                no_bond_idx=0,
                add_node_features_to_edges=add_node_features_to_edges,
                hide_uncertainty_sc=hide_uncertainty_sc,
                **common,
            )

        # priors/size statistics: buffers so they ride the checkpoint
        self.register_buffer(
            "size_histogram", torch.zeros(max_n_lig, max_n_pocket)
        )
        self.register_buffer(
            "atom_type_histogram", torch.ones(self.atom_nf) / self.atom_nf
        )
        self.register_buffer(
            "bond_type_histogram", torch.ones(self.bond_nf) / self.bond_nf
        )
        self._size_dist: DistributionNodes | None = None
        self._size_dist_key: tuple | None = None

    # -- statistics ------------------------------------------------------- #
    @property
    def size_distribution(self) -> DistributionNodes:
        """Joint ``(n_ligand, n_pocket)`` prior; rebuilt if the buffer changed."""
        key = (
            self.size_histogram.data_ptr(),
            float(self.size_histogram.sum()),
        )
        if self._size_dist is None or key != self._size_dist_key:
            self._size_dist = DistributionNodes(
                self.size_histogram.detach().cpu()
            )
            self._size_dist_key = key
        return self._size_dist

    def _bridges(self) -> None:
        """(Re)build the stateless flow / bridge objects from current buffers."""
        self.module_x = CoordICFM(
            loss_type=self.coord_loss_type,
            prior_scale=self.prior_scale_x,
            sigma=self.sigma_x,
            noise_scale=self.noise_scale_x,
        )
        kw = {"num_steps": self.train_steps, "loss_type": self.discrete_loss}
        self.module_h = (
            MarginalPriorMarkovBridge(
                dim=self.atom_nf, prior_p=self.atom_type_histogram, **kw
            )
            if self.prior_h_type == "marginal"
            else UniformPriorMarkovBridge(dim=self.atom_nf, **kw)
        )
        self.module_e = (
            MarginalPriorMarkovBridge(
                dim=self.bond_nf, prior_p=self.bond_type_histogram, **kw
            )
            if self.prior_e_type == "marginal"
            else UniformPriorMarkovBridge(dim=self.bond_nf, **kw)
        )

    # -- training --------------------------------------------------------- #
    def compute_loss(
        self, ligand: dict, pocket: dict
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sample ``t``, noise the ligand, predict, return ``(loss, info)``."""
        self._bridges()
        ligand = Ligand(**ligand)
        pocket = Residues(**pocket)
        batch_size = len(ligand["size"])
        pocket_com = pocket.get_com()
        t = torch.rand(batch_size, device=ligand["x"].device).unsqueeze(-1)

        z0_x = self.module_x.sample_z0(pocket_com, ligand["mask"])
        z0_h = self.module_h.sample_z0(ligand["mask"])
        z0_e = self.module_e.sample_z0(ligand["bond_mask"])
        zt_x = self.module_x.sample_zt(z0_x, ligand["x"], t, ligand["mask"])
        zt_h = self.module_h.sample_zt(
            z0_h, ligand["one_hot"], t, ligand["mask"]
        )
        zt_e = self.module_e.sample_zt(
            z0_e, ligand["bond_one_hot"], t, ligand["bond_mask"]
        )
        # known (conditioning) entries are never noised
        for z, key, known in (
            (zt_x, "x", "known_x"),
            (zt_h, "one_hot", "known_h"),
            (zt_e, "bond_one_hot", "known_e"),
        ):
            z[ligand[known]] = ligand[key][ligand[known]]

        pred, _ = self.dynamics(
            zt_x, zt_h, ligand["mask"], pocket, t,
            bonds_ligand=(ligand["bonds"], zt_e), sc_transform=None,
            known_x=ligand["known_x"], known_h=ligand["known_h"],
            known_e=ligand["known_e"],
        )  # fmt: skip

        known_x = ligand["known_x"]
        mx = self.module_x
        if self.predict_confidence:
            loss_x = mx.compute_loss(
                pred["vel"], ligand["x"], zt_x, t, ligand["mask"],
                reduce="none", batch_size=batch_size,
            )  # fmt: skip
            unc = pred["uncertainty_vel"]
            sigma2 = unc if self.uncertainty_is_variance else unc**2
            loss_x = loss_x / (2 * sigma2) + mx.dim / 2 * torch.log(sigma2)
            if self.regularize_uncertainty is not None:
                loss_x = loss_x + self.regularize_uncertainty * (unc - 1) ** 2
            loss_x = mx.reduce_loss(
                loss_x[~known_x], ligand["mask"][~known_x],
                reduce=self.loss_reduce, batch_size=batch_size,
            )  # fmt: skip
        else:
            loss_x = mx.compute_loss(
                pred["vel"], ligand["x"], zt_x, t, ligand["mask"],
                reduce=self.loss_reduce, known_mask=known_x,
                batch_size=batch_size,
            )  # fmt: skip

        t_next = torch.clamp(t + self.train_step_size, max=1.0)
        loss_h = self.module_h.compute_loss(
            pred["logits_h"], zt_h, ligand["one_hot"], ligand["mask"], t, t_next,
            reduce=self.loss_reduce, known_mask=ligand["known_h"],
            batch_size=batch_size,
        )  # fmt: skip
        loss_e = self.module_e.compute_loss(
            pred["logits_e"], zt_e, ligand["bond_one_hot"], ligand["bond_mask"],
            t, t_next, reduce=self.loss_reduce, known_mask=ligand["known_e"],
            batch_size=batch_size,
        )  # fmt: skip

        loss = self.lambda_x * loss_x
        if loss_h.numel() > 0:
            loss = loss + self.lambda_h * loss_h
        if loss_e.numel() > 0:
            loss = loss + self.lambda_e * loss_e
        loss = loss.mean(0)
        info = {
            "loss_x": loss_x.detach().mean(),
            "loss_h": loss_h.detach().mean(),
            "loss_e": loss_e.detach().mean(),
        }
        if self.predict_confidence:
            info["mean_sigma_x"] = (
                pred["uncertainty_vel"].detach()[~known_x].mean()
            )
        return loss, info

    # -- sampling --------------------------------------------------------- #
    def parse_num_nodes(
        self,
        ligand: Ligand,
        pocket: Residues,
        spec: torch.Tensor | int | str | None,
        min_size: torch.Tensor,
        *,
        append_virtual: bool = True,
    ) -> torch.Tensor:
        """Atoms per sample, virtual nodes included.

        ``None``/``"histogram"`` draws from the pocket-conditioned size prior;
        a tensor / int is taken as the number of *real* atoms;
        ``"ground_truth"`` is the input ligand's size. ``append_virtual=False``
        adds no virtual nodes (upstream docking: the ligand size is exact).
        """
        device = ligand["x"].device
        if spec is None or spec == "histogram":
            sizes = self.size_distribution.sample_conditional(
                n2=pocket["size"]
            )
            num_nodes = sizes.to(device).clone()
            num_nodes[num_nodes < 2] = 2  # noqa: PLR2004 - at least one bond
        elif isinstance(spec, int):
            num_nodes = torch.ones_like(ligand["size"]) * spec
        elif isinstance(spec, torch.Tensor):
            num_nodes = spec.clone().to(device)
        elif spec == "ground_truth":
            num_nodes = ligand["size"].clone()
        else:
            msg = f"invalid size specification {spec!r}"
            raise NotImplementedError(msg)
        if self.virtual_nodes and append_virtual:
            num_nodes = num_nodes + self.virtual_nodes[1]
        return torch.max(num_nodes, min_size)

    @staticmethod
    def resize_ligand(ligand: Ligand, num_nodes: torch.Tensor) -> Ligand:
        """Crop each sample to its known atoms, then pad to ``num_nodes`` with
        ``NOATOM`` nodes at the centre of mass (or crop if it is too big).
        """
        device = ligand["x"].device
        out = []
        transform = AppendVirtualNodesInCoM()
        for data, total in zip(split_entity(ligand), num_nodes):
            if data["known_h"].sum() > 0:
                data = extract_substructure(data, data["known_h"])  # noqa: PLW2901
            n_add = int(total) - int(data["size"])
            if n_add > 0:
                transform.add_min = transform.add_max = n_add
                data = transform(data)  # noqa: PLW2901
                del data["virtual_mask"]
            elif n_add < 0:
                keep = torch.arange(int(data["size"]), device=device) < total
                data = extract_substructure(data, keep)  # noqa: PLW2901
            out.append(data)
        return Ligand(**collate_entity(out)).to(device)

    def init_ligand(self, num_nodes: torch.Tensor, pocket: Residues) -> Ligand:
        """Sample ``z0`` (Gaussian at the pocket CoM, marginal/uniform types)."""
        device = pocket["x"].device
        mask = num_nodes_to_batch_mask(len(pocket["size"]), num_nodes, device)
        bonds = torch.stack(
            torch.where(
                torch.triu(mask[:, None] == mask[None, :], diagonal=1)
            ),
            dim=0,
        )
        edge_mask = mask[bonds[0]]
        return Ligand(
            x=self.module_x.sample_z0(pocket.get_com(), mask),
            h=self.module_h.sample_z0(mask),
            e=self.module_e.sample_z0(edge_mask),
            mask=mask,
            bonds=bonds,
            bond_mask=edge_mask,
        )

    @torch.no_grad()
    def sample(
        self,
        ligand: dict,
        pocket: dict,
        num_nodes: torch.Tensor | int | str | None = None,
        timesteps: int | None = None,
        *,
        append_virtual: bool = True,
    ) -> dict[str, Any]:
        """Generate one ligand per (ligand, pocket) pair of the batch.

        ``append_virtual=False`` is upstream's docking setting
        (``scripts/sample.py`` sets ``model.virtual_nodes = None`` there).

        Returns per-sample lists: ``x``, ``atom_types``, ``bonds``,
        ``bond_types`` (virtual ``NOATOM`` nodes still present), ``rdmols``
        (virtual nodes removed) and, with ``predict_confidence``,
        ``sigma_x`` / ``entropy_h``.
        """
        self._bridges()
        ligand = Ligand(**ligand)
        pocket = Residues(**pocket)
        timesteps = self.T if timesteps is None else timesteps
        # work in the pocket-CoM frame (as training's CenterData); restore after
        com = pocket.get_com()
        pocket["x"] = pocket["x"] - com[pocket["mask"]]
        if len(ligand["x"]) > 0:
            ligand["x"] = ligand["x"] - com[ligand["mask"]]
        fragment_sizes = scatter_add(
            ligand["known_h"].float(), index=ligand["mask"],
            dim_size=len(pocket["size"]),
        ).long()  # fmt: skip
        n_nodes = self.parse_num_nodes(
            ligand, pocket, num_nodes, fragment_sizes,
            append_virtual=append_virtual,
        )  # fmt: skip
        input_ligand = self.resize_ligand(ligand, n_nodes)

        z0 = self.init_ligand(n_nodes, pocket)
        z0.register_known_variables(
            known_x=input_ligand["known_x"], true_x=input_ligand["x"],
            known_h=input_ligand["known_h"], true_h=input_ligand["one_hot"],
            known_e=input_ligand["known_e"], true_e=input_ligand["bond_one_hot"],
        )  # fmt: skip
        z0.insert_known_variables()

        sampler = SAMPLERS[self.sampler_name](self)
        out = sampler(
            z0, pocket, timesteps,
            known_x=input_ligand["known_x"], known_h=input_ligand["known_h"],
            known_e=input_ligand["known_e"],
        )  # fmt: skip
        out["x"] = out["x"] + com[z0["mask"]]
        return self._to_mols(z0, out)

    def _to_mols(self, z0: Ligand, out: dict) -> dict[str, Any]:
        mask = z0["mask"].cpu()
        edge_mask = z0["bond_mask"].cpu()
        bonds = z0["bonds"].cpu()
        sizes = torch.unique(mask, return_counts=True)[1].tolist()
        offsets = []
        acc = 0
        for n in sizes:
            offsets.append(acc)
            acc += n
        res: dict[str, Any] = {
            "x": batch_to_list(out["x"].cpu(), mask),
            "atom_types": batch_to_list(out["h"].argmax(1).cpu(), mask),
            "bonds": batch_to_list_for_indices(bonds, edge_mask, offsets),
            "bond_types": batch_to_list(out["e"].argmax(1).cpu(), edge_mask),
        }
        props = None
        if self.predict_confidence:
            res["sigma_x"] = batch_to_list(out["sigma_x"].cpu(), mask)
            res["entropy_h"] = batch_to_list(out["entropy_h"].cpu(), mask)
            props = [
                {"sigma_x": a, "entropy_h": b}
                for a, b in zip(res["sigma_x"], res["entropy_h"])
            ]
        res["rdmols"] = [
            build_molecule(
                res["x"][i], res["atom_types"][i], res["bonds"][i],
                res["bond_types"][i], props[i] if props else None,
            )
            for i in range(len(res["x"]))
        ]  # fmt: skip
        return res


def real_atoms(atom_types: torch.Tensor) -> torch.Tensor:
    """Boolean mask of the non-virtual atoms of one sample."""
    return atom_types != NOATOM_IDX


__all__ = ["DEFAULT_BACKBONE", "LDDMModel", "real_atoms"]
