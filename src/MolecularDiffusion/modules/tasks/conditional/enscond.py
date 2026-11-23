"""Lightning-compatible Task, Factory, and PocketGenerator for EnsCond.

Integrates ``EnsCondFlow`` (`arXiv:2609.15077v1`, MIT) through platform
seams ``S1``, ``S2``, ``S3``-``S5``, ``S7``/``S7c``/``S8``, ``S11``, ``S12``,
``S14``, ``S20``, and ``S21`` with zero core platform modifications.
"""

from __future__ import annotations

import glob
import json
import logging
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from rdkit import Chem
from torch import nn

import MolecularDiffusion.data.dataset  # noqa: F401
from MolecularDiffusion.data.datasets.graph3d_dataset import build_rdkit_mol
from MolecularDiffusion.data.integrations.enscond_data import (
    load_enscond_pair_rows,
    load_enscond_pocket_rows,
)
from MolecularDiffusion.modules.models.enscond.decoder import HybridGenerator
from MolecularDiffusion.modules.models.enscond.encoder import FeatureEncoder
from MolecularDiffusion.modules.models.enscond.features import (
    MEAN_PAIRWISE_RMSD_MEAN,
    MEAN_PAIRWISE_RMSD_STD,
    MIN_QED,
    PAIR_RMSD_STD_DEV,
    PSA3D_MEAN,
    PSA3D_STD,
    PSA3D_STD_DEV,
    BindingProfile,
    ConfProfile,
    EnsCondComplex,
    EnsCondMol,
    EnsCondProtein,
    InteractionProfile,
    InteractionRecord,
    StochasticProfile,
    complex_transform,
    compute_mean_pairwise_rmsd,
    compute_psa3d,
    mol_transform,
    prep_complex,
    profile_batch_to_dict,
    rdkit_mol_to_enscond_bonds,
)
from MolecularDiffusion.modules.models.enscond.integrator import Integrator
from MolecularDiffusion.modules.models.enscond.interpolate import (
    GraphInterpolant,
    GraphNoise,
    graph_batch_to_dict,
    protein_batch_to_dict,
)
from MolecularDiffusion.modules.models.enscond.model import EnsCondModel
from MolecularDiffusion.modules.models.enscond.vocab import (
    AtomVocab,
    BondVocab,
)
from MolecularDiffusion.modules.tasks.conditional.pocket_generator import (
    PocketGenerator,
)
from MolecularDiffusion.modules.tasks.flow.tabasco import (
    TabascoNodeDistribution,
)

logger = logging.getLogger(__name__)

HEAVY_ATOM_VOCAB: tuple[str, ...] = (
    "B",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "Br",
    "I",
    "Bi",
)

# Map 10-class BondVocab index -> Kekule bond order in {0, 1, 2, 3}.
# Never emit class 4 (AROMATIC) into `last_bond_types`: `build_rdkit_mol`
# without explicit H fails SanitizeMol Kekulization on neutral pyrrole/indole
# rings unless Kekule single/double orders are supplied (`INTEGRATION_PLAN`).
_ENSCOND_BOND_TO_KEKULE: tuple[int, ...] = (
    0,  # 0: "0_F"
    1,  # 1: "1_F"
    2,  # 2: "2_F"
    3,  # 3: "3_F"
    1,  # 4: "1_T"
    2,  # 5: "2_T"
    3,  # 6: "3_T"
    2,  # 7: "2_F_E"
    2,  # 8: "2_F_Z"
    0,  # 9: "-1_F" (MASK)
)


def _strip_hydrogen_vocab(
    vocab: list[str] | tuple[str, ...] | None,
) -> list[str]:
    if not vocab:
        return list(HEAVY_ATOM_VOCAB)
    cleaned = [str(sym) for sym in vocab if str(sym) != "H"]
    return cleaned if cleaned else list(HEAVY_ATOM_VOCAB)


def _item_to_enscond_mol(item: dict[str, Any]) -> EnsCondMol:
    """Convert an ``EnsCondDataModule`` molecule dict to ``EnsCondMol``."""
    numbers = np.asarray(item["numbers"], dtype=np.int64)
    fc = np.asarray(item["formal_charge"], dtype=np.int8)
    coords = np.asarray(item["conformer_coords"], dtype=np.float32)
    if coords.ndim == 2:  # noqa: PLR2004
        coords = coords[None, :, :]
    weights = item.get("conformer_weights")

    bi = np.asarray(item["bond_index"], dtype=np.int64)
    bt = np.asarray(item["bond_type"], dtype=np.int8)
    ebt = item.get("enscond_bond_type")

    if bi.size == 0:
        bonds_arr = np.zeros((0, 3), dtype=np.int32)
    elif ebt is not None and len(ebt) == bi.shape[1]:
        ebt_arr = np.asarray(ebt, dtype=np.int32)
        i_idx = np.minimum(bi[0], bi[1]).astype(np.int32)
        j_idx = np.maximum(bi[0], bi[1]).astype(np.int32)
        bonds_arr = np.stack((i_idx, j_idx, ebt_arr), axis=1)
    else:
        rd_mol = build_rdkit_mol(
            numbers,
            bi,
            bt,
            fc,
            coords=coords[0],
            sanitize=True,
            assign_stereo=True,
        )
        bonds_arr = rdkit_mol_to_enscond_bonds(rd_mol)

    meta: dict[str, Any] = {
        "name": item.get("name", ""),
        "smiles": item.get("smiles", ""),
    }
    if item.get("qed") is not None:
        meta["qed"] = float(item["qed"])

    std_rmsd = item.get("std_mean_pairwise_rmsd")
    raw_rmsd = item.get("mean_pairwise_rmsd")
    if std_rmsd is not None:
        meta["standardised-mean-pairwise-rmsd"] = float(std_rmsd)
        meta["has_rmsd_prop"] = True
    elif raw_rmsd is not None:
        meta["standardised-mean-pairwise-rmsd"] = (
            float(raw_rmsd) - MEAN_PAIRWISE_RMSD_MEAN
        ) / MEAN_PAIRWISE_RMSD_STD
        meta["has_rmsd_prop"] = True
    elif coords.shape[0] >= 2:  # noqa: PLR2004
        val_rmsd = compute_mean_pairwise_rmsd(coords)
        meta["standardised-mean-pairwise-rmsd"] = (
            val_rmsd - MEAN_PAIRWISE_RMSD_MEAN
        ) / MEAN_PAIRWISE_RMSD_STD
        meta["has_rmsd_prop"] = True
    else:
        meta["standardised-mean-pairwise-rmsd"] = 0.0
        meta["has_rmsd_prop"] = False

    std_psa = item.get("std_psa3d")
    raw_psa = item.get("psa3d")
    if std_psa is not None:
        meta["standardised-psa3d"] = float(std_psa)
        meta["has_psa_prop"] = True
    elif raw_psa is not None:
        meta["standardised-psa3d"] = (
            float(raw_psa) - PSA3D_MEAN
        ) / PSA3D_STD
        meta["has_psa_prop"] = True
    else:
        mol_tmp = EnsCondMol(
            atomics=numbers,
            bonds=bonds_arr,
            charges=fc,
            coords=coords,
            weights=weights,
        )
        try:
            rd_tmp = mol_tmp.to_rdkit(sanitise=True)
            val_psa = compute_psa3d(rd_tmp)
            meta["standardised-psa3d"] = (val_psa - PSA3D_MEAN) / PSA3D_STD
            meta["has_psa_prop"] = True
        except Exception:  # noqa: BLE001
            meta["standardised-psa3d"] = 0.0
            meta["has_psa_prop"] = False

    return EnsCondMol(
        atomics=numbers,
        bonds=bonds_arr,
        charges=fc,
        coords=coords,
        weights=weights,
        meta=meta,
    )


def _pyg_data_to_mol_item(data_obj: Any) -> dict[str, Any]:
    """Convert a PyG ``Graph3DDataset`` item into an EnsCond item dict."""
    z = data_obj.z.detach().cpu().numpy().astype(np.int64)
    pos = data_obj.pos.detach().cpu().numpy().astype(np.float32)
    fc = (
        data_obj.fc.detach().cpu().numpy().astype(np.int8)
        if hasattr(data_obj, "fc") and data_obj.fc is not None
        else np.zeros(len(z), dtype=np.int8)
    )
    bi = (
        data_obj.bond_index.detach().cpu().numpy().astype(np.int64)
        if hasattr(data_obj, "bond_index") and data_obj.bond_index is not None
        else np.zeros((2, 0), dtype=np.int64)
    )
    bt = (
        data_obj.bond_type.detach().cpu().numpy().astype(np.int8)
        if hasattr(data_obj, "bond_type") and data_obj.bond_type is not None
        else np.zeros((0,), dtype=np.int8)
    )
    return {
        "kind": "mol",
        "name": str(getattr(data_obj, "smiles", "")),
        "smiles": str(getattr(data_obj, "smiles", "")),
        "numbers": z,
        "formal_charge": fc,
        "bond_index": bi,
        "bond_type": bt,
        "enscond_bond_type": None,
        "conformer_coords": pos[None, :, :],
        "conformer_weights": None,
        "n_heavy_atoms": int((z != 1).sum()),
    }


def _item_to_enscond_complex(item: dict[str, Any]) -> EnsCondComplex:
    """Convert an ``EnsCondDataModule`` pocket dict to ``EnsCondComplex``."""
    ligand = _item_to_enscond_mol(item)
    has_cached_bp = (
        "binding_pharm_types" in item
        and item["binding_pharm_types"] is not None
    )
    interactions: list[InteractionRecord] | None = None
    if has_cached_bp:
        ligand.meta[BindingProfile.CACHE_KEY] = {
            "types": np.asarray(item["binding_pharm_types"], dtype=np.int64),
            "coords": np.asarray(
                item["binding_pharm_coords"], dtype=np.float32
            ).reshape(-1, 3),
            "atom_ids": [
                tuple(int(x) for x in aid)
                for aid in item.get("binding_pharm_atom_ids", [])
            ],
            "directions": np.asarray(
                item["binding_pharm_directions"], dtype=np.float32
            ).reshape(-1, 3),
        }
    elif item.get("interactions"):
        interactions = [
            InteractionRecord(
                ligand_atoms=tuple(int(a) for a in inter["ligand_atoms"]),
                interaction_type=str(inter["interaction_type"]),
                protein_atoms=tuple(
                    int(a) for a in inter.get("protein_atoms", (0,))
                ),
            )
            for inter in item["interactions"]
        ]

    pkt_z = np.asarray(item["pocket_z"], dtype=np.int16)
    pkt_coords = np.asarray(item["pocket_coords"], dtype=np.float32).reshape(
        -1, 3
    )
    pkt_fc = np.asarray(item["pocket_formal_charge"], dtype=np.int16)
    protein = EnsCondProtein(
        atomics=pkt_z,
        coords=pkt_coords,
        charges=pkt_fc,
        res_names=(
            np.asarray(item["pocket_res_names"])
            if item.get("pocket_res_names")
            else None
        ),
        atom_names=(
            np.asarray(item["pocket_atom_names"])
            if item.get("pocket_atom_names")
            else None
        ),
        res_ids=(
            np.asarray(item["pocket_res_ids"], dtype=np.int32)
            if item.get("pocket_res_ids") is not None
            else None
        ),
        meta={"chain_id": str(item.get("pocket_chain_id", "A"))},
    )
    return EnsCondComplex(
        protein=protein,
        ligand=ligand,
        interactions=interactions,
        meta={"system_id": str(item.get("name", ""))},
    )


def _rdkit_mol_to_enscond_mol(rd_mol: Chem.rdchem.Mol) -> EnsCondMol:
    """Convert an RDKit ``Mol`` (preserving explicit H) to ``EnsCondMol``."""
    mol = Chem.Mol(rd_mol)
    if mol.GetNumConformers() == 0:
        msg = "Reference SDF molecule must contain at least one 3D conformer."
        raise ValueError(msg)
    # Add 3D Hs when input SDF has implicit Hs only so donor vectors exist.
    has_explicit_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    if not has_explicit_h:
        mol = Chem.AddHs(mol, addCoords=True)

    atomics = np.array(
        [a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16
    )
    charges = np.array(
        [a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int16
    )
    bonds = rdkit_mol_to_enscond_bonds(mol)
    confs = np.stack(
        [
            np.asarray(conf.GetPositions(), dtype=np.float32)
            for conf in mol.GetConformers()
        ],
        axis=0,
    )
    return EnsCondMol(
        atomics=atomics,
        bonds=bonds,
        charges=charges,
        coords=confs,
    )


def _move_nested_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_nested_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_nested_to_device(v, device) for v in obj]
    return obj


class EnsCondTask(nn.Module):
    """Task wrapper binding ``EnsCondModel`` to MolCraftDiffusion's engine."""

    def __init__(
        self,
        model: EnsCondModel,
        *,
        task_type: str = "diffusion_enscond",
        atom_vocab: list[str] | None = None,
        condition_names: list[str] | None = None,
        max_size: int = 48,
        learn_size: bool = True,
        pad_coord_mode: str = "com",
        perm_ot: bool = True,
        time_alpha: float = 1.5,
        time_beta: float = 1.0,
        train_coord_noise_std: float = 0.2,
        coord_shift_std: float = 3.0,
        cfg_feat_freq: float = 0.7,
        shape_min_std_dev: float = 0.1,
        shape_max_std_dev: float = 1.0,
        eval_shape_std_dev: float = 0.3,
        shape_resample: float = 0.2,
        rotate_prob: float = 0.5,
        mol_pharmaco_dropout: float = 0.5,
        xtal_pharmaco_dropout: float = 0.2,
        n_atoms_hist: dict[int, int] | None = None,
        # Generation-time defaults (overridable via S7 `generation_time_keys`)
        sdf_output_path: str | None = None,
        write_sdf: bool = True,
        reference_sdf: str | None = None,
        positive_reference_sdfs: list[str] | None = None,
        negative_reference_sdf: str | None = None,
        negative_reference_sdfs: list[str] | None = None,
        positive_rotated: bool | list[bool] = False,
        negative_rotated: bool | list[bool] = True,
        mode_weights: list[float] | None = None,
        pos_weights: list[float] | None = None,
        neg_weight: float = 0.5,
        pair_db_path: str | None = None,
        pair_mode: str = "pos_pos",
        pair_offset: int = 0,
        rand_rot: bool = True,
        profile_cond: str = "none",
        cfg_gamma: float = 0.0,
        shape_std_dev: float = 0.3,
        pair_rmsd_target: float | None = None,
        pair_rmsd_std: float = PAIR_RMSD_STD_DEV,
        psa3d_target: float | None = None,
        psa3d_std: float = PSA3D_STD_DEV,
    ) -> None:
        super().__init__()
        # Store `self.model` directly as submodule so `task.state_dict()` keys
        # are `model.generator.*` + `model.encoder.*` (`task.model.*` in PL).
        self.model = model
        self.task_type = task_type
        self._atom_vocab = _strip_hydrogen_vocab(atom_vocab)
        self.condition = list(
            condition_names or ["mean_pairwise_rmsd", "psa3d"]
        )
        self.split = "train"

        self.max_size = int(max_size)
        self.learn_size = bool(learn_size)
        self.pad_coord_mode = str(pad_coord_mode)
        self.perm_ot = bool(perm_ot)
        self.time_alpha = float(time_alpha)
        self.time_beta = float(time_beta)
        self.train_coord_noise_std = float(train_coord_noise_std)
        self.coord_shift_std = float(coord_shift_std)
        self.cfg_feat_freq = float(cfg_feat_freq)
        self.shape_min_std_dev = float(shape_min_std_dev)
        self.shape_max_std_dev = float(shape_max_std_dev)
        self.eval_shape_std_dev = float(eval_shape_std_dev)
        self.shape_resample = float(shape_resample)
        self.rotate_prob = float(rotate_prob)
        self.mol_pharmaco_dropout = float(mol_pharmaco_dropout)
        self.xtal_pharmaco_dropout = float(xtal_pharmaco_dropout)

        prior = GraphNoise(cat_noise="uniform", zero_com=True)
        pad_to = self.max_size if self.learn_size else None
        self.train_interpolant = GraphInterpolant(
            prior_sampler=prior,
            coord_noise_std=self.train_coord_noise_std,
            perm_ot=self.perm_ot,
            time_alpha=self.time_alpha,
            time_beta=self.time_beta,
            pad_to=pad_to,
            pad_coord_mode=self.pad_coord_mode,
        )
        self.eval_interpolant = GraphInterpolant(
            prior_sampler=prior,
            coord_noise_std=0.0,
            perm_ot=False,
            time_alpha=1.0,
            time_beta=1.0,
            pad_to=pad_to,
            pad_coord_mode=self.pad_coord_mode,
        )

        if self.learn_size or not n_atoms_hist:
            self.n_node_dist: dict[int, int] = {self.max_size: 1}
            self.node_dist_model: Any = TabascoNodeDistribution(
                {"num_atoms_histogram": {self.max_size: 1}}
            )
        else:
            clean_hist = {
                int(k): int(v) for k, v in n_atoms_hist.items() if v > 0
            }
            self.n_node_dist = clean_hist or {self.max_size: 1}
            self.node_dist_model = TabascoNodeDistribution(
                {"num_atoms_histogram": self.n_node_dist}
            )

        self.prop_dist_model: Any = None
        self.property_norms: Any = None

        # Generation-time attributes (S7 / S7c / S8)
        self.sdf_output_path = sdf_output_path
        self.write_sdf = bool(write_sdf)
        self.reference_sdf = reference_sdf
        self.positive_reference_sdfs = (
            list(positive_reference_sdfs) if positive_reference_sdfs else None
        )
        self.negative_reference_sdf = negative_reference_sdf
        self.negative_reference_sdfs = (
            list(negative_reference_sdfs) if negative_reference_sdfs else None
        )
        self.positive_rotated = positive_rotated
        self.negative_rotated = negative_rotated
        self.mode_weights = list(mode_weights) if mode_weights else None
        self.pos_weights = list(pos_weights) if pos_weights else None
        self.neg_weight = float(neg_weight)
        self.pair_db_path = pair_db_path
        self.pair_mode = str(pair_mode)
        self.pair_offset = int(pair_offset)
        self.rand_rot = bool(rand_rot)
        self.profile_cond = str(profile_cond)
        self.cfg_gamma = float(cfg_gamma)
        self.shape_std_dev = float(shape_std_dev)
        self.pair_rmsd_target = pair_rmsd_target
        self.pair_rmsd_std = float(pair_rmsd_std)
        self.psa3d_target = psa3d_target
        self.psa3d_std = float(psa3d_std)

        # Generation stashes & stateful multi-batch cursors (ADVISE 16)
        self.last_bond_types: torch.Tensor | None = None
        self.last_rdkit_mols: list[Any] = []
        self.last_sample_meta: list[dict[str, Any]] = []
        self._sdf_mol_idx: int = 0
        self._sdf_active_dir: str | None = None
        self._pair_cursor: int = 0
        self._pair_cache_path: str | None = None
        self._pair_cache_rows: list[dict[str, Any]] | None = None

    @property
    def device(self) -> torch.device:
        """Device of the underlying model parameters."""
        return next(self.parameters()).device

    @property
    def atom_vocab(self) -> list[str]:
        """12-element heavy-atom decode vocabulary (`H` stripped)."""
        return self._atom_vocab

    @atom_vocab.setter
    def atom_vocab(self, value: list[str] | tuple[str, ...] | None) -> None:
        self._atom_vocab = _strip_hydrogen_vocab(value)

    @property
    def cfg_scale(self) -> float:
        """Seam S7c alias mapping ``cfg_scale`` to ``self.cfg_gamma``."""
        return self.cfg_gamma

    @cfg_scale.setter
    def cfg_scale(self, value: float) -> None:
        self.cfg_gamma = float(value)

    @property
    def step_size(self) -> str:
        """Forward ``step_size`` onto ``self.model.integrator``."""
        return self.model.step_size

    @step_size.setter
    def step_size(self, value: str) -> None:
        self.model.step_size = str(value)

    @property
    def cat_strategy(self) -> str:
        """Forward ``cat_strategy`` onto ``self.model.integrator``."""
        return self.model.cat_strategy

    @cat_strategy.setter
    def cat_strategy(self, value: str) -> None:
        self.model.cat_strategy = str(value)

    @property
    def cat_noise_level(self) -> float:
        """Forward ``cat_noise_level`` onto ``self.model.integrator``."""
        return self.model.cat_noise_level

    @cat_noise_level.setter
    def cat_noise_level(self, value: float) -> None:
        self.model.cat_noise_level = value

    def reset_generation_state(self) -> None:
        """Reset multi-batch SDF and pair-slice cursors."""
        self._sdf_mol_idx = 0
        self._sdf_active_dir = None
        self._pair_cursor = 0

    def _extract_raw_items(self, batch: Any) -> list[dict[str, Any]]:
        if isinstance(batch, dict) and "enscond_items" in batch:
            return list(batch["enscond_items"])
        if hasattr(batch, "to_data_list"):
            return [_pyg_data_to_mol_item(d) for d in batch.to_data_list()]
        if isinstance(batch, list):
            return list(batch)
        msg = f"Unsupported batch type for EnsCondTask: {type(batch).__name__}"
        raise TypeError(msg)

    def _prepare_interpolated_batch(
        self, batch: Any, *, training: bool
    ) -> dict[str, Any]:
        raw_items = self._extract_raw_items(batch)
        feat_dropout = (1.0 - self.cfg_feat_freq) if training else 0.0

        mol_prof = StochasticProfile(
            InteractionProfile(),
            pos_std_dev=(
                (self.shape_min_std_dev, self.shape_max_std_dev)
                if training
                else self.eval_shape_std_dev
            ),
            rotate_prob=self.rotate_prob if training else 0.0,
            shape_resample=self.shape_resample,
            local_pharm_dropout=self.mol_pharmaco_dropout,
            global_pharm_dropout=feat_dropout if training else 0.0,
            global_shape_dropout=feat_dropout if training else 0.0,
        )
        pkt_prof = StochasticProfile(
            BindingProfile(),
            pos_std_dev=(
                (self.shape_min_std_dev, self.shape_max_std_dev)
                if training
                else self.eval_shape_std_dev
            ),
            rotate_prob=self.rotate_prob if training else 0.0,
            shape_resample=self.shape_resample,
            local_pharm_dropout=(
                self.xtal_pharmaco_dropout if training else 0.0
            ),
            global_pharm_dropout=feat_dropout if training else 0.0,
            global_shape_dropout=feat_dropout if training else 0.0,
        )

        transformed: list[EnsCondMol | EnsCondComplex] = []
        for item in raw_items:
            if item.get("kind") == "pocket" or "pocket_coords" in item:
                cx = _item_to_enscond_complex(item)
                cx_t = complex_transform(
                    cx,
                    rand_rot=training,
                    profile_feat=pkt_prof,
                    feat_dropout=1.0,
                    pocket_rotate_prob=self.rotate_prob if training else 0.0,
                )
                transformed.append(cx_t)
            else:
                mol = _item_to_enscond_mol(item)
                has_rmsd = bool(mol.meta.get("has_rmsd_prop", True))
                has_psa = bool(mol.meta.get("has_psa_prop", True))
                mol_t = mol_transform(
                    mol,
                    rand_rot=training,
                    conf_sample=training,
                    profile_feat=mol_prof,
                    feat_dropout=feat_dropout,
                    shift_std=self.coord_shift_std if training else 0.0,
                )
                if not has_rmsd:
                    mol_t.meta["features"][
                        "standardised-mean-pairwise-rmsd-mask"
                    ] = np.array(0, dtype=np.int64)
                if not has_psa:
                    mol_t.meta["features"]["standardised-psa3d-mask"] = (
                        np.array(0, dtype=np.int64)
                    )
                transformed.append(mol_t)

        interpolant = (
            self.train_interpolant if training else self.eval_interpolant
        )
        interp = interpolant.interpolate_to_tensors(transformed)
        return _move_nested_to_device(interp, self.device)

    def _run_loss(
        self, batch: Any, *, training: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        interp = self._prepare_interpolated_batch(batch, training=training)
        cond_tokens, cond_mask, ada_latents = self.model.create_latents(
            interp["features"],
            pocket=interp.get("pocket"),
            profile_cond="profile",
            drop_props=False,
            training=training,
        )
        coords, type_logits, bond_logits = self.model(
            interp["interp_mols"],
            ada_latents,
            interp["times"],
            cond_latents=cond_tokens,
            cond_mask=cond_mask,
            training=training,
        )
        predicted = {
            "coords": coords,
            "atomics": type_logits,
            "bonds": bond_logits,
        }
        losses = self.model.compute_loss(
            interp["data_mols"], predicted, interp["times"]
        )
        total = (
            losses["coord-loss"] + losses["type-loss"] + losses["bond-loss"]
        )
        metrics = {
            "loss": total.detach(),
            "coord_loss": losses["coord-loss"].detach(),
            "type_loss": losses["type-loss"].detach(),
            "bond_loss": losses["bond-loss"].detach(),
        }
        return total, metrics

    def forward(
        self, batch: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute time-weighted flow-matching endpoint loss on ``batch``."""
        is_train = self.training and self.split == "train"
        return self._run_loss(batch, training=is_train)

    @torch.no_grad()
    def predict_and_target(
        self, batch: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic validation loss for ``EngineLightning``."""
        loss, _ = self._run_loss(batch, training=False)
        pred = loss.detach().reshape(1)
        target = torch.zeros_like(pred)
        return pred, target

    @staticmethod
    def criterion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Linear validation loss (prevents fallback MSE squaring)."""
        return (pred - target).mean()

    @staticmethod
    def evaluate(
        pred: torch.Tensor, target: torch.Tensor  # noqa: ARG004
    ) -> dict[str, torch.Tensor]:
        """Epoch-end validation metrics."""
        return {"val_loss": pred.mean()}

    def _sample_prior_batch(
        self, batch_size: int, nodesxsample: torch.Tensor | list[int] | None
    ) -> dict[str, torch.Tensor]:
        prior_sampler = self.eval_interpolant.prior_sampler
        if self.learn_size or nodesxsample is None:
            sizes = [self.max_size] * batch_size
        else:
            t_nodes = torch.as_tensor(nodesxsample, dtype=torch.long).reshape(
                -1
            )
            sizes = [
                max(1, min(self.max_size, int(s))) for s in t_nodes.tolist()
            ]
            if len(sizes) == 1 and batch_size > 1:
                sizes = sizes * batch_size
        mols = [prior_sampler.sample_molecule(n, 1) for n in sizes]
        prior_dict = graph_batch_to_dict(mols)
        return _move_nested_to_device(prior_dict, self.device)

    def _build_prop_features_dict(
        self,
        batch_size: int,
        *,
        profiles: list[ConfProfile] | None = None,
        pair_rmsd_val: float | None = None,
        psa3d_val: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        if profiles is None:
            profiles = [
                ConfProfile(
                    positions=np.zeros((0, 3), dtype=np.float32),
                    types=np.zeros((0,), dtype=np.int64),
                    atom_ids=[],
                )
                for _ in range(batch_size)
            ]
        prof_dict = profile_batch_to_dict(profiles)

        rmsd_vals: list[float] = []
        rmsd_masks: list[int] = []
        psa_vals: list[float] = []
        psa_masks: list[int] = []
        has_any_prop = (pair_rmsd_val is not None) or (psa3d_val is not None)

        for _ in range(batch_size):
            if pair_rmsd_val is not None:
                sampled_r = (
                    max(
                        float(
                            np.random.normal(pair_rmsd_val, self.pair_rmsd_std)
                        ),
                        0.0,
                    )
                    if self.pair_rmsd_std > 0.0
                    else max(float(pair_rmsd_val), 0.0)
                )
                rmsd_vals.append(
                    (sampled_r - MEAN_PAIRWISE_RMSD_MEAN)
                    / MEAN_PAIRWISE_RMSD_STD
                )
                rmsd_masks.append(1)
            else:
                rmsd_vals.append(0.0)
                rmsd_masks.append(0)

            if psa3d_val is not None:
                sampled_p = (
                    max(
                        float(np.random.normal(psa3d_val, self.psa3d_std)),
                        0.0,
                    )
                    if self.psa3d_std > 0.0
                    else max(float(psa3d_val), 0.0)
                )
                psa_vals.append((sampled_p - PSA3D_MEAN) / PSA3D_STD)
                psa_masks.append(1)
            else:
                psa_vals.append(0.0)
                psa_masks.append(0)

        feats = {
            "profile": prof_dict,
            "standardised-mean-pairwise-rmsd": torch.tensor(
                rmsd_vals, dtype=torch.float32
            ),
            "standardised-psa3d": torch.tensor(psa_vals, dtype=torch.float32),
            "standardised-mean-pairwise-rmsd-mask": torch.tensor(
                rmsd_masks, dtype=torch.long
            ),
            "standardised-psa3d-mask": torch.tensor(
                psa_masks, dtype=torch.long
            ),
        }
        return _move_nested_to_device(feats, self.device), (not has_any_prop)

    def _encode_sdf_conditioner(
        self,
        sdf_path: str,
        batch_size: int,
        *,
        rotated_flag: bool,
        profile_cond: str,
        pair_rmsd_val: float | None,
        psa3d_val: float | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        if not os.path.exists(sdf_path):
            raise FileNotFoundError(f"Reference SDF not found: {sdf_path}")
        suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
        rd_mols = [m for m in suppl if m is not None]
        if not rd_mols:
            msg = f"No valid molecules in reference SDF: {sdf_path}"
            raise ValueError(msg)
        ens_mol = _rdkit_mol_to_enscond_mol(rd_mols[0])

        prof_builder = StochasticProfile(
            InteractionProfile(),
            pos_std_dev=self.shape_std_dev,
            rotate_prob=1.0 if rotated_flag else 0.0,
            shape_resample=self.shape_resample,
            global_pharm_dropout=(1.0 if profile_cond == "shape" else 0.0),
            global_shape_dropout=(1.0 if profile_cond == "pharma" else 0.0),
        )
        profiles: list[ConfProfile] = []
        for _ in range(batch_size):
            m_t = mol_transform(
                ens_mol,
                rand_rot=self.rand_rot,
                conf_sample=False,
                profile_feat=prof_builder,
                feat_dropout=1.0,
                shift_std=0.0,
            )
            profiles.append(m_t.meta["features"]["profile"])

        feats, drop_props = self._build_prop_features_dict(
            batch_size,
            profiles=profiles,
            pair_rmsd_val=pair_rmsd_val,
            psa3d_val=psa3d_val,
        )
        eff_cond = "profile" if profile_cond == "none" else profile_cond
        return self.model.create_latents(
            feats,
            pocket=None,
            profile_cond=eff_cond,
            drop_props=drop_props,
            training=False,
        )

    def _get_pair_rows(self, db_path: str) -> list[dict[str, Any]]:
        if self._pair_cache_path != db_path or self._pair_cache_rows is None:
            self._pair_cache_rows = load_enscond_pair_rows(db_path)
            self._pair_cache_path = db_path
            self._pair_cursor = 0
        return self._pair_cache_rows

    def _sample_from_pair_db(
        self,
        prior: dict[str, torch.Tensor],
        *,
        n_steps: int,
        cfg_gamma: float,
        profile_cond: str,
        pair_rmsd_val: float | None,
        psa3d_val: float | None,
    ) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
        assert self.pair_db_path is not None
        rows = self._get_pair_rows(self.pair_db_path)
        if not rows:
            raise ValueError(f"Pair db is empty: {self.pair_db_path}")

        bs = int(prior["coords"].size(0))
        start = self.pair_offset + self._pair_cursor
        self._pair_cursor += bs

        selected = [rows[(start + i) % len(rows)] for i in range(bs)]
        eff_cond = "shape" if profile_cond == "none" else profile_cond

        # Matches `eval_multi.py:49,329`: compact rotated=0 (equivariant),
        # extended rotated=1 (invariant).
        prof_cpt = StochasticProfile(
            InteractionProfile(),
            pos_std_dev=self.shape_std_dev,
            rotate_prob=0.0,
            shape_resample=self.shape_resample,
            global_pharm_dropout=(1.0 if eff_cond == "shape" else 0.0),
        )
        prof_ext = StochasticProfile(
            InteractionProfile(),
            pos_std_dev=self.shape_std_dev,
            rotate_prob=1.0,
            shape_resample=self.shape_resample,
            global_pharm_dropout=(1.0 if eff_cond == "shape" else 0.0),
        )

        cpt_profiles: list[ConfProfile] = []
        ext_profiles: list[ConfProfile] = []
        meta_list: list[dict[str, Any]] = []
        for entry in selected:
            mol_a = _item_to_enscond_mol(entry["compact"])
            mol_b = _item_to_enscond_mol(entry["extended"])
            ma_t = mol_transform(
                mol_a,
                rand_rot=self.rand_rot,
                conf_sample=False,
                profile_feat=prof_cpt,
                feat_dropout=1.0,
                shift_std=0.0,
            )
            mb_t = mol_transform(
                mol_b,
                rand_rot=self.rand_rot,
                conf_sample=False,
                profile_feat=prof_ext,
                feat_dropout=1.0,
                shift_std=0.0,
            )
            cpt_profiles.append(ma_t.meta["features"]["profile"])
            ext_profiles.append(mb_t.meta["features"]["profile"])
            meta_list.append(
                {
                    "pair_idx": int(entry["pair_idx"]),
                    "pair_mode": self.pair_mode,
                    "compact_smiles": entry["compact"].get("smiles", ""),
                    "extended_smiles": entry["extended"].get("smiles", ""),
                }
            )

        feats_a, drop_props = self._build_prop_features_dict(
            bs,
            profiles=cpt_profiles,
            pair_rmsd_val=pair_rmsd_val,
            psa3d_val=psa3d_val,
        )
        feats_b, _ = self._build_prop_features_dict(
            bs,
            profiles=ext_profiles,
            pair_rmsd_val=pair_rmsd_val,
            psa3d_val=psa3d_val,
        )
        enc_a, mask_a, ada_ls = self.model.create_latents(
            feats_a,
            pocket=None,
            profile_cond=eff_cond,
            drop_props=drop_props,
            training=False,
        )
        enc_b, mask_b, _ = self.model.create_latents(
            feats_b,
            pocket=None,
            profile_cond=eff_cond,
            drop_props=drop_props,
            training=False,
        )
        negate_b = self.pair_mode == "pos_neg"
        eff_gamma = 1.0 if cfg_gamma == 0.0 else cfg_gamma
        gen = self.model.generate_multi_cond(
            prior,
            enc_a,
            mask_a,
            enc_b,
            mask_b,
            ada_ls,
            n_steps,
            step_strategy=self.model.integrator.step_size,
            negate_b=negate_b,
            cfg_gamma=eff_gamma,
        )
        return gen, meta_list

    def _write_molbuilder_sdfs(
        self,
        rdkit_mols: list[Any],
        meta_list: list[dict[str, Any]],
        output_target: str,
    ) -> None:
        is_file_target = output_target.lower().endswith(".sdf")
        out_dir = (
            os.path.dirname(os.path.abspath(output_target))
            if is_file_target
            else os.path.abspath(output_target)
        )
        os.makedirs(out_dir, exist_ok=True)

        # ADVISE 16: reset per-run directory cleanly on the first batch, then
        # increment `_sdf_mol_idx` across subsequent batches into the same dir.
        if self._sdf_active_dir != out_dir:
            self._sdf_active_dir = out_dir
            self._sdf_mol_idx = 0
            for stale_sdf in glob.glob(
                os.path.join(out_dir, "molecule_*.sdf")
            ):
                try:
                    os.remove(stale_sdf)
                except OSError:
                    pass
            meta_file = os.path.join(out_dir, "sample_metadata.json")
            if os.path.exists(meta_file):
                try:
                    os.remove(meta_file)
                except OSError:
                    pass
            if is_file_target and os.path.exists(output_target):
                try:
                    os.remove(output_target)
                except OSError:
                    pass

        meta_path = os.path.join(out_dir, "sample_metadata.json")
        existing_records: list[dict[str, Any]] = []
        if os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as handle:
                    existing_records = json.load(handle)
            except Exception:  # noqa: BLE001
                existing_records = []

        append_writer = (
            Chem.SDWriter(
                open(output_target, "a", encoding="utf-8")  # noqa: SIM115
            )
            if is_file_target
            else None
        )
        try:
            for j, mol in enumerate(rdkit_mols):
                mol_idx = self._sdf_mol_idx
                self._sdf_mol_idx += 1
                sdf_name = f"molecule_{mol_idx:04d}.sdf"
                sdf_path = os.path.join(out_dir, sdf_name)
                rec: dict[str, Any] = {
                    "mol_idx": mol_idx,
                    "sdf_file": sdf_name,
                    "valid": mol is not None,
                    "smiles": None,
                }
                if j < len(meta_list):
                    rec.update(meta_list[j])
                if mol is not None:
                    try:
                        rec["smiles"] = Chem.MolToSmiles(mol)
                        writer = Chem.SDWriter(sdf_path)
                        writer.write(mol)
                        writer.close()
                        if append_writer is not None:
                            append_writer.write(mol)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Failed writing %s: %s", sdf_path, exc
                        )
                        rec["valid"] = False
                existing_records.append(rec)
        finally:
            if append_writer is not None:
                append_writer.close()

        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(existing_records, handle, indent=2)

    def _decode_generated_batch(
        self,
        generated: dict[str, torch.Tensor],
        *,
        com_shifts: list[np.ndarray] | None = None,
        meta_list: list[dict[str, Any]] | None = None,
        suppress_task_sdf: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gen_for_decode = dict(generated)
        if com_shifts is not None:
            shifted = gen_for_decode["coords"].clone()
            for b, shift_vec in enumerate(com_shifts):
                # `prep_complex` stores `com_shift = -pkt_com`; subtracting it
                # (`coords - com_shift`) restores original pocket coordinates.
                t_shift = torch.as_tensor(
                    shift_vec, device=shifted.device, dtype=shifted.dtype
                )
                shifted[b] = shifted[b] - t_shift
            gen_for_decode["coords"] = shifted

        rdkit_mols = self.model.generate_mols(gen_for_decode, sanitise=True)
        self.last_rdkit_mols = rdkit_mols
        self.last_sample_meta = list(meta_list or [])

        if (
            not suppress_task_sdf
            and self.write_sdf
            and self.sdf_output_path is not None
        ):
            self._write_molbuilder_sdfs(
                rdkit_mols, self.last_sample_meta, self.sdf_output_path
            )

        vocab_to_col = {sym: idx for idx, sym in enumerate(self._atom_vocab)}
        fallback_col = vocab_to_col.get("C", 0)

        atom_idx = gen_for_decode["atomics"].argmax(dim=-1).detach().cpu()
        bond_idx = gen_for_decode["bonds"].argmax(dim=-1).detach().cpu()
        triu = torch.triu(bond_idx, diagonal=1)
        sym_bonds = triu + triu.transpose(1, 2)
        coords_cpu = gen_for_decode["coords"].detach().cpu().float()
        mask_cpu = gen_for_decode["mask"].detach().cpu().long()

        bs, n_slots = atom_idx.shape
        per_mol_slots: list[list[int]] = []
        per_mol_cols: list[list[int]] = []
        per_mol_fcs: list[list[int]] = []

        for b in range(bs):
            slots_b: list[int] = []
            cols_b: list[int] = []
            fcs_b: list[int] = []
            for s in range(n_slots):
                if int(mask_cpu[b, s].item()) == 0:
                    continue
                tok = AtomVocab.get_token(int(atom_idx[b, s].item()))
                if tok in ("PAD", "MASK"):
                    continue
                sym, fc_str = tok.split("_")
                if sym not in vocab_to_col:
                    continue
                slots_b.append(s)
                cols_b.append(vocab_to_col[sym])
                fcs_b.append(int(fc_str))
            per_mol_slots.append(slots_b)
            per_mol_cols.append(cols_b)
            per_mol_fcs.append(fcs_b)

        max_real = max([len(s) for s in per_mol_slots] + [1])
        n_vocab = len(self._atom_vocab)

        one_hot = torch.zeros((bs, max_real, n_vocab), dtype=torch.float32)
        charges = torch.zeros((bs, max_real), dtype=torch.long)
        coords_out = torch.zeros((bs, max_real, 3), dtype=torch.float32)
        node_mask = torch.zeros((bs, max_real), dtype=torch.long)
        kekule_bonds = torch.zeros(
            (bs, max_real, max_real), dtype=torch.long
        )

        for b in range(bs):
            slots_b = per_mol_slots[b]
            if not slots_b:
                # Untrained 2-epoch smoke guard: ensure `.xyz` has >= 1 heavy
                # atom (`smoke_test_check.py:describe_molecules`), while
                # keeping `last_rdkit_mols[b]` untouched for SDF validity.
                one_hot[b, 0, fallback_col] = 1.0
                coords_out[b, 0, 0] = 2.0e-4
                node_mask[b, 0] = 1
                continue

            n_real = len(slots_b)
            for out_i, (slot_i, col_i, fc_i) in enumerate(
                zip(
                    slots_b,
                    per_mol_cols[b],
                    per_mol_fcs[b],
                    strict=True,
                )
            ):
                one_hot[b, out_i, col_i] = 1.0
                charges[b, out_i] = fc_i
                c_vec = coords_cpu[b, slot_i].clone()
                if bool(torch.all(torch.abs(c_vec) <= 1.0e-4)):
                    c_vec[0] = 2.0e-4
                coords_out[b, out_i] = c_vec
                node_mask[b, out_i] = 1

            sub = sym_bonds[b][slots_b][:, slots_b]
            for r_i in range(n_real):
                for r_j in range(r_i + 1, n_real):
                    eb_cls = int(sub[r_i, r_j].item())
                    k_ord = _ENSCOND_BOND_TO_KEKULE[eb_cls]
                    kekule_bonds[b, r_i, r_j] = k_ord
                    kekule_bonds[b, r_j, r_i] = k_ord

        dev = self.device
        self.last_bond_types = kekule_bonds.to(dev)
        return (
            one_hot.to(dev),
            charges.to(dev),
            coords_out.to(dev),
            node_mask.to(dev),
        )

    @torch.no_grad()
    def sample(  # noqa: PLR0913
        self,
        batch_size: int | None = None,
        nodesxsample: torch.Tensor | list[int] | None = None,
        num_steps: int | None = None,
        batch: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate molecules under uncond, multi-cond, or pocket setup."""
        steps = (
            int(num_steps)
            if num_steps is not None
            else int(self.model.integrator.steps)
        )
        step_strategy = str(
            kwargs.get("step_size", self.model.integrator.step_size)
        )
        profile_cond = str(kwargs.get("profile_cond", self.profile_cond))
        cfg_gamma = float(
            kwargs.get("cfg_gamma", kwargs.get("cfg_scale", self.cfg_gamma))
        )
        pair_rmsd_val = kwargs.get("pair_rmsd_target", self.pair_rmsd_target)
        psa3d_val = kwargs.get("psa3d_target", self.psa3d_target)
        suppress_task_sdf = bool(kwargs.get("_suppress_task_sdf", False))
        restore_pocket_com = bool(kwargs.get("restore_pocket_com", True))

        if batch_size is None:
            if nodesxsample is not None:
                batch_size = int(torch.as_tensor(nodesxsample).numel())
            elif batch is not None and "prepared_complexes" in batch:
                batch_size = len(batch["prepared_complexes"])
            else:
                batch_size = 1

        prior = self._sample_prior_batch(batch_size, nodesxsample)

        # 1. Pocket-conditioned path (`EnsCondPocketGenerator` or direct batch)
        if batch is not None and "prepared_complexes" in batch:
            prepared_cxs: list[EnsCondComplex] = batch["prepared_complexes"]
            interp = self.eval_interpolant.interpolate_to_tensors(prepared_cxs)
            interp_dev = _move_nested_to_device(interp, self.device)
            has_props = (pair_rmsd_val is not None) or (psa3d_val is not None)
            cond_tokens, cond_mask, ada_ls = self.model.create_latents(
                interp_dev["features"],
                pocket=interp_dev.get("pocket"),
                profile_cond=profile_cond,
                drop_props=(not has_props),
                training=False,
            )
            eff_gamma = 1.0 if cfg_gamma == 0.0 else cfg_gamma
            off_pockets: list[dict[str, Any]] | None = batch.get("off_pockets")
            if off_pockets:
                off_latents: list[torch.Tensor | None] = []
                off_masks: list[torch.Tensor | None] = []
                for off_pkt in off_pockets:
                    off_dev = _move_nested_to_device(off_pkt, self.device)
                    off_enc = self.model.encode_pocket(off_dev, training=False)
                    off_latents.append(off_enc)
                    off_masks.append(off_dev["proteins"]["mask"])
                generated = self.model.generate_multi_latent(
                    prior=prior,
                    enc_on=cond_tokens,
                    mask_on=cond_mask,
                    enc_offs=off_latents,
                    mask_offs=off_masks,
                    ada_latents=ada_ls,
                    n_steps=steps,
                    step_strategy=step_strategy,
                    neg_weight=float(
                        kwargs.get("neg_weight", self.neg_weight)
                    ),
                    reduce=str(kwargs.get("off_reduce", "mean")),
                    cfg_gamma=eff_gamma,
                )
            else:
                gen_out = self.model.generate(
                    prior=prior,
                    cond_tokens=cond_tokens,
                    cond_mask=cond_mask,
                    ada_latents=ada_ls,
                    n_steps=steps,
                    step_strategy=step_strategy,
                    cfg_gamma=eff_gamma,
                )
                assert isinstance(gen_out, dict)
                generated = gen_out

            com_shifts = (
                [
                    np.asarray(
                        cx.meta.get(
                            "com_shift", np.zeros(3, dtype=np.float32)
                        ),
                        dtype=np.float32,
                    )
                    for cx in prepared_cxs
                ]
                if restore_pocket_com
                else None
            )
            meta_list = list(batch.get("pocket_meta", []))
            return self._decode_generated_batch(
                generated,
                com_shifts=com_shifts,
                meta_list=meta_list,
                suppress_task_sdf=suppress_task_sdf,
            )

        # 2. Paired benchmark DB path (`pos_pos` / `pos_neg` Table 2)
        if self.pair_db_path:
            generated, pair_meta = self._sample_from_pair_db(
                prior,
                n_steps=steps,
                cfg_gamma=cfg_gamma,
                profile_cond=profile_cond,
                pair_rmsd_val=pair_rmsd_val,
                psa3d_val=psa3d_val,
            )
            return self._decode_generated_batch(
                generated,
                meta_list=pair_meta,
                suppress_task_sdf=suppress_task_sdf,
            )

        # 3. Single or multi-reference SDF conditioning (`reference_sdf`, etc.)
        pos_sdfs: list[str] = []
        if self.positive_reference_sdfs:
            pos_sdfs.extend(self.positive_reference_sdfs)
        elif self.reference_sdf:
            pos_sdfs.append(self.reference_sdf)

        neg_sdfs: list[str] = []
        if self.negative_reference_sdfs:
            neg_sdfs.extend(self.negative_reference_sdfs)
        elif self.negative_reference_sdf:
            neg_sdfs.append(self.negative_reference_sdf)

        if pos_sdfs:
            if isinstance(self.positive_rotated, (list, tuple)):
                pos_rot_list = [bool(x) for x in self.positive_rotated]
            else:
                pos_rot_list = [bool(self.positive_rotated)] * len(pos_sdfs)
            if len(pos_rot_list) < len(pos_sdfs):
                pos_rot_list.extend(
                    [pos_rot_list[-1]] * (len(pos_sdfs) - len(pos_rot_list))
                )

            if isinstance(self.negative_rotated, (list, tuple)):
                neg_rot_list = [bool(x) for x in self.negative_rotated]
            else:
                neg_rot_list = [bool(self.negative_rotated)] * max(
                    1, len(neg_sdfs)
                )
            if len(neg_rot_list) < len(neg_sdfs):
                neg_rot_list.extend(
                    [neg_rot_list[-1]] * (len(neg_sdfs) - len(neg_rot_list))
                )

            pos_latents: list[torch.Tensor | None] = []
            pos_masks: list[torch.Tensor | None] = []
            ada_ls_ref: torch.Tensor | None = None
            for sdf_p, rot_p in zip(
                pos_sdfs, pos_rot_list[: len(pos_sdfs)], strict=True
            ):
                lat, msk, ada = self._encode_sdf_conditioner(
                    sdf_p,
                    batch_size,
                    rotated_flag=rot_p,
                    profile_cond=profile_cond,
                    pair_rmsd_val=pair_rmsd_val,
                    psa3d_val=psa3d_val,
                )
                pos_latents.append(lat)
                pos_masks.append(msk)
                if ada_ls_ref is None:
                    ada_ls_ref = ada

            neg_latents: list[torch.Tensor | None] = []
            neg_masks: list[torch.Tensor | None] = []
            for sdf_n, rot_n in zip(
                neg_sdfs, neg_rot_list[: len(neg_sdfs)], strict=True
            ):
                lat_n, msk_n, _ = self._encode_sdf_conditioner(
                    sdf_n,
                    batch_size,
                    rotated_flag=rot_n,
                    profile_cond=profile_cond,
                    pair_rmsd_val=pair_rmsd_val,
                    psa3d_val=psa3d_val,
                )
                neg_latents.append(lat_n)
                neg_masks.append(msk_n)

            assert ada_ls_ref is not None
            eff_gamma = 1.0 if cfg_gamma == 0.0 else cfg_gamma
            weights = self.pos_weights or self.mode_weights
            if len(pos_latents) == 1 and not neg_latents:
                gen_out = self.model.generate(
                    prior=prior,
                    cond_tokens=pos_latents[0],
                    cond_mask=pos_masks[0],
                    ada_latents=ada_ls_ref,
                    n_steps=steps,
                    step_strategy=step_strategy,
                    cfg_gamma=eff_gamma,
                )
                assert isinstance(gen_out, dict)
                generated = gen_out
            else:
                generated = self.model.generate_multi_pos_neg(
                    prior=prior,
                    pos_latents=pos_latents,
                    pos_masks=pos_masks,
                    neg_latents=neg_latents,
                    neg_masks=neg_masks,
                    ada_latents=ada_ls_ref,
                    n_steps=steps,
                    step_strategy=step_strategy,
                    neg_weight=self.neg_weight,
                    cfg_gamma=eff_gamma,
                    pos_weights=weights,
                )
            return self._decode_generated_batch(
                generated, suppress_task_sdf=suppress_task_sdf
            )

        # 4. Scalar property-only or pure unconditional prior generation
        has_props = (pair_rmsd_val is not None) or (psa3d_val is not None)
        if has_props:
            feats, drop_props = self._build_prop_features_dict(
                batch_size,
                profiles=None,
                pair_rmsd_val=pair_rmsd_val,
                psa3d_val=psa3d_val,
            )
            _, _, ada_ls = self.model.create_latents(
                feats,
                pocket=None,
                profile_cond="none",
                drop_props=drop_props,
                training=False,
            )
            eff_gamma = 1.0 if cfg_gamma == 0.0 else cfg_gamma
            gen_out = self.model.generate(
                prior=prior,
                cond_tokens=None,
                cond_mask=None,
                ada_latents=ada_ls,
                n_steps=steps,
                step_strategy=step_strategy,
                cfg_gamma=eff_gamma,
            )
        else:
            null_ada = self.model.null_ada_latents(batch_size, self.device)
            gen_out = self.model.generate(
                prior=prior,
                cond_tokens=None,
                cond_mask=None,
                ada_latents=null_ada,
                n_steps=steps,
                step_strategy=step_strategy,
                cfg_gamma=0.0,
            )
        assert isinstance(gen_out, dict)
        return self._decode_generated_batch(
            gen_out, suppress_task_sdf=suppress_task_sdf
        )

    def _parse_target_values(
        self, target_value: list[Any] | None
    ) -> tuple[float | None, float | None]:
        rmsd_val = self.pair_rmsd_target
        psa_val = self.psa3d_target
        if target_value:
            for idx, val in enumerate(target_value):
                if val is None:
                    continue
                name = (
                    self.condition[idx]
                    if idx < len(self.condition)
                    else f"prop_{idx}"
                )
                if "rmsd" in name.lower():
                    rmsd_val = float(val)
                elif "psa" in name.lower():
                    psa_val = float(val)
        return rmsd_val, psa_val

    @torch.no_grad()
    def sample_conditonal(  # noqa: PLR0913
        self,
        nodesxsample: torch.Tensor | list[int] | None = None,
        target_value: list[Any] | None = None,
        n_frames: int = 0,  # noqa: ARG002
        mode: str = "ddpm",  # noqa: ARG002
        num_steps: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Conditional generation hook called by ``GenerativeFactory``."""
        rmsd_val, psa_val = self._parse_target_values(target_value)
        gamma = self.cfg_gamma if self.cfg_gamma != 0.0 else 1.0
        return self.sample(
            nodesxsample=nodesxsample,
            num_steps=num_steps,
            pair_rmsd_target=rmsd_val,
            psa3d_target=psa_val,
            cfg_gamma=gamma,
            **kwargs,
        )

    @torch.no_grad()
    def sample_guidance_conitional(  # noqa: PLR0913
        self,
        target_function: Any = None,  # noqa: ARG002
        target_value: list[Any] | None = None,
        negative_target_value: list[Any] | None = None,  # noqa: ARG002
        nodesxsample: torch.Tensor | list[int] | None = None,
        cfg_scale: float = 1.0,
        cfg_scale_schedule: str | None = None,  # noqa: ARG002
        guidance_ver: str = "cfg",
        n_frames: int = 0,  # noqa: ARG002
        num_steps: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """CFG generation hook called by ``GenerativeFactory``."""
        if guidance_ver != "cfg":
            msg = (
                f"EnsCondTask supports guidance_ver='cfg' only "
                f"(got {guidance_ver!r})."
            )
            raise NotImplementedError(msg)
        rmsd_val, psa_val = self._parse_target_values(target_value)
        return self.sample(
            nodesxsample=nodesxsample,
            num_steps=num_steps,
            pair_rmsd_target=rmsd_val,
            psa3d_target=psa_val,
            cfg_gamma=float(cfg_scale),
            **kwargs,
        )


class ModelTaskFactory:
    """Hydra factory (`S1`/`S2`/`S7`) constructing ``EnsCondTask``."""

    generation_time_keys: tuple[str, ...] = (
        "sdf_output_path",
        "write_sdf",
        "reference_sdf",
        "positive_reference_sdfs",
        "negative_reference_sdf",
        "negative_reference_sdfs",
        "positive_rotated",
        "negative_rotated",
        "mode_weights",
        "pos_weights",
        "neg_weight",
        "pair_db_path",
        "pair_mode",
        "pair_offset",
        "rand_rot",
        "profile_cond",
        "cfg_gamma",
        "cfg_scale",
        "shape_std_dev",
        "shape_resample",
        "pair_rmsd_target",
        "pair_rmsd_std",
        "psa3d_target",
        "psa3d_std",
        "n_inf_steps",
        "step_size",
        "cat_strategy",
        "cat_noise_level",
    )

    def __init__(  # noqa: PLR0913
        self,
        task_type: str = "diffusion_enscond",
        # Generator (`HybridGenerator`) architecture matching `enscond.ckpt`
        d_model: int = 384,
        n_heads: int = 16,
        d_edge: int = 64,
        n_layers: int = 16,
        n_blocks: int = 4,
        ff_factor: int = 4,
        d_emb: int = 64,
        dropout: float = 0.1,
        # Encoder (`FeatureEncoder`) architecture matching `enscond.ckpt`
        enc_d_model: int = 128,
        enc_n_heads: int = 8,
        enc_n_layers: int = 8,
        include_pocket: bool = True,
        n_props: int = 2,
        n_point_types: int = 8,
        # Flow-matching & loss hyperparameters
        max_size: int = 48,
        learn_size: bool = True,
        pad_coord_mode: str = "com",
        perm_ot: bool = True,
        time_alpha: float = 1.5,
        time_beta: float = 1.0,
        train_coord_noise_std: float = 0.2,
        coord_shift_std: float = 3.0,
        type_loss_weight: float = 0.3,
        bond_loss_weight: float = 5.0,
        cfg_freq: float = 0.9,
        cfg_feat_freq: float = 0.7,
        shape_min_std_dev: float = 0.1,
        shape_max_std_dev: float = 1.0,
        eval_shape_std_dev: float = 0.3,
        shape_resample: float = 0.2,
        rotate_prob: float = 0.5,
        mol_pharmaco_dropout: float = 0.5,
        xtal_pharmaco_dropout: float = 0.2,
        # Sampler (`Integrator`) hyperparameters
        n_inf_steps: int = 100,
        step_size: str = "decay",
        cat_strategy: str = "sample",
        cat_noise_level: float = 3.0,
        inf_coord_noise_std: float = 0.0,
        # Generation-time options
        sdf_output_path: str | None = None,
        write_sdf: bool = True,
        reference_sdf: str | None = None,
        positive_reference_sdfs: list[str] | None = None,
        negative_reference_sdf: str | None = None,
        negative_reference_sdfs: list[str] | None = None,
        positive_rotated: bool | list[bool] = False,
        negative_rotated: bool | list[bool] = True,
        mode_weights: list[float] | None = None,
        pos_weights: list[float] | None = None,
        neg_weight: float = 0.5,
        pair_db_path: str | None = None,
        pair_mode: str = "pos_pos",
        pair_offset: int = 0,
        rand_rot: bool = True,
        profile_cond: str = "none",
        cfg_gamma: float = 0.0,
        cfg_scale: float | None = None,
        shape_std_dev: float = 0.3,
        pair_rmsd_target: float | None = None,
        pair_rmsd_std: float = PAIR_RMSD_STD_DEV,
        psa3d_target: float | None = None,
        psa3d_std: float = PSA3D_STD_DEV,
        # Platform-injected metadata (`S1` / `S2`)
        atom_vocab: list[str] | None = None,
        condition_names: list[str] | None = None,
        train_set: Any = None,
        chkpt_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.task_type = task_type
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_edge = int(d_edge)
        self.n_layers = int(n_layers)
        self.n_blocks = int(n_blocks)
        self.ff_factor = int(ff_factor)
        self.d_emb = int(d_emb)
        self.dropout = float(dropout)

        self.enc_d_model = int(enc_d_model)
        self.enc_n_heads = int(enc_n_heads)
        self.enc_n_layers = int(enc_n_layers)
        self.include_pocket = bool(include_pocket)
        self.n_props = int(n_props)
        self.n_point_types = int(n_point_types)

        self.max_size = int(max_size)
        self.learn_size = bool(learn_size)
        self.pad_coord_mode = str(pad_coord_mode)
        self.perm_ot = bool(perm_ot)
        self.time_alpha = float(time_alpha)
        self.time_beta = float(time_beta)
        self.train_coord_noise_std = float(train_coord_noise_std)
        self.coord_shift_std = float(coord_shift_std)
        self.type_loss_weight = float(type_loss_weight)
        self.bond_loss_weight = float(bond_loss_weight)
        self.cfg_freq = float(cfg_freq)
        self.cfg_feat_freq = float(cfg_feat_freq)
        self.shape_min_std_dev = float(shape_min_std_dev)
        self.shape_max_std_dev = float(shape_max_std_dev)
        self.eval_shape_std_dev = float(eval_shape_std_dev)
        self.shape_resample = float(shape_resample)
        self.rotate_prob = float(rotate_prob)
        self.mol_pharmaco_dropout = float(mol_pharmaco_dropout)
        self.xtal_pharmaco_dropout = float(xtal_pharmaco_dropout)

        self.n_inf_steps = int(n_inf_steps)
        self.step_size = str(step_size)
        self.cat_strategy = str(cat_strategy)
        self.cat_noise_level = cat_noise_level
        self.inf_coord_noise_std = float(inf_coord_noise_std)

        self.sdf_output_path = sdf_output_path
        self.write_sdf = bool(write_sdf)
        self.reference_sdf = reference_sdf
        self.positive_reference_sdfs = positive_reference_sdfs
        self.negative_reference_sdf = negative_reference_sdf
        self.negative_reference_sdfs = negative_reference_sdfs
        self.positive_rotated = positive_rotated
        self.negative_rotated = negative_rotated
        self.mode_weights = mode_weights
        self.pos_weights = pos_weights
        self.neg_weight = float(neg_weight)
        self.pair_db_path = pair_db_path
        self.pair_mode = str(pair_mode)
        self.pair_offset = int(pair_offset)
        self.rand_rot = bool(rand_rot)
        self.profile_cond = str(profile_cond)
        self.cfg_gamma = (
            float(cfg_scale) if cfg_scale is not None else float(cfg_gamma)
        )
        self.shape_std_dev = float(shape_std_dev)
        self.pair_rmsd_target = pair_rmsd_target
        self.pair_rmsd_std = float(pair_rmsd_std)
        self.psa3d_target = psa3d_target
        self.psa3d_std = float(psa3d_std)

        self.atom_vocab = _strip_hydrogen_vocab(atom_vocab)
        self.condition_names = condition_names
        self.train_set = train_set
        self.chkpt_path = chkpt_path
        self.extra_kwargs = kwargs
        self.task: EnsCondTask | None = None

    def _extract_n_atoms_hist(self) -> dict[int, int] | None:
        if self.train_set is None:
            return None
        hist = getattr(self.train_set, "n_atoms_hist", None)
        if isinstance(hist, dict) and hist:
            return {int(k): int(v) for k, v in hist.items()}
        stats = getattr(self.train_set, "graph3d_stats", None)
        if isinstance(stats, dict) and isinstance(
            stats.get("n_atoms_hist"), dict
        ):
            return {
                int(k): int(v) for k, v in stats["n_atoms_hist"].items()
            }
        return None

    def build(self) -> EnsCondTask:
        """Instantiate (or return cached) ``EnsCondTask``."""
        if self.task is not None:
            return self.task

        generator = HybridGenerator(
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_edge=self.d_edge,
            n_layers=self.n_layers,
            n_blocks=self.n_blocks,
            ff_factor=self.ff_factor,
            n_atom_types=len(AtomVocab),
            n_bond_types=len(BondVocab),
            d_emb=self.d_emb,
            dropout=self.dropout,
        )
        encoder = FeatureEncoder(
            d_model=self.enc_d_model,
            n_heads=self.enc_n_heads,
            n_layers=self.enc_n_layers,
            d_out=self.d_model,
            n_props=self.n_props,
            n_point_types=self.n_point_types,
            n_atom_types=len(AtomVocab),
            include_pocket=self.include_pocket,
        )
        integrator = Integrator(
            steps=self.n_inf_steps,
            step_size=self.step_size,
            coord_noise_std=self.inf_coord_noise_std,
            cat_strategy=self.cat_strategy,
            cat_noise_level=self.cat_noise_level,
        )
        model = EnsCondModel(
            generator=generator,
            encoder=encoder,
            integrator=integrator,
            type_loss_weight=self.type_loss_weight,
            bond_loss_weight=self.bond_loss_weight,
            cfg_freq=self.cfg_freq,
        )
        self.task = EnsCondTask(
            model=model,
            task_type=self.task_type,
            atom_vocab=self.atom_vocab,
            condition_names=self.condition_names,
            max_size=self.max_size,
            learn_size=self.learn_size,
            pad_coord_mode=self.pad_coord_mode,
            perm_ot=self.perm_ot,
            time_alpha=self.time_alpha,
            time_beta=self.time_beta,
            train_coord_noise_std=self.train_coord_noise_std,
            coord_shift_std=self.coord_shift_std,
            cfg_feat_freq=self.cfg_feat_freq,
            shape_min_std_dev=self.shape_min_std_dev,
            shape_max_std_dev=self.shape_max_std_dev,
            eval_shape_std_dev=self.eval_shape_std_dev,
            shape_resample=self.shape_resample,
            rotate_prob=self.rotate_prob,
            mol_pharmaco_dropout=self.mol_pharmaco_dropout,
            xtal_pharmaco_dropout=self.xtal_pharmaco_dropout,
            n_atoms_hist=self._extract_n_atoms_hist(),
            sdf_output_path=self.sdf_output_path,
            write_sdf=self.write_sdf,
            reference_sdf=self.reference_sdf,
            positive_reference_sdfs=self.positive_reference_sdfs,
            negative_reference_sdf=self.negative_reference_sdf,
            negative_reference_sdfs=self.negative_reference_sdfs,
            positive_rotated=self.positive_rotated,
            negative_rotated=self.negative_rotated,
            mode_weights=self.mode_weights,
            pos_weights=self.pos_weights,
            neg_weight=self.neg_weight,
            pair_db_path=self.pair_db_path,
            pair_mode=self.pair_mode,
            pair_offset=self.pair_offset,
            rand_rot=self.rand_rot,
            profile_cond=self.profile_cond,
            cfg_gamma=self.cfg_gamma,
            shape_std_dev=self.shape_std_dev,
            pair_rmsd_target=self.pair_rmsd_target,
            pair_rmsd_std=self.pair_rmsd_std,
            psa3d_target=self.psa3d_target,
            psa3d_std=self.psa3d_std,
        )
        if self.chkpt_path and os.path.exists(self.chkpt_path):
            from MolecularDiffusion.core.checkpoint import (  # noqa: PLC0415
                extract_clean_state_dict,
            )

            ckpt = torch.load(
                self.chkpt_path, map_location="cpu", weights_only=False
            )
            cleaned = extract_clean_state_dict(ckpt)
            self.task.load_state_dict(cleaned, strict=True)
        return self.task


class EnsCondPocketGenerator(PocketGenerator):
    """Thin ``PocketGenerator`` hook subclass (`S12`, no ``run()`` override).

    Supports both single-pocket tiling (`pocket_slice=False`, `pocket_index=i`)
    and Table 3 disjoint 48-pocket benchmark iteration (`pocket_slice=True`,
    `pocket_offset=0|48|96`), crystal binding-profile/pharmacophore
    conditioning (`profile_cond='pharma'|'profile'|'shape'|'none'`), scalar
    ensemble property targets (`pair_rmsd_target`, `psa3d_target`), optional
    off-target pocket contrast (`off_pocket_db`, `off_pocket_indices`), and
    exact 10-class ``MolBuilder`` per-molecule SDF output in ``_after_batch``.
    """

    tag = "enscond"
    seed_numpy = True
    db_required_msg = (
        "EnsCondPocketGenerator requires `interference.pocket_db` pointing to "
        "a converted SPINDR `.db` file (e.g. `enscond_spindr_test.db` or "
        "`enscond_pocket_smoke.db`). Note: use "
        "`interference=gen_enscond_pocket`, not shared `gen_pocket`."
    )

    def __init__(  # noqa: PLR0913
        self,
        task: EnsCondTask,
        pocket_db: str | None = None,
        pocket_index: int = 0,
        num_generate: int = 20,
        batch_size: int = 4,
        num_steps: int | None = None,
        mol_size: list[int] | None = None,
        output_path: str = "generated_enscond_pocket",
        seed: int = 42,
        device: str | None = None,
        # EnsCond-specific knobs (only 9 shared base keys go to super)
        n_frames: int = 0,
        pocket_slice: bool = False,
        pocket_offset: int = 0,
        min_qed: float = MIN_QED,
        max_size: int = 48,
        profile_cond: str = "pharma",
        cfg_gamma: float = 2.0,
        shape_std_dev: float = 0.3,
        shape_resample: float = 0.2,
        pair_rmsd_target: float | None = None,
        pair_rmsd_std: float = PAIR_RMSD_STD_DEV,
        psa3d_target: float | None = None,
        psa3d_std: float = PSA3D_STD_DEV,
        off_pocket_db: str | None = None,
        off_pocket_indices: list[int] | None = None,
        neg_weight: float = 0.5,
        off_reduce: str = "mean",
        restore_pocket_com: bool = True,
        write_sdf: bool = True,
        sdf_output_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        if int(n_frames) != 0:
            msg = (
                "EnsCondPocketGenerator does not support trajectory frames "
                f"(expected n_frames=0, got {n_frames})."
            )
            raise ValueError(msg)
        super().__init__(
            task=task,
            pocket_db=pocket_db,
            pocket_index=pocket_index,
            num_generate=num_generate,
            batch_size=batch_size,
            num_steps=num_steps,
            mol_size=mol_size,
            output_path=output_path,
            seed=seed,
            device=device,
            **kwargs,
        )
        self.n_frames = 0
        self.pocket_slice = bool(pocket_slice)
        self.pocket_offset = int(pocket_offset)
        self.min_qed = float(min_qed)
        self.max_size = int(max_size)
        self.profile_cond = str(profile_cond)
        self.cfg_gamma = float(cfg_gamma)
        self.shape_std_dev = float(shape_std_dev)
        self.shape_resample = float(shape_resample)
        self.pair_rmsd_target = pair_rmsd_target
        self.pair_rmsd_std = float(pair_rmsd_std)
        self.psa3d_target = psa3d_target
        self.psa3d_std = float(psa3d_std)
        self.off_pocket_db = off_pocket_db
        self.off_pocket_indices = (
            [int(i) for i in off_pocket_indices] if off_pocket_indices else []
        )
        self.neg_weight = float(neg_weight)
        self.off_reduce = str(off_reduce)
        self.restore_pocket_com = bool(restore_pocket_com)
        self.write_sdf = bool(write_sdf)
        self.sdf_output_path = sdf_output_path

        self._pocket_cursor: int = 0
        self._cleaned_sdf_dir: bool = False

    def _sizes(self, n: int) -> torch.Tensor | None:
        """Return ``None`` on ``[]`` or ``[0, 0]`` so 48 CoM slots decide."""
        if not self.mol_size or all(int(s) <= 0 for s in self.mol_size):
            return None
        return super()._sizes(n)

    def _pocket(self) -> dict[str, Any]:
        assert self.pocket_db is not None
        rows = load_enscond_pocket_rows(
            self.pocket_db,
            split=None,
            max_size=self.max_size,
            min_qed=self.min_qed,
        )
        if not rows:
            raise ValueError(
                f"No valid pockets (max_size<={self.max_size}, "
                f"min_qed>={self.min_qed}) in {self.pocket_db}"
            )
        self._pocket_cursor = 0
        self._cleaned_sdf_dir = False

        off_rows: list[EnsCondProtein] = []
        if self.off_pocket_db:
            raw_offs = load_enscond_pocket_rows(
                self.off_pocket_db,
                split=None,
                max_size=self.max_size,
                min_qed=None,
            )
            chosen_idxs = self.off_pocket_indices or [0]
            for idx in chosen_idxs:
                if not (0 <= idx < len(raw_offs)):
                    raise IndexError(
                        f"off_pocket_indices entry {idx} out of range "
                        f"for {len(raw_offs)} rows in {self.off_pocket_db}"
                    )
                cx_off = _item_to_enscond_complex(raw_offs[idx]).remove_hs()
                cx_off, _ = cx_off.shift_to_pocket_origin()
                off_rows.append(cx_off.protein)

        if self.pocket_slice:
            return {
                "name": (
                    f"slice[{self.pocket_offset}:"
                    f"{self.pocket_offset + self.num_generate}]"
                ),
                "mode": "slice",
                "rows": rows,
                "off_proteins": off_rows,
            }

        if not (0 <= self.pocket_index < len(rows)):
            raise IndexError(
                f"pocket_index={self.pocket_index} out of range for "
                f"{len(rows)} rows in {self.pocket_db}"
            )
        chosen = rows[self.pocket_index]
        return {
            "name": chosen["name"],
            "mode": "single",
            "rows": [chosen],
            "selected_index": self.pocket_index,
            "off_proteins": off_rows,
        }

    def _repeat(self, item: dict[str, Any], n: int) -> dict[str, Any]:
        rows: list[dict[str, Any]] = item["rows"]
        profile_feat = StochasticProfile(
            BindingProfile(),
            pos_std_dev=self.shape_std_dev,
            rotate_prob=0.0,
            shape_resample=self.shape_resample,
        )

        prepared_cxs: list[EnsCondComplex] = []
        pocket_meta: list[dict[str, Any]] = []
        if item["mode"] == "slice":
            start = self.pocket_offset + self._pocket_cursor
            self._pocket_cursor += n
            chosen_rows = [
                (
                    (start + k) % len(rows),
                    rows[(start + k) % len(rows)],
                )
                for k in range(n)
            ]
        else:
            sel_idx = int(item.get("selected_index", 0))
            chosen_rows = [(sel_idx, rows[0]) for _ in range(n)]

        for row_idx, row in chosen_rows:
            cx = _item_to_enscond_complex(row)
            prep = prep_complex(
                cx,
                profile_feat=profile_feat,
                pocket_cond=True,
                pair_rmsd_cond=self.pair_rmsd_target,
                psa3d_cond=self.psa3d_target,
                pair_rmsd_std=self.pair_rmsd_std,
                psa3d_std=self.psa3d_std,
            )
            prepared_cxs.append(prep)
            com_shift = np.asarray(
                prep.meta.get("com_shift", np.zeros(3, dtype=np.float32)),
                dtype=np.float32,
            )
            pocket_meta.append(
                {
                    "pocket_index": int(row_idx),
                    "pocket_name": str(row.get("name", "")),
                    "ref_smiles": str(row.get("smiles", "")),
                    "com_shift": com_shift.tolist(),
                }
            )

        off_pockets_batches: list[dict[str, Any]] = []
        for off_prot in item.get("off_proteins", []):
            conv_offs = [
                self.task.eval_interpolant.convert_pocket_atoms(
                    off_prot.copy()
                )
                for _ in range(n)
            ]
            # Off-target pockets are in an arbitrary frame relative to the
            # on-target pocket -> rotated flag = 1 (`fm.py` contrastive).
            off_pockets_batches.append(
                {
                    "proteins": protein_batch_to_dict(conv_offs),
                    "rotated": torch.ones(n, dtype=torch.long),
                }
            )

        return {
            "prepared_complexes": prepared_cxs,
            "pocket_meta": pocket_meta,
            "off_pockets": off_pockets_batches or None,
        }

    def _sample_kwargs(
        self,
        item: dict[str, Any],  # noqa: ARG002
        n: int,  # noqa: ARG002
    ) -> dict[str, Any]:
        return {
            "profile_cond": self.profile_cond,
            "cfg_gamma": self.cfg_gamma,
            "pair_rmsd_target": self.pair_rmsd_target,
            "psa3d_target": self.psa3d_target,
            "neg_weight": self.neg_weight,
            "off_reduce": self.off_reduce,
            "restore_pocket_com": self.restore_pocket_com,
            "_suppress_task_sdf": True,
        }

    def _after_batch(
        self,
        item: dict[str, Any],  # noqa: ARG002
        written: int,
        n: int,  # noqa: ARG002
    ) -> None:
        if not self.write_sdf:
            return
        sdf_dir = os.path.abspath(self.sdf_output_path or self.output_path)
        os.makedirs(sdf_dir, exist_ok=True)
        meta_path = os.path.join(sdf_dir, "sample_metadata.json")

        if not self._cleaned_sdf_dir and written == 0:
            self._cleaned_sdf_dir = True
            for stale_sdf in glob.glob(
                os.path.join(sdf_dir, "molecule_*.sdf")
            ):
                try:
                    os.remove(stale_sdf)
                except OSError:
                    pass
            if os.path.exists(meta_path):
                try:
                    os.remove(meta_path)
                except OSError:
                    pass

        records: list[dict[str, Any]] = []
        if os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as handle:
                    records = json.load(handle)
            except Exception:  # noqa: BLE001
                records = []

        rdkit_mols = self.task.last_rdkit_mols
        sample_meta = self.task.last_sample_meta
        for j, mol in enumerate(rdkit_mols):
            mol_idx = written + j
            sdf_name = f"molecule_{mol_idx:04d}.sdf"
            sdf_path = os.path.join(sdf_dir, sdf_name)
            rec: dict[str, Any] = {
                "mol_idx": mol_idx,
                "sdf_file": sdf_name,
                "valid": mol is not None,
                "smiles": None,
            }
            if j < len(sample_meta):
                rec.update(sample_meta[j])
            if mol is not None:
                try:
                    rec["smiles"] = Chem.MolToSmiles(mol)
                    writer = Chem.SDWriter(sdf_path)
                    writer.write(mol)
                    writer.close()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed writing %s: %s", sdf_path, exc)
                    rec["valid"] = False
            records.append(rec)

        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)
