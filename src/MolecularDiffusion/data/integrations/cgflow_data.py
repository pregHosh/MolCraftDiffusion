"""S14 DataModule and ASE-db dataset for CGFlow protein-ligand complexes.

Reads paired protein-pocket + explicit-bond ligand complexes written by
``docs/model_integrations/cgflow/scripts/convert_dataset.py`` (upper-triangular
canonical ``graph3d`` bonds ``1..4``, raw signed formal charges ``-3..+3``),
densifies adjacency matrices on load, applies CGFlow's ``ComplexTransform``
(3D rotation, ligand CoM centering, Gaussian center noise) and
``ARGeometricInterpolant``, and collates into :class:`PocketBatch` /
:class:`LigandBatch` tensor dictionaries.
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from MolecularDiffusion.modules.models.cgflow.interpolant import (
    ARGeometricInterpolant,
)
from MolecularDiffusion.modules.models.cgflow.semla import (
    adj_from_edges,
    pad_tensors,
)
from MolecularDiffusion.modules.models.cgflow.vocab import (
    ATOMS,
    LigandBatch,
    LigandTensor,
    PocketBatch,
    PocketTensor,
    encode_charges,
)

logger = logging.getLogger(__name__)


def _row_to_complex(row: Any) -> dict[str, Any]:
    """Convert one ASE db row to raw CGFlow ligand + pocket tensors."""
    d = row.data
    lig_coords = torch.tensor(np.array(d["lig_coords"], copy=True), dtype=torch.float32)
    n_lig = int(lig_coords.shape[0])
    lig_atoms = torch.tensor(np.array(d["lig_atom_idx"], copy=True), dtype=torch.int64)
    lig_charges = encode_charges(
        np.asarray(d["lig_fc"], dtype=np.int64).tolist(), dtype=torch.int64
    )
    lbi = torch.tensor(np.array(d["lig_bond_index"], copy=True), dtype=torch.int64).T  # [E, 2]
    lbt = torch.tensor(np.array(d["lig_bond_type"], copy=True), dtype=torch.int64)
    lig_adj = adj_from_edges(lbi, lbt, n_lig, symmetric=True)
    ligand = LigandTensor(
        atoms=lig_atoms,
        charges=lig_charges,
        attachments=torch.zeros(n_lig, dtype=torch.bool),
        adjacency=lig_adj,
        coords=lig_coords,
    )

    pk_coords = torch.tensor(np.array(d["pk_coords"], copy=True), dtype=torch.float32)
    n_pk = int(pk_coords.shape[0])
    pk_atoms = torch.tensor(np.array(d["pk_atom_idx"], copy=True), dtype=torch.int64)
    pk_charges = encode_charges(
        np.asarray(d["pk_fc"], dtype=np.int64).tolist(), dtype=torch.int64
    )
    pk_res = torch.tensor(np.array(d["pk_res_idx"], copy=True), dtype=torch.int64)
    pk_res_id = torch.tensor(np.array(d["pk_res_id"], copy=True), dtype=torch.int64)
    pbi = torch.tensor(np.array(d["pk_bond_index"], copy=True), dtype=torch.int64).T
    pbt = torch.tensor(np.array(d["pk_bond_type"], copy=True), dtype=torch.int64)
    pk_adj = adj_from_edges(pbi, pbt, n_pk, symmetric=True)
    pocket = PocketTensor(
        atoms=pk_atoms,
        charges=pk_charges,
        residues=pk_res,
        residue_ids=pk_res_id,
        adjacency=pk_adj,
        coords=pk_coords,
    )

    center = torch.tensor(
        np.array(d.get("pocket_center", lig_coords.mean(dim=0).numpy()), copy=True),
        dtype=torch.float32,
    )
    return {
        "name": str(getattr(row, "name", f"row_{row.id}")),
        "smiles": str(getattr(row, "smiles", "")),
        "ligand": ligand,
        "pocket": pocket,
        "pocket_center": center,
    }


def _apply_complex_transform(
    ligand: LigandTensor,
    pocket: PocketTensor,
    *,
    training: bool,
    rotate: bool = True,
    zero_com: str | None = "ligand",
    center_noise: float = 2.0,
) -> tuple[LigandTensor, PocketTensor, torch.Tensor]:
    """Apply CGFlow's ComplexTransform (rotate, center, noise shift)."""
    lig_c = ligand.coords.clone()
    pk_c = pocket.coords.clone()

    if rotate and training:
        rot = Rotation.from_euler("xyz", np.random.rand(3) * 2.0 * np.pi)
        rmat = torch.as_tensor(rot.as_matrix(), dtype=torch.float32)
        lig_c = lig_c @ rmat.T
        pk_c = pk_c @ rmat.T

    if zero_com == "ligand":
        origin = lig_c.mean(dim=0, keepdim=True)
    elif zero_com == "pocket":
        origin = pk_c.mean(dim=0, keepdim=True)
    else:
        origin = torch.zeros((1, 3), dtype=torch.float32)

    lig_c = lig_c - origin
    pk_c = pk_c - origin

    if center_noise > 0.0 and training:
        shift = torch.randn((1, 3), dtype=torch.float32) * float(center_noise)
        lig_c = lig_c + shift
        pk_c = pk_c + shift

    lig_out: LigandTensor = ligand.copy_with(coords=lig_c)  # type: ignore[assignment]
    pk_out: PocketTensor = pocket.copy_with(coords=pk_c)  # type: ignore[assignment]
    return lig_out, pk_out, origin.squeeze(0)


class CGFlowDataset(Dataset):
    """ASE-db backed dataset yielding interpolated CGFlow complexes."""

    def __init__(  # noqa: PLR0913
        self,
        db_path: str,
        limit: int | None = None,
        stage: str = "train",
        rotate: bool = True,
        zero_com: str | None = "ligand",
        center_noise: float = 2.0,
        prior_std: float = 3.0,
        noise_std: float = 0.2,
        time_alpha: float = 1.0,
        time_beta: float = 1.0,
        decomposition_strategy: str = "reaction",
        ordering_strategy: str = "connected",
        max_num_cuts: int = 2,
        min_group_size: int = 5,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
    ) -> None:
        from ase.db import connect  # noqa: PLC0415

        if not os.path.exists(db_path):
            raise FileNotFoundError(f"CGFlow db not found: {db_path}")
        self.db_path = db_path
        self.stage = stage
        self.training = stage == "train"
        self.rotate = rotate
        self.zero_com = zero_com
        self.center_noise = center_noise
        self.interpolant = ARGeometricInterpolant(
            prior_std=prior_std,
            noise_std=noise_std,
            time_alpha=time_alpha,
            time_beta=time_beta,
            decomposition_strategy=decomposition_strategy,
            ordering_strategy=ordering_strategy,
            max_num_cuts=max_num_cuts,
            min_group_size=min_group_size,
            t_per_ar_action=t_per_ar_action,
            max_interp_time=max_interp_time,
        )
        self.entries: list[dict[str, Any]] = []
        with connect(db_path) as db:
            for row in db.select():
                self.entries.append(_row_to_complex(row))
                if limit is not None and len(self.entries) >= limit:
                    break
        if not self.entries:
            raise ValueError(f"No complexes found in {db_path}")

    def __len__(self) -> int:
        return len(self.entries)

    def raw_item(self, idx: int) -> dict[str, Any]:
        """Return a private deep copy of raw complex ``idx``."""
        return deepcopy(self.entries[idx])

    @property
    def size_histogram(self) -> torch.Tensor:
        """Joint ``(n_lig, n_pocket)`` histogram for size-prior compatibility."""
        n_lig = max(e["ligand"].length for e in self.entries)
        n_pk = max(e["pocket"].length for e in self.entries)
        hist = torch.zeros((n_lig + 1, n_pk + 1), dtype=torch.float32)
        for e in self.entries:
            hist[e["ligand"].length, e["pocket"].length] += 1.0
        return hist

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.raw_item(idx)
        lig, pk, origin = _apply_complex_transform(
            item["ligand"],
            item["pocket"],
            training=self.training,
            rotate=self.rotate,
            zero_com=self.zero_com,
            center_noise=self.center_noise,
        )
        # Eval uses fixed t=0.99 so all fragments are active (upstream fm.py:515).
        fixed_t = None if self.training else 0.99
        interp = self.interpolant.interpolate(lig, time=fixed_t)
        return {
            "name": item["name"],
            "pocket_mol": pk,
            "ligand_mol": interp.ligand,
            "masked_ligand_mol": interp.masked_ligand,
            "x0": interp.x0,
            "xt": interp.xt,
            "time": interp.time,
            "gen_times": interp.gen_times,
            "rel_times": interp.rel_times,
            "pocket_center": origin,
        }


def cgflow_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate CGFlow dataset items into batched tensor dicts."""
    pocket_batch = PocketBatch.from_tensors([b["pocket_mol"] for b in batch])
    ligand_batch = LigandBatch.from_tensors([b["ligand_mol"] for b in batch])
    masked_batch = LigandBatch.from_tensors(
        [b["masked_ligand_mol"] for b in batch]
    )
    return {
        "name": [b["name"] for b in batch],
        "pocket_mol": pocket_batch.to_dict(),
        "ligand_mol": ligand_batch.to_dict(),
        "masked_ligand_mol": masked_batch.to_dict(),
        "x0": pad_tensors([b["x0"] for b in batch]),
        "xt": pad_tensors([b["xt"] for b in batch]),
        "time": torch.tensor([b["time"] for b in batch], dtype=torch.float32),
        "gen_times": pad_tensors([b["gen_times"] for b in batch]),
        "rel_times": pad_tensors([b["rel_times"] for b in batch]),
        "pocket_center": torch.stack([b["pocket_center"] for b in batch]),
    }


class CGFlowDataModule:
    """S14 DataModule: ``load()`` + ``train_set``/``valid_set``/``test_set``."""

    def __init__(  # noqa: PLR0913
        self,
        root: str,
        train_file: str = "cgflow_smoke.db",
        val_file: str | None = None,
        test_file: str | None = None,
        batch_size: int = 4,
        num_workers: int = 0,
        limit: int | None = None,
        rotate: bool = True,
        zero_com: str | None = "ligand",
        center_noise: float = 2.0,
        prior_std: float = 3.0,
        noise_std: float = 0.2,
        time_alpha: float = 1.0,
        time_beta: float = 1.0,
        decomposition_strategy: str = "reaction",
        ordering_strategy: str = "connected",
        max_num_cuts: int = 2,
        min_group_size: int = 5,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
        atom_vocab: list[str] | None = None,
        task_type: str = "diffusion_cgflow",
        **kwargs: Any,
    ) -> None:
        self.root = root
        self.train_file = train_file
        self.val_file = val_file or train_file
        self.test_file = test_file or self.val_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.limit = limit
        self.ds_kwargs: dict[str, Any] = {
            "rotate": rotate,
            "zero_com": zero_com,
            "center_noise": center_noise,
            "prior_std": prior_std,
            "noise_std": noise_std,
            "time_alpha": time_alpha,
            "time_beta": time_beta,
            "decomposition_strategy": decomposition_strategy,
            "ordering_strategy": ordering_strategy,
            "max_num_cuts": max_num_cuts,
            "min_group_size": min_group_size,
            "t_per_ar_action": t_per_ar_action,
            "max_interp_time": max_interp_time,
        }
        self.atom_vocab = list(atom_vocab) if atom_vocab else list(ATOMS)
        self.task_type = task_type
        self.kwargs = kwargs
        self.train_set: CGFlowDataset | None = None
        self.valid_set: CGFlowDataset | None = None
        self.test_set: CGFlowDataset | None = None
        self.collate_fn = cgflow_collate

    def load(self) -> None:
        cache: dict[tuple[str, str], CGFlowDataset] = {}

        def _split(filename: str, stage: str) -> CGFlowDataset:
            path = os.path.join(self.root, filename)
            if (path, stage) not in cache:
                if not os.path.exists(path):
                    raise FileNotFoundError(
                        f"CGFlow db not found: {path}. Build it with "
                        "docs/model_integrations/cgflow/scripts/convert_dataset.py"
                    )
                cache[(path, stage)] = CGFlowDataset(
                    path, limit=self.limit, stage=stage, **self.ds_kwargs
                )
            return cache[(path, stage)]

        self.train_set = _split(self.train_file, "train")
        self.valid_set = _split(self.val_file, "val")
        self.test_set = _split(self.test_file, "test")
        logger.info(
            "CGFlow splits: train=%d valid=%d test=%d (root=%s)",
            len(self.train_set),
            len(self.valid_set),
            len(self.test_set),
            self.root,
        )


__all__ = [
    "CGFlowDataModule",
    "CGFlowDataset",
    "cgflow_collate",
]
