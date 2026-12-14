"""Dataset / collate / DataModule for LDDM protein-ligand complexes.

LDDM carries two node sets per complex -- a ligand with explicit bonds and a
``CA+`` protein pocket -- batched with ``torch_scatter``-style indices
(``ligand['mask']``, ``ligand['bond_mask']``, ``pocket['mask']``). That is
not the platform's padded point-cloud batch, so this module brings its own
Dataset and ``collate_fn`` and is selected via ``_target_`` from
``configs/data/lddm_dataset.yaml`` (seam S14, same pattern as
``diffsbdd_data.py``).

Storage is the ASE db written by
``docs/model_integrations/lddm/scripts/convert_dataset.py`` (one row per
complex; raw integers only, never one-hots, so a vocabulary change never means
reconverting):

    Atoms            -> ligand heavy atoms (positions)
    key_value_pairs  -> name, smiles, n_lig, n_pocket, n_bonds
    data             -> lig_x, lig_atom_idx (14-class), lig_fragments (BRICS),
                        lig_bond_index (i<j, real bonds only), lig_bond_type
                        (1..4), pk_x, pk_aa_idx, pk_v, pk_atom_mask,
                        pk_bond_index

Following the graph3d storage rule only real bonds are stored; the all-pairs
upper-triangular bond list with ``NOBOND`` class 0 that LDDM's loss runs on is
materialised here, in the item, never on disk.

Training items go through LDDM's stochastic transforms (fragment masking,
centring on the pocket, optional random rotation, virtual ``NOATOM`` nodes);
evaluation items only get the (design-only) mask, so validation never reveals
the ligand.
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch.utils.data import Dataset

from MolecularDiffusion.data.integrations.lddm_constants import (
    ATOM_DECODER,
    BOND_DECODER,
    INT_TYPE,
    RESIDUE_BOND_DECODER,
    XYZ_VOCAB,
)
from MolecularDiffusion.data.integrations.lddm_data_utils import (
    AppendVirtualNodesInCoM,
    Mask,
    center_item,
    collate_entity,
)
from MolecularDiffusion.optional import require_modules

logger = logging.getLogger(__name__)

#: Fragment-regime shares of both released checkpoints (``train_params.masking``).
TRAIN_MASKING = {"design": 1, "docking": 1, "context": 1}
#: ``eval_params.masking``: validation reveals nothing about the ligand.
EVAL_MASKING = {"design": 1, "docking": 0, "context": 0}


def _arr(a: Any, dtype: Any) -> torch.Tensor:
    # np.array copies: ASE hands back read-only views
    return torch.from_numpy(np.array(a, dtype=dtype))


def row_to_item(row: Any) -> dict[str, dict[str, Any]]:
    """One ASE row -> ``{'ligand': ..., 'pocket': ...}`` (no transforms)."""
    d = row.data
    x = _arr(d["lig_x"], np.float32).reshape(-1, 3)
    idx = _arr(d["lig_atom_idx"], np.int64)
    n = len(idx)
    bonds = torch.triu_indices(n, n, offset=1)
    types = torch.zeros(n, n, dtype=INT_TYPE)
    bi = _arr(d["lig_bond_index"], np.int64).reshape(2, -1)
    types[bi[0], bi[1]] = _arr(d["lig_bond_type"], np.int64)
    types = types[bonds[0], bonds[1]]
    n_e = bonds.size(1)
    ligand = {
        "x": x,
        "one_hot": F.one_hot(idx, len(ATOM_DECODER)).float(),
        "mask": torch.zeros(n, dtype=INT_TYPE),
        "bonds": bonds,
        "bond_one_hot": F.one_hot(types, len(BOND_DECODER)).float(),
        "bond_mask": torch.zeros(n_e, dtype=INT_TYPE),
        "size": n,
        "n_bonds": n_e,
        "fragments": _arr(d["lig_fragments"], np.int64),
        "known_x": torch.zeros(n, dtype=torch.bool),
        "known_h": torch.zeros(n, dtype=torch.bool),
        "known_e": torch.zeros(n_e, dtype=torch.bool),
        "name": row.get("name", str(row.id)),
        "smiles": row.get("smiles", ""),
    }
    pk_x = _arr(d["pk_x"], np.float32).reshape(-1, 3)
    n_p = len(pk_x)
    pk_bonds = _arr(d["pk_bond_index"], np.int64).reshape(2, -1)
    n_pe = pk_bonds.size(1)
    pocket = {
        "x": pk_x,
        "one_hot": F.one_hot(_arr(d["pk_aa_idx"], np.int64), 20).float(),
        "mask": torch.zeros(n_p, dtype=INT_TYPE),
        "bonds": pk_bonds,
        # every stored pocket bond is a CA-CA contact (class 0)
        "bond_one_hot": F.one_hot(
            torch.zeros(n_pe, dtype=INT_TYPE), len(RESIDUE_BOND_DECODER)
        ).float(),
        "bond_mask": torch.zeros(n_pe, dtype=INT_TYPE),
        "size": n_p,
        "n_bonds": n_pe,
        "v": _arr(d["pk_v"], np.float32).reshape(n_p, -1, 3),
        "atom_mask": _arr(d["pk_atom_mask"], bool).reshape(n_p, -1),
        "name": row.get("name", str(row.id)),
    }
    return {"ligand": ligand, "pocket": pocket}


class LDDMDataset(Dataset):
    """One converted ASE db -> one complex per index.

    ``stage="train"`` applies LDDM's training transforms on every access (so
    each epoch sees fresh fragment masks and virtual nodes); any other stage
    applies only the design-only mask. ``raw_item`` skips transforms.

    # ponytail: rows are read eagerly into RAM. The PoseBusters eval db is
    # 308 complexes; stream by row id in __getitem__ if a full CrossDocked
    # split ever needs it.
    """

    def __init__(
        self,
        db_path: str,
        limit: int | None = None,
        stage: str = "train",
        masking: dict[str, float] | None = None,
        virtual_nodes: tuple[int, int] | None = (0, 10),
        center: bool = True,
        apply_random_rotations: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        require_modules("data", ["ase"])
        from ase.db import connect  # noqa: PLC0415

        if not os.path.exists(db_path):
            raise FileNotFoundError(f"LDDM db not found: {db_path}")
        self.db_path = db_path
        self.stage = stage
        self.training = stage == "train"
        self.mask = Mask(
            masking or (TRAIN_MASKING if self.training else EVAL_MASKING)
        )
        self.virtual = (
            AppendVirtualNodesInCoM(*virtual_nodes) if virtual_nodes else None
        )
        self.center = center
        self.rotate = apply_random_rotations
        self.entries: list[dict] = []
        with connect(db_path) as db:
            for row in db.select():
                self.entries.append(row_to_item(row))
                if limit is not None and len(self.entries) >= limit:
                    break
        if not self.entries:
            raise ValueError(f"No complexes found in {db_path}")
        self._stats: dict[str, torch.Tensor] | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def raw_item(self, idx: int) -> dict[str, dict[str, Any]]:
        """A private copy of item ``idx``: no mask, no virtual nodes."""
        return deepcopy(self.entries[idx])

    def raw_pocket(self, idx: int) -> dict[str, Any]:
        return deepcopy(self.entries[idx]["pocket"])

    def __getitem__(self, idx: int) -> dict[str, dict[str, Any]]:
        item = self.raw_item(idx)
        ligand, pocket = item["ligand"], item["pocket"]
        ligand = self.mask(ligand)
        if self.training:
            if self.center:
                center_item(ligand, pocket)
            if self.rotate:
                self._rotate(ligand, pocket)
            if self.virtual is not None:
                ligand = self.virtual(ligand)
        return {"ligand": ligand, "pocket": pocket}

    @staticmethod
    def _rotate(ligand: dict, pocket: dict) -> None:
        """Apply one random rotation to both node sets, in place."""
        q = torch.randn(4)
        q = q / q.norm()
        w, x, y, z = q.tolist()
        rot = torch.tensor(
            [
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - z * w),
                    2 * (x * z + y * w),
                ],
                [
                    2 * (x * y + z * w),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - x * w),
                ],
                [
                    2 * (x * z - y * w),
                    2 * (y * z + x * w),
                    1 - 2 * (x * x + y * y),
                ],
            ]
        )
        ligand["x"] = ligand["x"] @ rot.T
        pocket["x"] = pocket["x"] @ rot.T
        pocket["v"] = pocket["v"] @ rot.T

    @property
    def lddm_stats(self) -> dict[str, torch.Tensor]:
        """Dataset statistics the model needs at construction (seam S2).

        ``size_histogram``: counts over ``(n_ligand, n_pocket)``;
        ``atom_type_histogram`` / ``bond_type_histogram``: class marginals
        (bonds count every upper-triangular pair, ``NOBOND`` included).
        """
        if self._stats is None:
            n_lig = max(len(e["ligand"]["x"]) for e in self.entries)
            n_pk = max(len(e["pocket"]["x"]) for e in self.entries)
            size = torch.zeros(n_lig + 1, n_pk + 1)
            atoms = torch.zeros(len(ATOM_DECODER))
            bonds = torch.zeros(len(BOND_DECODER))
            for e in self.entries:
                size[len(e["ligand"]["x"]), len(e["pocket"]["x"])] += 1
                atoms += e["ligand"]["one_hot"].sum(0)
                bonds += e["ligand"]["bond_one_hot"].sum(0)
            if self.virtual is not None:
                # expected NOATOM share the virtual nodes add per molecule
                mean_virtual = (
                    self.virtual.add_min + self.virtual.add_max
                ) / 2
                atoms[len(ATOM_DECODER) - 1] += mean_virtual * len(
                    self.entries
                )
            self._stats = {
                "size_histogram": size,
                "atom_type_histogram": atoms / atoms.sum(),
                "bond_type_histogram": bonds / bonds.sum(),
            }
        return self._stats


def lddm_collate(batch: list[dict]) -> dict[str, dict[str, Any]]:
    """Concatenate complexes; emit LDDM's own (ligand, pocket) dict pair."""
    return {
        "ligand": collate_entity([b["ligand"] for b in batch]),
        "pocket": collate_entity([b["pocket"] for b in batch]),
    }


class LDDMDataModule:
    """DataModule contract: ``load()`` + ``train_set``/``valid_set``/``test_set``.

    # ponytail: one db, no split -- ``val_file``/``test_file`` default to the
    # training db, as ``DiffSBDDDataModule``. Give each split its own db for a
    # held-out validation loss.
    """

    def __init__(  # noqa: PLR0913
        self,
        root: str,
        train_file: str = "lddm_smoke.db",
        val_file: str | None = None,
        test_file: str | None = None,
        batch_size: int = 4,
        num_workers: int = 0,
        limit: int | None = None,
        center: bool = True,
        masking: dict[str, float] | None = None,
        eval_masking: dict[str, float] | None = None,
        virtual_nodes: list[int] | None = (0, 10),
        apply_random_rotations: bool = False,  # noqa: FBT001, FBT002
        atom_vocab: list[str] | None = None,
        task_type: str = "diffusion_lddm",
        **kwargs: Any,
    ) -> None:
        self.root = root
        self.train_file = train_file
        self.val_file = val_file or train_file
        self.test_file = test_file or self.val_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.limit = limit
        self.center = center
        self.masking = masking
        self.eval_masking = eval_masking
        self.virtual_nodes = tuple(virtual_nodes) if virtual_nodes else None
        self.apply_random_rotations = apply_random_rotations
        self.atom_vocab = list(atom_vocab) if atom_vocab else list(XYZ_VOCAB)
        self.task_type = task_type
        self.kwargs = kwargs
        self.train_set: LDDMDataset | None = None
        self.valid_set: LDDMDataset | None = None
        self.test_set: LDDMDataset | None = None
        self.collate_fn = lddm_collate
        # the loader must not shuffle ligand/pocket pairs apart; collate is
        # per item so default shuffling is fine.

    def load(self) -> None:
        cache: dict[tuple[str, str], LDDMDataset] = {}

        def split(filename: str, stage: str) -> LDDMDataset:
            path = os.path.join(self.root, filename)
            if (path, stage) not in cache:
                if not os.path.exists(path):
                    raise FileNotFoundError(
                        f"LDDM db not found: {path}. Build it with "
                        "docs/model_integrations/lddm/scripts/convert_dataset.py"
                    )
                cache[(path, stage)] = LDDMDataset(
                    path,
                    limit=self.limit,
                    stage=stage,
                    masking=self.masking
                    if stage == "train"
                    else self.eval_masking,
                    virtual_nodes=self.virtual_nodes,
                    center=self.center,
                    apply_random_rotations=self.apply_random_rotations,
                )
            return cache[(path, stage)]

        self.train_set = split(self.train_file, "train")
        self.valid_set = split(self.val_file, "val")
        self.test_set = split(self.test_file, "test")
        logger.info(
            "LDDM splits: train=%d valid=%d test=%d (root=%s)",
            len(self.train_set), len(self.valid_set), len(self.test_set), self.root,
        )  # fmt: skip


__all__ = [
    "EVAL_MASKING",
    "TRAIN_MASKING",
    "LDDMDataModule",
    "LDDMDataset",
    "lddm_collate",
    "row_to_item",
]
