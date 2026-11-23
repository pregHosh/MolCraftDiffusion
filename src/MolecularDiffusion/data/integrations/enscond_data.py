"""Dataset, collate function, and DataModule for EnsCond training and eval.

Reads canonical ``graph3d`` ASE ``.db`` files produced either by
``MolCraftDiff data import-graph3d`` (single-conformer molecules) or by
``docs/model_integrations/enscond/scripts/convert_dataset.py`` (multi-conformer
GEOM-Drugs ensembles, SPINDR protein-ligand complexes with crystal binding
pharmacophores, and paired shape-conditioning benchmarks).

Layering invariant (`tests/test_layering.py`): this module lives in ``data/``
(layer rank 1) and must never import from ``core``, ``modules``, ``runmodes``,
``cli``, or optional upstream preprocessing packages (``h5py``, ``prolif``,
``MDAnalysis``).
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from MolecularDiffusion.optional import require_modules

logger = logging.getLogger(__name__)

DEFAULT_ATOM_VOCAB: tuple[str, ...] = (
    "H",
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


class EnsCondBatch(dict):  # type: ignore[type-arg]
    """Dictionary batch container exposing ``num_graphs`` for Lightning."""

    @property
    def num_graphs(self) -> int:
        """Number of items in the collated EnsCond batch."""
        items = self.get("enscond_items")
        return len(items) if items is not None else 0


def _split_aliases(split: str) -> set[str]:
    norm = split.strip().lower()
    if norm in ("val", "valid", "validation"):
        return {"val", "valid", "validation"}
    return {norm}


def _row_to_mol_item(row: Any) -> dict[str, Any]:
    """Convert an ASE ``.db`` molecule row into an EnsCond item dict."""
    data = row.data
    numbers = np.array(row.numbers, dtype=np.int64, copy=True)
    pos0 = np.array(row.positions, dtype=np.float32, copy=True)

    if "conformer_coords" in data:
        conf_coords = np.array(
            data["conformer_coords"], dtype=np.float32, copy=True
        )
        if conf_coords.ndim == 2:
            conf_coords = conf_coords[None, :, :]
    else:
        conf_coords = pos0[None, :, :]

    if "conformer_weights" in data and data["conformer_weights"] is not None:
        conf_weights: np.ndarray | None = np.array(
            data["conformer_weights"], dtype=np.float32, copy=True
        )
    else:
        conf_weights = None

    if "formal_charge" in data:
        formal_charge = np.array(
            data["formal_charge"], dtype=np.int8, copy=True
        )
    else:
        formal_charge = np.zeros(len(numbers), dtype=np.int8)

    bond_index = np.array(
        data.get("bond_index", np.zeros((2, 0), dtype=np.int64)),
        dtype=np.int64,
        copy=True,
    )
    if bond_index.size == 0:
        bond_index = np.zeros((2, 0), dtype=np.int64)
    elif bond_index.shape[0] != 2 and bond_index.shape[-1] == 2:
        bond_index = bond_index.T.copy()

    bond_type = np.array(
        data.get("bond_type", np.zeros((0,), dtype=np.int8)),
        dtype=np.int8,
        copy=True,
    )
    enscond_bond_type = (
        np.array(data["enscond_bond_type"], dtype=np.int8, copy=True)
        if "enscond_bond_type" in data
        else None
    )

    n_heavy = int(row.get("n_heavy_atoms", int((numbers != 1).sum())))
    raw_rmsd = row.get("mean_pairwise_rmsd", None)
    raw_psa = row.get("psa3d", None)
    std_rmsd = row.get("std_mean_pairwise_rmsd", None)
    std_psa = row.get("std_psa3d", None)

    return {
        "kind": "mol",
        "name": str(row.get("name", f"mol_{row.id}")),
        "smiles": str(data.get("smiles", row.get("smiles", ""))),
        "numbers": numbers,
        "formal_charge": formal_charge,
        "bond_index": bond_index,
        "bond_type": bond_type,
        "enscond_bond_type": enscond_bond_type,
        "conformer_coords": conf_coords,
        "conformer_weights": conf_weights,
        "n_heavy_atoms": n_heavy,
        "mean_pairwise_rmsd": (
            float(raw_rmsd) if raw_rmsd is not None else None
        ),
        "psa3d": float(raw_psa) if raw_psa is not None else None,
        "std_mean_pairwise_rmsd": (
            float(std_rmsd) if std_rmsd is not None else None
        ),
        "std_psa3d": float(std_psa) if std_psa is not None else None,
    }


def _row_to_pocket_item(row: Any) -> dict[str, Any]:
    """Convert an ASE ``.db`` SPINDR complex row into an EnsCond item dict."""
    data = row.data
    lig_numbers = np.array(row.numbers, dtype=np.int64, copy=True)
    lig_pos = np.array(row.positions, dtype=np.float32, copy=True)
    lig_fc = np.array(
        data.get("formal_charge", np.zeros(len(lig_numbers), dtype=np.int8)),
        dtype=np.int8,
        copy=True,
    )

    bond_index = np.array(
        data.get("bond_index", np.zeros((2, 0), dtype=np.int64)),
        dtype=np.int64,
        copy=True,
    )
    if bond_index.size == 0:
        bond_index = np.zeros((2, 0), dtype=np.int64)
    elif bond_index.shape[0] != 2 and bond_index.shape[-1] == 2:
        bond_index = bond_index.T.copy()

    bond_type = np.array(
        data.get("bond_type", np.zeros((0,), dtype=np.int8)),
        dtype=np.int8,
        copy=True,
    )
    enscond_bond_type = (
        np.array(data["enscond_bond_type"], dtype=np.int8, copy=True)
        if "enscond_bond_type" in data
        else None
    )

    pocket_coords = np.array(
        data["pocket_coords"], dtype=np.float32, copy=True
    ).reshape(-1, 3)
    pocket_z = np.array(data["pocket_z"], dtype=np.int64, copy=True)
    pocket_fc = np.array(
        data["pocket_formal_charge"], dtype=np.int8, copy=True
    )

    bp_types = (
        np.array(data["binding_pharm_types"], dtype=np.int64, copy=True)
        if "binding_pharm_types" in data
        else np.zeros((0,), dtype=np.int64)
    )
    bp_coords = (
        np.array(
            data["binding_pharm_coords"], dtype=np.float32, copy=True
        ).reshape(-1, 3)
        if "binding_pharm_coords" in data
        else np.zeros((0, 3), dtype=np.float32)
    )
    bp_dirs = (
        np.array(
            data["binding_pharm_directions"], dtype=np.float32, copy=True
        ).reshape(-1, 3)
        if "binding_pharm_directions" in data
        else np.zeros((0, 3), dtype=np.float32)
    )
    raw_aids = data.get("binding_pharm_atom_ids", "[]")
    bp_atom_ids: list[list[int]] = (
        json.loads(raw_aids) if isinstance(raw_aids, str) else list(raw_aids)
    )
    raw_ints = data.get("interactions_json", "[]")
    interactions: list[dict[str, Any]] = (
        json.loads(raw_ints) if isinstance(raw_ints, str) else list(raw_ints)
    )

    n_heavy = int(row.get("n_heavy_atoms", int((lig_numbers != 1).sum())))
    qed_val = row.get("qed", None)

    return {
        "kind": "pocket",
        "name": str(row.get("name", f"complex_{row.id}")),
        "smiles": str(data.get("smiles", row.get("smiles", ""))),
        "numbers": lig_numbers,
        "formal_charge": lig_fc,
        "bond_index": bond_index,
        "bond_type": bond_type,
        "enscond_bond_type": enscond_bond_type,
        "conformer_coords": lig_pos[None, :, :],
        "conformer_weights": None,
        "n_heavy_atoms": n_heavy,
        "qed": float(qed_val) if qed_val is not None else None,
        "pocket_coords": pocket_coords,
        "pocket_z": pocket_z,
        "pocket_formal_charge": pocket_fc,
        "pocket_res_names": list(data.get("pocket_res_names", [])),
        "pocket_atom_names": list(data.get("pocket_atom_names", [])),
        "pocket_res_ids": np.array(
            data.get(
                "pocket_res_ids", np.zeros(len(pocket_z), dtype=np.int32)
            ),
            dtype=np.int32,
            copy=True,
        ),
        "pocket_chain_id": str(data.get("pocket_chain_id", "A")),
        "interactions": interactions,
        "binding_pharm_types": bp_types,
        "binding_pharm_coords": bp_coords,
        "binding_pharm_directions": bp_dirs,
        "binding_pharm_atom_ids": bp_atom_ids,
    }


def load_enscond_pocket_rows(
    db_path: str,
    *,
    split: str | None = None,
    max_size: int = 48,
    min_qed: float | None = 0.3,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load SPINDR pocket-ligand items from an ASE ``.db`` file."""
    require_modules("data", ["ase"])
    from ase.db import connect  # noqa: PLC0415

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"EnsCond pocket db not found: {db_path}")

    accepted_splits = _split_aliases(split) if split is not None else None
    items: list[dict[str, Any]] = []
    with connect(db_path) as db:
        for row in db.select():
            if accepted_splits is not None:
                row_split = str(row.get("split", "")).strip().lower()
                if row_split and row_split not in accepted_splits:
                    continue
            item = _row_to_pocket_item(row)
            if not (1 <= item["n_heavy_atoms"] <= max_size):
                continue
            if (
                min_qed is not None
                and item["qed"] is not None
                and item["qed"] < min_qed
            ):
                continue
            items.append(item)
            if limit is not None and len(items) >= limit:
                break
    return items


def load_enscond_pair_rows(
    db_path: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load paired ``(compact, extended)`` benchmark items from ASE ``.db``."""
    require_modules("data", ["ase"])
    from ase.db import connect  # noqa: PLC0415

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"EnsCond pair db not found: {db_path}")

    pairs: list[dict[str, Any]] = []
    with connect(db_path) as db:
        for row in db.select():
            data = row.data
            mol_a = _row_to_mol_item(row)

            ext_numbers = np.array(
                data["ext_numbers"], dtype=np.int64, copy=True
            )
            ext_pos = np.array(
                data["ext_positions"], dtype=np.float32, copy=True
            ).reshape(-1, 3)
            ext_fc = np.array(
                data["ext_formal_charge"], dtype=np.int8, copy=True
            )
            ext_bi = np.array(
                data["ext_bond_index"], dtype=np.int64, copy=True
            )
            if ext_bi.size == 0:
                ext_bi = np.zeros((2, 0), dtype=np.int64)
            elif ext_bi.shape[0] != 2 and ext_bi.shape[-1] == 2:
                ext_bi = ext_bi.T.copy()
            ext_bt = np.array(data["ext_bond_type"], dtype=np.int8, copy=True)
            ext_ebt = (
                np.array(
                    data["ext_enscond_bond_type"], dtype=np.int8, copy=True
                )
                if "ext_enscond_bond_type" in data
                else None
            )
            mol_b = {
                "kind": "mol",
                "name": f"pair_{row.get('pair_idx', row.id)}_ext",
                "smiles": str(data.get("ext_smiles", "")),
                "numbers": ext_numbers,
                "formal_charge": ext_fc,
                "bond_index": ext_bi,
                "bond_type": ext_bt,
                "enscond_bond_type": ext_ebt,
                "conformer_coords": ext_pos[None, :, :],
                "conformer_weights": None,
                "n_heavy_atoms": int((ext_numbers != 1).sum()),
                "mean_pairwise_rmsd": None,
                "psa3d": None,
                "std_mean_pairwise_rmsd": None,
                "std_psa3d": None,
            }
            rec_raw = data.get("pair_record_json", "{}")
            rec = (
                json.loads(rec_raw)
                if isinstance(rec_raw, str)
                else dict(rec_raw)
            )
            pairs.append(
                {
                    "pair_idx": int(row.get("pair_idx", len(pairs))),
                    "mode": str(row.get("mode", "")),
                    "compact": mol_a,
                    "extended": mol_b,
                    "record": rec,
                }
            )
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def enscond_collate(items: list[dict[str, Any]]) -> EnsCondBatch:
    """Collate EnsCond molecule/pocket items into an ``EnsCondBatch``."""
    return EnsCondBatch({"enscond_items": list(items)})


class EnsCondDataset(Dataset):  # type: ignore[type-arg]
    """Combined multi-conformer molecule + optional SPINDR pocket dataset."""

    def __init__(
        self,
        entries: list[dict[str, Any]],
        *,
        atom_vocab: list[str] | None = None,
    ) -> None:
        self.entries = entries
        self.atom_vocab = list(atom_vocab or DEFAULT_ATOM_VOCAB)
        hist: Counter[int] = Counter()
        for entry in entries:
            n_heavy = int(entry.get("n_heavy_atoms", 0))
            if n_heavy > 0:
                hist[n_heavy] += 1
        self.n_atoms_hist: dict[int, int] = dict(sorted(hist.items()))
        self.graph3d_stats: dict[str, Any] = {
            "n_atoms_hist": dict(self.n_atoms_hist)
        }

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.entries[idx]


class EnsCondDataModule:
    """DataModule seam (`S14`) for joint GEOM ensemble + SPINDR training."""

    def __init__(
        self,
        mol_db_path: str | None = None,
        pocket_db_path: str | None = None,
        root: str | None = None,
        batch_size: int = 8,
        num_workers: int = 0,
        max_size: int = 48,
        min_qed: float = 0.3,
        n_pocket_replicates: int = 8,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42,
        limit: int | None = None,
        atom_vocab: list[str] | None = None,
        use_ohe_feature: bool = False,
        allow_unknown: bool = False,
        task_type: str = "diffusion_enscond",
        **kwargs: Any,
    ) -> None:
        self.mol_db_path = mol_db_path
        self.pocket_db_path = pocket_db_path
        self.root = root
        self.batch_size = int(batch_size)
        self.num_workers = min(4, max(0, int(num_workers)))
        self.max_size = int(max_size)
        self.min_qed = float(min_qed)
        self.n_pocket_replicates = max(1, int(n_pocket_replicates))
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)
        self.limit = limit
        self.atom_vocab = list(atom_vocab or DEFAULT_ATOM_VOCAB)
        self.use_ohe_feature = bool(use_ohe_feature)
        self.allow_unknown = bool(allow_unknown)
        self.task_type = task_type
        self.kwargs = kwargs

        self.train_set: EnsCondDataset | None = None
        self.valid_set: EnsCondDataset | None = None
        self.test_set: EnsCondDataset | None = None
        self.collate_fn = enscond_collate

    def _resolve_path(self, path: str | None) -> str | None:
        if not path:
            return None
        if os.path.isabs(path) or os.path.exists(path):
            return path
        if self.root:
            candidate = os.path.join(self.root, path)
            if os.path.exists(candidate):
                return candidate
        return path

    def _load_mol_splits(
        self, path: str
    ) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
    ]:
        require_modules("data", ["ase"])
        from ase.db import connect  # noqa: PLC0415

        if not os.path.exists(path):
            raise FileNotFoundError(f"EnsCond molecule db not found: {path}")

        stored_splits: dict[str, list[dict[str, Any]]] = {
            "train": [],
            "val": [],
            "test": [],
        }
        unsplit: list[dict[str, Any]] = []

        with connect(path) as db:
            for row in db.select():
                item = _row_to_mol_item(row)
                if not (1 <= item["n_heavy_atoms"] <= self.max_size):
                    continue
                raw_split = str(row.get("split", "")).strip().lower()
                if raw_split in ("train",):
                    stored_splits["train"].append(item)
                elif raw_split in ("val", "valid", "validation"):
                    stored_splits["val"].append(item)
                elif raw_split in ("test",):
                    stored_splits["test"].append(item)
                else:
                    unsplit.append(item)
                if (
                    self.limit is not None
                    and (
                        len(stored_splits["train"])
                        + len(stored_splits["val"])
                        + len(stored_splits["test"])
                        + len(unsplit)
                    )
                    >= self.limit
                ):
                    break

        if unsplit:
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(len(unsplit)).tolist()
            n_total = len(perm)
            n_train = max(1, int(round(n_total * self.train_ratio)))
            n_val = max(
                0,
                min(
                    n_total - n_train,
                    int(round(n_total * self.val_ratio)),
                ),
            )
            for idx in perm[:n_train]:
                stored_splits["train"].append(unsplit[idx])
            for idx in perm[n_train : n_train + n_val]:
                stored_splits["val"].append(unsplit[idx])
            for idx in perm[n_train + n_val :]:
                stored_splits["test"].append(unsplit[idx])

        return (
            stored_splits["train"],
            stored_splits["val"],
            stored_splits["test"],
        )

    def _load_pocket_splits(
        self, path: str
    ) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
    ]:
        train_pockets = load_enscond_pocket_rows(
            path,
            split="train",
            max_size=self.max_size,
            min_qed=self.min_qed,
            limit=self.limit,
        )
        val_pockets = load_enscond_pocket_rows(
            path,
            split="val",
            max_size=self.max_size,
            min_qed=self.min_qed,
            limit=self.limit,
        )
        test_pockets = load_enscond_pocket_rows(
            path,
            split="test",
            max_size=self.max_size,
            min_qed=self.min_qed,
            limit=self.limit,
        )
        if train_pockets and self.n_pocket_replicates > 1:
            train_pockets = train_pockets * self.n_pocket_replicates
        return train_pockets, val_pockets, test_pockets

    def load(self) -> None:
        """Populate ``train_set``, ``valid_set``, and ``test_set``."""
        mol_path = self._resolve_path(self.mol_db_path)
        pkt_path = self._resolve_path(self.pocket_db_path)
        if not mol_path and not pkt_path:
            raise ValueError(
                "EnsCondDataModule requires at least one of "
                "`mol_db_path` or `pocket_db_path`."
            )

        train_items: list[dict[str, Any]] = []
        val_items: list[dict[str, Any]] = []
        test_items: list[dict[str, Any]] = []

        if mol_path:
            m_tr, m_va, m_te = self._load_mol_splits(mol_path)
            train_items.extend(m_tr)
            val_items.extend(m_va)
            test_items.extend(m_te)

        if pkt_path:
            p_tr, p_va, p_te = self._load_pocket_splits(pkt_path)
            train_items.extend(p_tr)
            val_items.extend(p_va)
            test_items.extend(p_te)

        if not train_items:
            raise ValueError(
                f"EnsCondDataModule found 0 training items "
                f"(mol_db_path={mol_path!r}, pocket_db_path={pkt_path!r})."
            )
        if not val_items:
            val_items = list(train_items[: min(8, len(train_items))])
        if not test_items:
            test_items = list(val_items)

        self.train_set = EnsCondDataset(
            train_items, atom_vocab=self.atom_vocab
        )
        self.valid_set = EnsCondDataset(val_items, atom_vocab=self.atom_vocab)
        self.test_set = EnsCondDataset(test_items, atom_vocab=self.atom_vocab)
        logger.info(
            "EnsCond splits loaded: train=%d valid=%d test=%d",
            len(self.train_set),
            len(self.valid_set),
            len(self.test_set),
        )
