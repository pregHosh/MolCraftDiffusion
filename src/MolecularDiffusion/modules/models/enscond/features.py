"""Conformer profiles, stochastic augmentations, and transforms for EnsCond.

Ported from upstream ``enscondflow/data/profile.py``,
``enscondflow/data/features.py``, ``enscondflow/scriptutil.py``, and
``enscondflow/eval_pocket.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``), without ``h5py``, ``prolif``, or
``MDAnalysis``. Reuses ``remove_mean_with_mask`` and ``kabsch_align``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED, Crippen, rdFreeSASA, rdqueries
from scipy.spatial.transform import Rotation

import MolecularDiffusion.data.dataset  # noqa: F401
from MolecularDiffusion.data.datasets.graph3d_dataset import build_rdkit_mol
from MolecularDiffusion.modules.models.enscond.builder import (
    adj_from_edges,
    mol_from_atoms,
    pad_arrays,
)
from MolecularDiffusion.modules.models.enscond.pharmacophore import (
    PharmacophoreFinder,
)
from MolecularDiffusion.modules.models.enscond.vocab import (
    PT,
    SUPPORTED_STEREO,
    BondVocab,
)
from MolecularDiffusion.utils.geometry.geom_utils import remove_mean_with_mask
from MolecularDiffusion.utils.metrics.geom_metrics import kabsch_align

# Fixed model standardisation constants (`scriptutil.py:33-37`).
MEAN_PAIRWISE_RMSD_MEAN = 2.3
MEAN_PAIRWISE_RMSD_STD = 0.5
PSA3D_MEAN = 105.0
PSA3D_STD = 50.0

# Property sampling stds for pocket conditional eval (`eval_pocket.py:41-42`).
PAIR_RMSD_STD_DEV = 0.1
PSA3D_STD_DEV = 10.0
MIN_QED = 0.3

SINGLE_ATOM_TYPE_MAP: dict[str, str] = {
    "HBDonor": "Donor",
    "HBAcceptor": "Acceptor",
    "Cationic": "Cation",
    "Anionic": "Anion",
    "Hydrophobic": "Hydrophobe",
}
PI_TYPE_MAP: dict[str, str] = {
    "PiStacking": "Aromatic",
    "PiCation": "Aromatic",
    "CationPi": "Cation",
}


@dataclass
class InteractionRecord:
    """Lightweight protein-ligand interaction (`repr/interactions.py`)."""

    ligand_atoms: tuple[int, ...]
    interaction_type: str
    protein_atoms: tuple[int, ...] = (0,)


class ConfProfile:
    """Shape and pharmacophore point cloud profile (`data/profile.py`)."""

    def __init__(
        self,
        positions: np.ndarray,
        types: np.ndarray,
        atom_ids: list[tuple[int, ...]],
        directions: np.ndarray | None = None,
        rotated: bool = False,
        profile_mode: int = 0,
        pos_noise_std: float = 0.0,
    ) -> None:
        if not (len(positions) == len(types) == len(atom_ids)):
            msg = "All profile arrays must have the same number of points."
            raise ValueError(msg)
        self.positions = positions
        self.types = types
        self.atom_ids = atom_ids
        self.directions = (
            directions
            if directions is not None
            else np.zeros_like(positions)
        )
        self.rotated = rotated
        self.profile_mode = profile_mode
        self.pos_noise_std = pos_noise_std

    @staticmethod
    def batch_profiles(
        profiles: list[ConfProfile],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Pad a batch of ``ConfProfile`` objects into 7 numpy arrays."""
        if all(len(p.positions) == 0 for p in profiles):
            bs = len(profiles)
            positions_arr = np.zeros((bs, 1, 3), dtype=np.float32)
            types_arr = np.zeros((bs, 1), dtype=np.int64)
            directions_arr = np.zeros((bs, 1, 3), dtype=np.float32)
            mask_arr = np.zeros((bs, 1), dtype=np.int64)
        else:
            positions_arr = pad_arrays(
                [
                    p.positions
                    if len(p.positions) > 0
                    else np.zeros((0, 3), dtype=np.float32)
                    for p in profiles
                ]
            )
            types_arr = pad_arrays(
                [
                    p.types
                    if len(p.types) > 0
                    else np.zeros((0,), dtype=np.int64)
                    for p in profiles
                ]
            ).astype(np.int64)
            directions_arr = pad_arrays(
                [
                    p.directions
                    if len(p.directions) > 0
                    else np.zeros((0, 3), dtype=np.float32)
                    for p in profiles
                ]
            )
            mask_arr = pad_arrays(
                [np.ones(len(p.positions), dtype=np.int64) for p in profiles]
            ).astype(np.int64)

        rotated_arr = np.array(
            [int(p.rotated) for p in profiles], dtype=np.int64
        )
        mode_arr = np.array(
            [int(p.profile_mode) for p in profiles], dtype=np.int64
        )
        noise_std_arr = np.array(
            [float(p.pos_noise_std) for p in profiles], dtype=np.float32
        )
        return (
            positions_arr,
            types_arr,
            directions_arr,
            mask_arr,
            rotated_arr,
            mode_arr,
            noise_std_arr,
        )


def profile_batch_to_dict(batch: list[ConfProfile]) -> dict[str, Any]:
    """Convert ``list[ConfProfile]`` into the tensor dictionary for encoder."""
    arrays = ConfProfile.batch_profiles(batch)
    return {
        "coords": torch.from_numpy(arrays[0]).float(),
        "types": torch.from_numpy(arrays[1]).long(),
        "directions": torch.from_numpy(arrays[2]).float(),
        "mask": torch.from_numpy(arrays[3]).long(),
        "rotated": torch.from_numpy(arrays[4]).long(),
        "profile_mode": torch.from_numpy(arrays[5]).long(),
        "pos_noise_std": torch.from_numpy(arrays[6]).float(),
        "raw": batch,
    }


def _center_coords_tensor_with_mask(
    coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Center ``(K,N,3)`` or ``(N,3)`` array via ``remove_mean_with_mask``."""
    squeeze = coords.ndim == 2  # noqa: PLR2004
    arr = coords[np.newaxis] if squeeze else coords
    t_coords = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    mask = torch.ones(
        (t_coords.size(0), t_coords.size(1), 1), dtype=torch.float32
    )
    com = t_coords.mean(dim=1, keepdim=True).numpy()
    centered = remove_mean_with_mask(t_coords, mask).numpy()
    if squeeze:
        return centered[0], com[0, 0]
    return centered, com[:, 0, :]


def rdkit_mol_to_enscond_bonds(mol: Chem.rdchem.Mol) -> np.ndarray:
    """Extract upper-triangular ``[E, 3]`` 10-class ``BondVocab`` array."""
    kekul_mol = Chem.Mol(mol)
    Chem.Kekulize(kekul_mol, clearAromaticFlags=False)
    bond_list: list[list[int]] = []
    for bond in kekul_mol.GetBonds():
        bond_start = bond.GetBeginAtomIdx()
        bond_end = bond.GetEndAtomIdx()
        if bond_start > bond_end:
            bond_start, bond_end = bond_end, bond_start
        bond_type = bond.GetBondType()
        is_arom = bond.GetIsAromatic()
        stereo = bond.GetStereo()
        is_stereo_bond = bond_type == Chem.BondType.DOUBLE and not is_arom
        stereo = (
            stereo
            if stereo in SUPPORTED_STEREO and is_stereo_bond
            else Chem.BondStereo.STEREONONE
        )
        bond_index = BondVocab.get_index(bond_type, is_arom, stereo)
        bond_list.append([bond_start, bond_end, bond_index])
    if not bond_list:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(bond_list, dtype=np.int32)


class EnsCondMol:
    """In-memory molecular conformer ensemble (`enscondflow/repr/mol.py`)."""

    def __init__(
        self,
        atomics: np.ndarray,
        bonds: np.ndarray,
        charges: np.ndarray | None = None,
        coords: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.atomics = np.asarray(atomics, dtype=np.int16).reshape(-1)
        self.charges = (
            np.zeros_like(self.atomics, dtype=np.int16)
            if charges is None
            else np.asarray(charges, dtype=np.int16).reshape(-1)
        )
        bonds_arr = np.asarray(bonds, dtype=np.int32)
        self.bonds = (
            np.zeros((0, 3), dtype=np.int32)
            if bonds_arr.size == 0
            else bonds_arr.reshape(-1, 3)
        )
        if coords is not None:
            c_arr = np.asarray(coords, dtype=np.float32)
            if c_arr.ndim == 2:  # noqa: PLR2004
                c_arr = c_arr[np.newaxis]
            self.coords: np.ndarray | None = c_arr
        else:
            self.coords = None
        self.weights = (
            np.asarray(weights, dtype=np.float32).reshape(-1)
            if weights is not None
            else None
        )
        self.meta: dict[str, Any] = {} if meta is None else meta

    def __len__(self) -> int:
        return int(self.atomics.shape[0])

    @property
    def seq_length(self) -> int:
        """Number of atom slots in this molecule."""
        return len(self)

    @property
    def n_conformers(self) -> int:
        """Number of conformers stored on this molecule."""
        return 0 if self.coords is None else int(self.coords.shape[0])

    @property
    def charged_symbols(self) -> list[str]:
        """Return ``'<Symbol>_<fc>'`` token strings for ``AtomVocab``."""
        return [
            f"{PT.symbol_from_atomic(int(z))}_{int(fc)}"
            for z, fc in zip(
                self.atomics.tolist(), self.charges.tolist(), strict=True
            )
        ]

    @property
    def adjacency(self) -> np.ndarray:
        """Return symmetric dense ``[N, N]`` ``BondVocab`` matrix."""
        n_atoms = len(self)
        if len(self.bonds) == 0:
            return np.zeros((n_atoms, n_atoms), dtype=np.int32)
        b_tensor = torch.tensor(self.bonds, dtype=torch.int32)
        adj = adj_from_edges(
            b_tensor[:, :2], b_tensor[:, 2], n_atoms, symmetric=True
        )
        return adj.numpy()

    def get_conformer(self, idx: int = 0) -> np.ndarray:
        """Return a copy of conformer ``idx`` with shape ``(N, 3)``."""
        if self.coords is None:
            msg = "EnsCondMol has no conformer coordinates."
            raise RuntimeError(msg)
        return self.coords[idx].copy()

    def copy(self) -> EnsCondMol:
        """Deep copy molecule and metadata."""
        return EnsCondMol(
            atomics=self.atomics.copy(),
            bonds=self.bonds.copy(),
            charges=self.charges.copy(),
            coords=self.coords.copy() if self.coords is not None else None,
            weights=self.weights.copy() if self.weights is not None else None,
            meta=copy.deepcopy(self.meta),
        )

    def copy_with(
        self,
        atomics: np.ndarray | None = None,
        bonds: np.ndarray | None = None,
        charges: np.ndarray | None = None,
        coords: np.ndarray | None = None,
        weights: np.ndarray | None = None,
    ) -> EnsCondMol:
        """Return a copy with selected fields replaced."""
        use_weights = (
            weights.copy()
            if weights is not None
            else (
                self.weights.copy()
                if (coords is None and self.weights is not None)
                else None
            )
        )
        return EnsCondMol(
            atomics=self.atomics.copy() if atomics is None else atomics.copy(),
            bonds=self.bonds.copy() if bonds is None else bonds.copy(),
            charges=self.charges.copy() if charges is None else charges.copy(),
            coords=(
                self.coords.copy()
                if (coords is None and self.coords is not None)
                else (coords.copy() if coords is not None else None)
            ),
            weights=use_weights,
            meta=copy.deepcopy(self.meta),
        )

    def permute(
        self, indices: list[int] | np.ndarray, in_place: bool = False
    ) -> EnsCondMol:
        """Subset or permute atom indices and remap bonds accordingly."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        new_atomics = self.atomics[idx_arr].astype(np.int16)
        new_charges = self.charges[idx_arr].astype(np.int16)
        new_coords = (
            self.coords[:, idx_arr, :].astype(np.float32)
            if self.coords is not None
            else None
        )

        if len(self.bonds) > 0 and len(idx_arr) > 0:
            b_idx = self.bonds[:, :2]
            b_types = self.bonds[:, 2]
            keep = np.isin(b_idx, idx_arr).all(axis=1)
            rem_idx = b_idx[keep]
            rem_types = b_types[keep]
            index_map = np.full((int(idx_arr.max()) + 1,), -1, dtype=np.int64)
            index_map[idx_arr] = np.arange(idx_arr.shape[0], dtype=np.int64)
            mapped_idx = index_map[rem_idx]
            new_bonds = np.concatenate(
                (mapped_idx, rem_types[:, None]), axis=1
            ).astype(np.int32)
        else:
            new_bonds = np.zeros((0, 3), dtype=np.int32)

        if in_place:
            self.atomics = new_atomics
            self.charges = new_charges
            self.bonds = new_bonds
            self.coords = new_coords
            return self
        return EnsCondMol(
            atomics=new_atomics,
            bonds=new_bonds,
            charges=new_charges,
            coords=new_coords,
            weights=self.weights.copy() if self.weights is not None else None,
            meta=copy.deepcopy(self.meta),
        )

    def remove_hs(self) -> EnsCondMol:
        """Return a copy with explicit hydrogen atoms (`Z == 1`) stripped."""
        non_h = np.arange(len(self.atomics))[self.atomics != 1]
        return self.permute(non_h, in_place=False)

    def center_com(self) -> EnsCondMol:
        """Return a copy with each conformer centered at its heavy/atom CoM."""
        if self.coords is None:
            return self.copy()
        centered, _ = _center_coords_tensor_with_mask(self.coords)
        return self.copy_with(coords=centered)

    def shift(self, delta: np.ndarray) -> EnsCondMol:
        """Translate coordinates by ``delta (3,)``."""
        if self.coords is None:
            return self.copy()
        shifted = (
            self.coords
            + np.asarray(delta, dtype=np.float32).reshape(1, 1, 3)
        )
        return self.copy_with(coords=shifted)

    def rotate(self, rotation: Rotation) -> EnsCondMol:
        """Rotate all conformers by ``rotation``."""
        if self.coords is None:
            return self.copy()
        rotated = np.stack(
            [rotation.apply(conf) for conf in self.coords], axis=0
        ).astype(np.float32)
        return self.copy_with(coords=rotated)

    def pad(
        self,
        n_atoms: int,
        pad_atomic: int = 0,
        pad_charge: int = 0,
        pad_coord_mode: str = "com",
        in_place: bool = False,
    ) -> EnsCondMol:
        """Pad molecule to ``n_atoms`` slots using ``pad_coord_mode``."""
        if n_atoms < len(self):
            msg = f"Cannot pad {len(self)} atoms down to {n_atoms}."
            raise ValueError(msg)
        if n_atoms == len(self):
            return self if in_place else self.copy()

        n_pad = n_atoms - len(self)
        atomics = np.concatenate(
            (self.atomics, np.full((n_pad,), pad_atomic, dtype=np.int16)),
            axis=0,
        )
        charges = np.concatenate(
            (self.charges, np.full((n_pad,), pad_charge, dtype=np.int16)),
            axis=0,
        )
        new_coords: np.ndarray | None = None
        if self.coords is not None:
            if pad_coord_mode == "zeros":
                pad_c = np.zeros(
                    (self.n_conformers, n_pad, 3), dtype=np.float32
                )
            elif pad_coord_mode == "com":
                com = self.coords.mean(axis=1, keepdims=True)
                pad_c = np.broadcast_to(
                    com, (self.n_conformers, n_pad, 3)
                ).copy()
            elif pad_coord_mode == "resample":
                indices = np.random.choice(len(self), n_pad)
                pad_c = self.coords[:, indices]
            else:
                msg = f"Unsupported pad_coord_mode {pad_coord_mode!r}"
                raise ValueError(msg)
            new_coords = np.concatenate((self.coords, pad_c), axis=1).astype(
                np.float32
            )

        if in_place:
            self.atomics = atomics
            self.charges = charges
            self.coords = new_coords
            return self
        return self.copy_with(
            atomics=atomics, charges=charges, coords=new_coords
        )

    def to_rdkit(self, sanitise: bool = False) -> Chem.rdchem.Mol:
        """Convert to RDKit ``Mol`` via ``mol_from_atoms``."""
        rd_mol = mol_from_atoms(
            self.atomics,
            self.bonds,
            coords=self.coords,
            charges=self.charges,
            sanitise=sanitise,
        )
        if rd_mol is None:
            msg = "Failed to convert EnsCondMol to RDKit Mol."
            raise RuntimeError(msg)
        if self.weights is not None:
            for idx, conf in enumerate(rd_mol.GetConformers()):
                conf.SetProp("weight", str(float(self.weights[idx])))
        return rd_mol

    @staticmethod
    def from_rdkit(rdkit_mol: Chem.rdchem.Mol) -> EnsCondMol:
        """Construct ``EnsCondMol`` from an RDKit ``Mol`` (`mol.py:256`)."""
        atomics = np.array(
            [atom.GetAtomicNum() for atom in rdkit_mol.GetAtoms()],
            dtype=np.int16,
        )
        charges = np.array(
            [atom.GetFormalCharge() for atom in rdkit_mol.GetAtoms()],
            dtype=np.int16,
        )
        bonds = rdkit_mol_to_enscond_bonds(rdkit_mol)
        coords: np.ndarray | None = None
        weights: np.ndarray | None = None
        if rdkit_mol.GetNumConformers() > 0:
            c_list = []
            w_list: list[float | None] = []
            for conf in rdkit_mol.GetConformers():
                c_list.append(np.array(conf.GetPositions(), dtype=np.float32))
                try:
                    w_list.append(float(conf.GetProp("weight")))
                except Exception:  # noqa: BLE001
                    w_list.append(None)
            coords = np.stack(c_list, axis=0)
            if all(w is not None for w in w_list):
                weights = np.array(w_list, dtype=np.float32)
        return EnsCondMol(
            atomics=atomics,
            bonds=bonds,
            charges=charges,
            coords=coords,
            weights=weights,
        )

    @staticmethod
    def from_canonical(
        numbers: np.ndarray,
        formal_charge: np.ndarray,
        bond_index: np.ndarray,
        bond_type: np.ndarray,
        coords: np.ndarray,
        weights: np.ndarray | None = None,
        enscond_bond_type: np.ndarray | None = None,
        meta: dict[str, Any] | None = None,
    ) -> EnsCondMol:
        """Build ``EnsCondMol`` from canonical 5-class ``graph3d`` fields."""
        z_arr = np.asarray(numbers, dtype=np.int16).reshape(-1)
        fc_arr = np.asarray(formal_charge, dtype=np.int16).reshape(-1)
        bi_arr = np.asarray(bond_index, dtype=np.int64).reshape(2, -1)
        bt_arr = np.asarray(bond_type, dtype=np.int64).reshape(-1)
        if bi_arr.shape[1] > 0 and not bool(
            (bi_arr[0] < bi_arr[1]).all().item()
        ):
            msg = (
                "Canonical graph3d bond_index must be strictly "
                "upper-triangular (i < j)."
            )
            raise ValueError(msg)

        c_arr = np.asarray(coords, dtype=np.float32)
        conf0 = c_arr[0] if c_arr.ndim == 3 else c_arr  # noqa: PLR2004

        if (
            enscond_bond_type is not None
            and len(enscond_bond_type) == bi_arr.shape[1]
        ):
            ebt = np.asarray(enscond_bond_type, dtype=np.int32).reshape(-1)
            bonds = (
                np.stack([bi_arr[0], bi_arr[1], ebt], axis=1).astype(np.int32)
                if bi_arr.shape[1] > 0
                else np.zeros((0, 3), dtype=np.int32)
            )
        else:
            rd_mol = build_rdkit_mol(
                z_arr,
                bi_arr,
                bt_arr,
                formal_charge=fc_arr,
                coords=conf0,
                sanitize=True,
                assign_stereo=True,
            )
            bonds = rdkit_mol_to_enscond_bonds(rd_mol)

        return EnsCondMol(
            atomics=z_arr,
            bonds=bonds,
            charges=fc_arr,
            coords=c_arr,
            weights=weights,
            meta=meta,
        )


class EnsCondProtein:
    """Heavy-atom protein pocket representation (`repr/protein.py`)."""

    def __init__(
        self,
        atomics: np.ndarray,
        coords: np.ndarray,
        charges: np.ndarray | None = None,
        res_names: list[str] | np.ndarray | None = None,
        atom_names: list[str] | np.ndarray | None = None,
        res_ids: np.ndarray | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.atomics = np.asarray(atomics, dtype=np.int16).reshape(-1)
        self.charges = (
            np.zeros_like(self.atomics, dtype=np.int16)
            if charges is None
            else np.asarray(charges, dtype=np.int16).reshape(-1)
        )
        c_arr = np.asarray(coords, dtype=np.float32)
        if c_arr.ndim == 3:  # noqa: PLR2004
            c_arr = c_arr[0]
        self.coords = c_arr.reshape(-1, 3)
        self.res_names = (
            [str(x) for x in np.asarray(res_names).tolist()]
            if res_names is not None
            else ["UNK"] * len(self.atomics)
        )
        self.atom_names = (
            [str(x) for x in np.asarray(atom_names).tolist()]
            if atom_names is not None
            else ["CA"] * len(self.atomics)
        )
        self.res_ids = (
            np.asarray(res_ids, dtype=np.int32).reshape(-1)
            if res_ids is not None
            else np.ones((len(self.atomics),), dtype=np.int32)
        )
        self.meta: dict[str, Any] = {} if meta is None else meta

    def __len__(self) -> int:
        return int(self.atomics.shape[0])

    @property
    def seq_length(self) -> int:
        """Number of pocket atoms."""
        return len(self)

    @property
    def charged_symbols(self) -> list[str]:
        """Return ``'<Symbol>_<fc>'`` token strings for ``AtomVocab``."""
        return [
            f"{PT.symbol_from_atomic(int(z))}_{int(fc)}"
            for z, fc in zip(
                self.atomics.tolist(), self.charges.tolist(), strict=True
            )
        ]

    def copy(self) -> EnsCondProtein:
        """Deep copy pocket representation."""
        return EnsCondProtein(
            atomics=self.atomics.copy(),
            coords=self.coords.copy(),
            charges=self.charges.copy(),
            res_names=list(self.res_names),
            atom_names=list(self.atom_names),
            res_ids=self.res_ids.copy(),
            meta=copy.deepcopy(self.meta),
        )

    def copy_with(
        self,
        atomics: np.ndarray | None = None,
        coords: np.ndarray | None = None,
        charges: np.ndarray | None = None,
    ) -> EnsCondProtein:
        """Return copy with updated arrays."""
        return EnsCondProtein(
            atomics=self.atomics.copy() if atomics is None else atomics.copy(),
            coords=self.coords.copy() if coords is None else coords.copy(),
            charges=self.charges.copy() if charges is None else charges.copy(),
            res_names=list(self.res_names),
            atom_names=list(self.atom_names),
            res_ids=self.res_ids.copy(),
            meta=copy.deepcopy(self.meta),
        )

    def remove_hs(self) -> EnsCondProtein:
        """Strip explicit hydrogens (`Z == 1`) from pocket."""
        keep = self.atomics != 1
        keep_list = keep.tolist()
        return EnsCondProtein(
            atomics=self.atomics[keep],
            coords=self.coords[keep],
            charges=self.charges[keep],
            res_names=[
                r for r, m in zip(self.res_names, keep_list, strict=True) if m
            ],
            atom_names=[
                a for a, m in zip(self.atom_names, keep_list, strict=True) if m
            ],
            res_ids=self.res_ids[keep],
            meta=copy.deepcopy(self.meta),
        )

    def shift(self, delta: np.ndarray) -> EnsCondProtein:
        """Translate pocket coordinates by ``delta (3,)``."""
        shift_arr = np.asarray(delta, dtype=np.float32).reshape(1, 3)
        return self.copy_with(coords=self.coords + shift_arr)

    def rotate(self, rotation: Rotation) -> EnsCondProtein:
        """Rotate pocket coordinates by ``rotation``."""
        return self.copy_with(
            coords=rotation.apply(self.coords).astype(np.float32)
        )


class EnsCondComplex:
    """Protein-ligand binding complex (`repr/complex.py`)."""

    def __init__(
        self,
        protein: EnsCondProtein,
        ligand: EnsCondMol,
        interactions: list[InteractionRecord] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.protein = protein
        self.ligand = ligand
        self.interactions = interactions
        self.meta: dict[str, Any] = {} if meta is None else meta

    def copy(self) -> EnsCondComplex:
        """Deep copy binding complex."""
        return EnsCondComplex(
            protein=self.protein.copy(),
            ligand=self.ligand.copy(),
            interactions=(
                copy.deepcopy(self.interactions)
                if self.interactions is not None
                else None
            ),
            meta=copy.deepcopy(self.meta),
        )

    def copy_with(
        self,
        protein: EnsCondProtein | None = None,
        ligand: EnsCondMol | None = None,
    ) -> EnsCondComplex:
        """Return copy with updated protein or ligand."""
        return EnsCondComplex(
            protein=self.protein.copy() if protein is None else protein,
            ligand=self.ligand.copy() if ligand is None else ligand,
            interactions=(
                copy.deepcopy(self.interactions)
                if self.interactions is not None
                else None
            ),
            meta=copy.deepcopy(self.meta),
        )

    def remove_hs(self) -> EnsCondComplex:
        """Strip explicit hydrogens from both protein and ligand."""
        return EnsCondComplex(
            protein=self.protein.remove_hs(),
            ligand=self.ligand.remove_hs(),
            interactions=None,
            meta=copy.deepcopy(self.meta),
        )

    def shift_to_pocket_origin(self) -> tuple[EnsCondComplex, np.ndarray]:
        """Shift both ligand and protein so pocket CoM is at the origin."""
        _, pkt_com = _center_coords_tensor_with_mask(self.protein.coords)
        shift_vec = -pkt_com
        return (
            self.copy_with(
                protein=self.protein.shift(shift_vec),
                ligand=self.ligand.shift(shift_vec),
            ),
            shift_vec,
        )

    def shift_to_ligand_origin(self) -> tuple[EnsCondComplex, np.ndarray]:
        """Shift both ligand and protein so ligand CoM is at the origin."""
        _, lig_com = _center_coords_tensor_with_mask(
            self.ligand.get_conformer(0)
        )
        shift_vec = -lig_com
        return (
            self.copy_with(
                protein=self.protein.shift(shift_vec),
                ligand=self.ligand.shift(shift_vec),
            ),
            shift_vec,
        )

    def rotate(self, rotation: Rotation) -> EnsCondComplex:
        """Rotate both ligand and protein by ``rotation``."""
        return self.copy_with(
            protein=self.protein.rotate(rotation),
            ligand=self.ligand.rotate(rotation),
        )


def compute_mean_pairwise_rmsd(
    coords: np.ndarray, max_pairs: int = 200
) -> float:
    """Mean pairwise Kabsch RMSD across conformers (`features.py:414-446`)."""
    n_confs = int(coords.shape[0])
    if n_confs < 2:  # noqa: PLR2004
        return 0.0
    centered, _ = _center_coords_tensor_with_mask(coords)
    idx_i, idx_j = np.triu_indices(n_confs, k=1)
    if len(idx_i) > max_pairs:
        sel = np.random.choice(len(idx_i), size=max_pairs, replace=False)
        idx_i, idx_j = idx_i[sel], idx_j[sel]
    rmsds = []
    for i, j in zip(idx_i.tolist(), idx_j.tolist(), strict=True):
        aligned = kabsch_align(centered[j], centered[i])
        sq_diff = ((aligned - centered[i]) ** 2).sum(axis=1).mean()
        rmsd = float(np.sqrt(sq_diff))
        rmsds.append(rmsd)
    return float(np.mean(rmsds))


def compute_psa3d(rdkit_mol: Chem.rdchem.Mol) -> float:
    """Mean 3D polar SASA across conformers (`features.py:448-490`)."""
    n_confs = rdkit_mol.GetNumConformers()
    if n_confs < 1:
        return 0.0
    mol = Chem.Mol(rdkit_mol)
    has_polar = False
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum in (7, 8):
            atom.SetBoolProp("_polar", True)
            has_polar = True
        elif anum == 1:
            for neighbor in atom.GetNeighbors():
                if neighbor.GetAtomicNum() in (7, 8):
                    atom.SetBoolProp("_polar", True)
                    has_polar = True
                    break
    if not has_polar:
        return 0.0
    radii = [
        Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum())
        for a in mol.GetAtoms()
    ]
    polar_query = rdqueries.HasPropQueryAtom("_polar")
    psa_values = [
        float(rdFreeSASA.CalcSASA(mol, radii, confIdx=cid, query=polar_query))
        for cid in range(n_confs)
    ]
    return float(np.mean(psa_values))


class Pharmacophores:
    """Molecule SMARTS pharmacophores with H-donor + ring-normal directions."""

    CACHE_KEY = "_pharmacophores"

    def __init__(self, conf_idx: int = 0, raise_on_err: bool = False) -> None:
        self.conf_idx = conf_idx
        self.raise_on_err = raise_on_err

    def __call__(
        self, mol: EnsCondMol
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]], np.ndarray]:
        """Extract ``(types, coords, atom_ids, directions)`` for ``mol``."""
        try:
            if (
                self.CACHE_KEY in mol.meta
                and "coords" in mol.meta[self.CACHE_KEY]
            ):
                cached = mol.meta[self.CACHE_KEY]
                return (
                    cached["types"],
                    cached["coords"],
                    cached["atom_ids"],
                    cached["directions"],
                )

            mol_with_hs = mol.to_rdkit(sanitise=True)
            heavy_to_full = PharmacophoreFinder.build_heavy_to_full_map(
                mol_with_hs
            )
            mol_no_hs = mol.remove_hs()
            rdkit_mol = mol_no_hs.to_rdkit(sanitise=True)

            pharm_feats = PharmacophoreFinder.run_mol(
                rdkit_mol, conf_idx=self.conf_idx
            )
            pharm_feats = PharmacophoreFinder.expand_donor_directions(
                mol_with_hs,
                heavy_to_full,
                pharm_feats,
                conf_idx=self.conf_idx,
            )
            pharm_feats = PharmacophoreFinder.expand_aromatic_directions(
                rdkit_mol, pharm_feats, conf_idx=self.conf_idx
            )

            types = np.array([f.type for f in pharm_feats])
            coords = (
                np.array([f.position for f in pharm_feats])
                if pharm_feats
                else np.zeros((0, 3))
            )
            atom_ids = [f.atom_ids for f in pharm_feats]
            directions = (
                np.array([f.direction for f in pharm_feats])
                if pharm_feats
                else np.zeros((0, 3))
            )
            return types, coords, atom_ids, directions
        except Exception:
            if self.raise_on_err:
                raise
            return (
                np.array([]),
                np.zeros((0, 3)),
                [],
                np.zeros((0, 3)),
            )


class InteractionProfile:
    """Ligand heavy-atom shape + SMARTS pharmacophore (`features.py:714`)."""

    def __init__(
        self,
        name: str = "profile",
        include_pharms: bool = True,
        conf_idx: int = 0,
        raise_on_err: bool = False,
    ) -> None:
        self.name = name
        self.include_pharms = include_pharms
        self.conf_idx = conf_idx
        self.raise_on_err = raise_on_err
        self.pharm = Pharmacophores(
            conf_idx=conf_idx, raise_on_err=raise_on_err
        )

    def __call__(self, mol: EnsCondMol) -> ConfProfile:
        """Build ``ConfProfile`` from ``mol``."""
        mol_heavy = mol.remove_hs()
        shape_pos = mol_heavy.get_conformer(self.conf_idx)
        shape_atom_ids = [(i,) for i in range(len(shape_pos))]

        if self.include_pharms:
            types, pharm_pos, pharm_atom_ids, pharm_directions = self.pharm(
                mol
            )
        else:
            types = np.array([])
            pharm_pos = np.zeros((0, 3))
            pharm_atom_ids = []
            pharm_directions = np.zeros((0, 3))

        positions = np.concatenate((shape_pos, pharm_pos), axis=0)
        atom_ids = shape_atom_ids + pharm_atom_ids
        shape_directions = np.zeros_like(shape_pos)
        directions = (
            np.concatenate((shape_directions, pharm_directions), axis=0)
            if len(pharm_directions) > 0
            else shape_directions
        )
        shape_types = np.ones(len(shape_pos))
        all_types = (
            np.concatenate((shape_types, types + 2), axis=0)
            if len(types) > 0
            else shape_types
        )
        return ConfProfile(
            positions, all_types, atom_ids, directions=directions
        )


class BindingProfile:
    """Crystal protein-ligand interaction profile (`features.py:755-924`)."""

    CACHE_KEY = "_binding_profile"

    def __init__(
        self, name: str = "binding-profile", raise_on_err: bool = False
    ) -> None:
        self.name = name
        self.raise_on_err = raise_on_err
        self.shape_profile = InteractionProfile(
            include_pharms=False, raise_on_err=raise_on_err
        )

    def __call__(self, system: EnsCondComplex) -> ConfProfile:
        """Build ``ConfProfile`` from ``system`` interactions or cache."""
        cached = system.ligand.meta.get(self.CACHE_KEY)
        if isinstance(cached, ConfProfile):
            return cached

        base = self.shape_profile(system.ligand)
        if system.interactions is not None:
            pharm_types, pharm_pos, pharm_atom_ids, pharm_directions = (
                self._extract_interaction_pharmacophores(system)
            )
        elif isinstance(cached, dict) and "types" in cached:
            pharm_types = np.asarray(cached["types"])
            pharm_pos = np.asarray(cached["coords"])
            pharm_atom_ids = [tuple(a) for a in cached["atom_ids"]]
            pharm_directions = np.asarray(cached["directions"])
        else:
            pharm_types = np.array([])
            pharm_pos = np.zeros((0, 3))
            pharm_atom_ids = []
            pharm_directions = np.zeros((0, 3))

        positions = np.concatenate((base.positions, pharm_pos), axis=0)
        atom_ids = base.atom_ids + pharm_atom_ids
        shape_directions = np.zeros_like(base.positions)
        directions = (
            np.concatenate((shape_directions, pharm_directions), axis=0)
            if len(pharm_directions) > 0
            else shape_directions
        )
        shape_types = np.ones(len(base.positions))
        types = (
            np.concatenate((shape_types, pharm_types + 2), axis=0)
            if len(pharm_types) > 0
            else shape_types
        )
        return ConfProfile(
            positions, types, atom_ids=atom_ids, directions=directions
        )

    @staticmethod
    def _extract_interaction_pharmacophores(
        system: EnsCondComplex,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]], np.ndarray]:
        """Extract centroid pharmacophores matching crystal PL interactions.

        Note (`features.py:852-858`): calls ``expand_donor_directions`` ONLY
        (not ``expand_aromatic_directions``), leaving ``[0, 0, 0]`` directions
        on aromatic interaction points exactly like upstream.
        """
        full_rdkit = system.ligand.to_rdkit(sanitise=True)
        heavy_atom_map: dict[int, int] = {}
        heavy_idx = 0
        for i in range(full_rdkit.GetNumAtoms()):
            if full_rdkit.GetAtomWithIdx(i).GetAtomicNum() != 1:
                heavy_atom_map[i] = heavy_idx
                heavy_idx += 1

        ligand_no_hs = system.ligand.remove_hs()
        rdkit_mol = ligand_no_hs.to_rdkit(sanitise=True)
        detected_feats = PharmacophoreFinder.run_mol(rdkit_mol)
        heavy_to_full = PharmacophoreFinder.build_heavy_to_full_map(full_rdkit)
        detected_feats = PharmacophoreFinder.expand_donor_directions(
            full_rdkit, heavy_to_full, detected_feats
        )

        features_by_type: dict[int, list[Any]] = {}
        for feat in detected_feats:
            features_by_type.setdefault(feat.type, []).append(feat)

        seen: set[tuple[int, tuple[int, ...], tuple[float, ...]]] = set()
        points: list[
            tuple[int, np.ndarray, tuple[int, ...], np.ndarray]
        ] = []
        vocab = set(PharmacophoreFinder.get_feature_vocab())

        for interaction in system.interactions or []:
            int_type = interaction.interaction_type
            ligand_atoms = tuple(
                heavy_atom_map[a]
                for a in interaction.ligand_atoms
                if a in heavy_atom_map
            )
            if not ligand_atoms:
                continue
            pharm_name = SINGLE_ATOM_TYPE_MAP.get(int_type) or PI_TYPE_MAP.get(
                int_type
            )
            if pharm_name is None or pharm_name not in vocab:
                continue
            pharm_idx = PharmacophoreFinder.get_feature_index(pharm_name)

            best_feat = None
            best_overlap = 0
            inter_set = set(ligand_atoms)
            for cand in features_by_type.get(pharm_idx, []):
                overlap = len(inter_set & set(cand.atom_ids))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_feat = cand
            if best_feat is None:
                continue

            assert best_feat.direction is not None
            dir_tuple = tuple(best_feat.direction.tolist())
            key = (pharm_idx, best_feat.atom_ids, dir_tuple)
            if key not in seen:
                seen.add(key)
                points.append(
                    (
                        pharm_idx,
                        best_feat.position,
                        best_feat.atom_ids,
                        best_feat.direction,
                    )
                )

        if not points:
            return (
                np.array([]),
                np.zeros((0, 3)),
                [],
                np.zeros((0, 3)),
            )
        types, positions, atom_ids, directions = zip(*points, strict=True)
        return (
            np.array(types),
            np.array(positions),
            list(atom_ids),
            np.array(directions),
        )


class StochasticProfile:
    """Stochastic shape/pharma noise, dropout, rotation (`features.py:926`)."""

    def __init__(
        self,
        profile_feat: InteractionProfile | BindingProfile,
        pos_std_dev: float | tuple[float, float] = 0.0,
        rotate_prob: float = 0.0,
        shape_resample: float = 0.0,
        local_pharm_dropout: float = 0.0,
        global_pharm_dropout: float = 0.0,
        global_shape_dropout: float = 0.0,
        raise_on_err: bool = False,
    ) -> None:
        self.name = profile_feat.name
        self.profile_feat = profile_feat
        self.pos_std_dev = pos_std_dev
        self.rotate_prob = rotate_prob
        self.shape_resample = shape_resample
        self.local_pharm_dropout = local_pharm_dropout
        self.global_pharm_dropout = global_pharm_dropout
        self.global_shape_dropout = global_shape_dropout
        self.raise_on_err = raise_on_err

    def __call__(self, target: Any) -> ConfProfile:
        """Extract and stochastically perturb ``ConfProfile``."""
        profile = self.profile_feat(target)
        shape_mask = profile.types == 1
        pharm_mask = profile.types >= 2  # noqa: PLR2004

        shape_pos = profile.positions[shape_mask]
        shape_directions = profile.directions[shape_mask]
        shape_mask_list = shape_mask.tolist()
        shape_atom_ids = [
            aid
            for aid, m in zip(profile.atom_ids, shape_mask_list, strict=True)
            if m
        ]

        pharm_pos = profile.positions[pharm_mask]
        pharm_types = profile.types[pharm_mask]
        pharm_directions = profile.directions[pharm_mask]
        pharm_mask_list = pharm_mask.tolist()
        pharm_atom_ids = [
            aid
            for aid, m in zip(profile.atom_ids, pharm_mask_list, strict=True)
            if m
        ]

        if self.shape_resample > 0.0 and len(shape_pos) > 0:
            resample_mask = (
                np.random.rand(len(shape_pos)) < self.shape_resample
            )
            shape_pos = np.concatenate(
                (shape_pos, shape_pos[resample_mask]), axis=0
            )
            shape_directions = np.concatenate(
                (shape_directions, shape_directions[resample_mask]), axis=0
            )
            shape_atom_ids = shape_atom_ids + [
                shape_atom_ids[i]
                for i, m in enumerate(resample_mask.tolist())
                if m
            ]

        drop_pharm = (
            self.global_pharm_dropout > 0
            and np.random.rand() < self.global_pharm_dropout
        )
        drop_shape = (
            self.global_shape_dropout > 0
            and np.random.rand() < self.global_shape_dropout
        )

        if drop_pharm and not drop_shape:
            profile_mode = 1
        elif drop_shape and not drop_pharm:
            profile_mode = 2
        else:
            profile_mode = 0

        if profile_mode == 1:
            pharm_pos = np.zeros((0, 3))
            pharm_types = np.array([])
            pharm_directions = np.zeros((0, 3))
            pharm_atom_ids = []
        elif profile_mode == 2:  # noqa: PLR2004
            shape_pos = np.zeros((0, 3))
            shape_directions = np.zeros((0, 3))
            shape_atom_ids = []

        if (
            profile_mode != 1
            and self.local_pharm_dropout > 0.0
            and len(pharm_pos) > 0
        ):
            keep_mask = (
                np.random.rand(len(pharm_pos)) >= self.local_pharm_dropout
            )
            keep_list = keep_mask.tolist()
            pharm_pos = pharm_pos[keep_mask]
            pharm_types = pharm_types[keep_mask]
            pharm_directions = pharm_directions[keep_mask]
            pharm_atom_ids = [
                aid
                for aid, m in zip(pharm_atom_ids, keep_list, strict=True)
                if m
            ]

        if isinstance(self.pos_std_dev, tuple):
            pos_noise_std = float(
                np.random.uniform(self.pos_std_dev[0], self.pos_std_dev[1])
            )
        else:
            pos_noise_std = float(self.pos_std_dev)

        shape_pos = np.random.normal(shape_pos, pos_noise_std)

        shape_types = np.ones(len(shape_pos))
        types = (
            np.concatenate((shape_types, pharm_types), axis=0)
            if len(pharm_types) > 0
            else shape_types
        )
        positions = np.concatenate((shape_pos, pharm_pos), axis=0)
        directions = (
            np.concatenate((shape_directions, pharm_directions), axis=0)
            if len(pharm_directions) > 0
            else shape_directions
        )
        atom_ids = shape_atom_ids + pharm_atom_ids

        if self.rotate_prob > 0.0:
            rotated = bool(np.random.rand() < self.rotate_prob)
            if rotated and len(positions) > 0:
                rotation = Rotation.random()
                positions = rotation.apply(positions)
                if len(directions) > 0:
                    directions = rotation.apply(directions)
        else:
            rotated = False

        return ConfProfile(
            positions,
            types,
            atom_ids,
            directions=directions,
            rotated=rotated,
            profile_mode=profile_mode,
            pos_noise_std=pos_noise_std,
        )


def mol_transform(
    molecule: EnsCondMol,
    rand_rot: bool = False,
    conf_sample: bool = True,
    profile_feat: StochasticProfile | InteractionProfile | None = None,
    feat_dropout: float = 0.0,
    shift_std: float = 0.0,
) -> EnsCondMol:
    """Conformer selection, SMARTS extraction, H strip, and CoM shift."""
    if molecule.coords is None or molecule.n_conformers == 0:
        msg = "mol_transform requires at least 1 conformer."
        raise ValueError(msg)

    mol = molecule.copy()
    if "qed" not in mol.meta or "logp" not in mol.meta:
        try:
            rd_mol = mol.to_rdkit(sanitise=True)
            mol.meta.setdefault("qed", float(QED.default(rd_mol)))
            mol.meta.setdefault("logp", float(Crippen.MolLogP(rd_mol)))
        except Exception:  # noqa: BLE001
            mol.meta.setdefault("qed", 0.0)
            mol.meta.setdefault("logp", 0.0)

    mol.meta.setdefault("standardised-mean-pairwise-rmsd", 0.0)
    mol.meta.setdefault("standardised-psa3d", 0.0)

    if conf_sample:
        c_idx = int(np.random.randint(0, mol.n_conformers))
        conf_coords = mol.get_conformer(c_idx)
    elif mol.weights is not None and len(mol.weights) == mol.n_conformers:
        top_idx = int(np.argsort(mol.weights)[::-1][0])
        conf_coords = mol.get_conformer(top_idx)
    else:
        conf_coords = mol.get_conformer(0)

    temp_mol = mol.copy_with(coords=conf_coords[np.newaxis])
    pharm = Pharmacophores(conf_idx=0, raise_on_err=False)
    pharm_types, pharm_coords, pharm_atom_ids, pharm_directions = pharm(
        temp_mol
    )

    mol = temp_mol
    rotation = Rotation.random() if rand_rot else None
    if rotation is not None:
        mol = mol.rotate(rotation)
        if len(pharm_coords) > 0:
            pharm_coords = rotation.apply(pharm_coords)
            nonzero_dirs = np.linalg.norm(pharm_directions, axis=1) > 0.5  # noqa: PLR2004
            if nonzero_dirs.any():
                pharm_directions[nonzero_dirs] = rotation.apply(
                    pharm_directions[nonzero_dirs]
                )

    mol = mol.remove_hs()
    com = mol.get_conformer(0).mean(axis=0)
    mol = mol.center_com()
    if len(pharm_coords) > 0:
        pharm_coords = pharm_coords - com

    if shift_std > 0:
        coord_shift = np.random.randn(3) * shift_std
        mol = mol.shift(coord_shift)
        if len(pharm_coords) > 0:
            pharm_coords = pharm_coords + coord_shift

    mol.meta[Pharmacophores.CACHE_KEY] = {
        "types": pharm_types,
        "coords": pharm_coords,
        "atom_ids": pharm_atom_ids,
        "directions": pharm_directions,
    }

    if profile_feat is not None:
        mol.meta["features"] = {
            "profile": profile_feat(mol),
            "standardised-mean-pairwise-rmsd": float(
                mol.meta["standardised-mean-pairwise-rmsd"]
            ),
            "standardised-psa3d": float(mol.meta["standardised-psa3d"]),
            "standardised-mean-pairwise-rmsd-mask": np.array(
                np.random.rand() > feat_dropout, dtype=np.int64
            ),
            "standardised-psa3d-mask": np.array(
                np.random.rand() > feat_dropout, dtype=np.int64
            ),
        }
    return mol


def complex_transform(
    system: EnsCondComplex,
    rand_rot: bool = True,
    profile_feat: StochasticProfile | BindingProfile | None = None,
    feat_dropout: float = 0.0,
    pocket_rotate_prob: float = 0.5,
) -> EnsCondComplex:
    """Prepare ``EnsCondComplex`` for pocket training (`scriptutil.py:264`)."""
    profile: ConfProfile | None = None
    if profile_feat is not None:
        result = profile_feat(system)
        if isinstance(result, ConfProfile):
            profile = result

    cx = system.remove_hs()
    cx, pocket_com_shift = cx.shift_to_pocket_origin()

    aug_rotation = Rotation.random() if rand_rot else None
    if aug_rotation is not None:
        cx = cx.rotate(aug_rotation)

    pocket_rotated = (
        pocket_rotate_prob > 0 and np.random.rand() < pocket_rotate_prob
    )
    if pocket_rotated:
        cx = cx.copy_with(protein=cx.protein.rotate(Rotation.random()))
    cx.protein.meta["rotated"] = int(pocket_rotated)

    if profile is not None:
        profile_positions = profile.positions + pocket_com_shift
        if aug_rotation is not None and len(profile_positions) > 0:
            profile_positions = aug_rotation.apply(profile_positions)
        profile_directions = profile.directions.copy()
        nonzero = np.linalg.norm(profile_directions, axis=1) > 0.5  # noqa: PLR2004
        if aug_rotation is not None and nonzero.any():
            profile_directions[nonzero] = aug_rotation.apply(
                profile_directions[nonzero]
            )
        profile = ConfProfile(
            positions=profile_positions,
            types=profile.types,
            atom_ids=profile.atom_ids,
            directions=profile_directions,
            rotated=profile.rotated,
            profile_mode=profile.profile_mode,
            pos_noise_std=profile.pos_noise_std,
        )
        cx.ligand.meta["features"] = {
            "profile": profile,
            "standardised-mean-pairwise-rmsd": 0.0,
            "standardised-psa3d": 0.0,
            "standardised-mean-pairwise-rmsd-mask": np.array(
                np.random.rand() > feat_dropout, dtype=np.int64
            ),
            "standardised-psa3d-mask": np.array(
                np.random.rand() > feat_dropout, dtype=np.int64
            ),
        }
    return cx


def prep_complex(
    system: EnsCondComplex,
    profile_feat: StochasticProfile | BindingProfile | None = None,
    pocket_cond: bool = False,
    pair_rmsd_cond: float | None = None,
    psa3d_cond: float | None = None,
    pair_rmsd_std: float = PAIR_RMSD_STD_DEV,
    psa3d_std: float = PSA3D_STD_DEV,
) -> EnsCondComplex:
    """Prepare ``EnsCondComplex`` for evaluation (`eval_pocket.py:48-123`)."""
    profile: ConfProfile | None = None
    if profile_feat is not None:
        result = profile_feat(system)
        if isinstance(result, ConfProfile):
            profile = result

    cx = system.remove_hs()
    if pocket_cond:
        cx, com_shift = cx.shift_to_pocket_origin()
        cx.protein.meta["rotated"] = 0
    else:
        cx, com_shift = cx.shift_to_ligand_origin()

    cx.meta["com_shift"] = com_shift

    if profile is not None:
        profile = ConfProfile(
            positions=profile.positions + com_shift,
            types=profile.types,
            atom_ids=profile.atom_ids,
            directions=profile.directions.copy(),
            rotated=profile.rotated,
            profile_mode=profile.profile_mode,
            pos_noise_std=profile.pos_noise_std,
        )

    features: dict[str, Any] = {}
    if profile is not None:
        features["profile"] = profile

    prop_conds = [
        (
            "standardised-mean-pairwise-rmsd",
            pair_rmsd_cond,
            pair_rmsd_std,
            MEAN_PAIRWISE_RMSD_MEAN,
            MEAN_PAIRWISE_RMSD_STD,
        ),
        (
            "standardised-psa3d",
            psa3d_cond,
            psa3d_std,
            PSA3D_MEAN,
            PSA3D_STD,
        ),
    ]
    for name, val, std, feat_mean, feat_std in prop_conds:
        if val is not None:
            sample = (
                max(float(np.random.normal(val, std)), 0.0)
                if std > 0.0
                else max(float(val), 0.0)
            )
            features[name] = (sample - feat_mean) / feat_std
            features[f"{name}-mask"] = np.array(1, dtype=np.int64)
        else:
            features[name] = 0.0
            features[f"{name}-mask"] = np.array(0, dtype=np.int64)

    cx.ligand.meta["features"] = features
    return cx
