"""Graph tensor utilities and RDKit molecule builder for EnsCond.

Ported from upstream ``enscondflow/util/functional.py``,
``enscondflow/util/rdkit/convert.py``, and ``enscondflow/eval/builder.py``
(MIT, commit ``5d557afd61875182d30e4cdfb121951ad7c0fd1c``), without
``more_itertools`` and with worker counts capped at ``OMP_NUM_THREADS`` (<= 4).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Callable

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from MolecularDiffusion.modules.models.enscond.vocab import (
     MASK_TOKEN,
    PAD_TOKEN,
    PT,
    AtomVocab,
    BondVocab,
)


def pad_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Zero-pad variable-length tensors along dim 0 into ``[B, L, *]``."""
    if not tensors:
        return torch.zeros((0, 0, 3), dtype=torch.long)
    return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)


def pad_arrays(arrays: list[np.ndarray]) -> np.ndarray:
    """Zero-pad a list of variable-length numpy arrays into ``[B, L, *]``."""
    if len(arrays) == 0:
        return np.array([])
    max_len = max(arr.shape[0] for arr in arrays)
    batch_shape = (len(arrays), max_len, *arrays[0].shape[1:])
    padded = np.zeros(batch_shape, dtype=arrays[0].dtype)
    for idx, arr in enumerate(arrays):
        padded[idx, : arr.shape[0]] = arr
    return padded


def one_hot_encode_tensor(
    indices: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    """One-hot encode integer ``indices`` into ``[*, vocab_size]``."""
    one_hot_shape = (*indices.shape, vocab_size)
    one_hots = torch.zeros(
        one_hot_shape, dtype=indices.dtype, device=indices.device
    )
    one_hots.scatter_(-1, indices.long().unsqueeze(-1), 1)
    return one_hots


def cleanup_bonds(
    indices: torch.Tensor, types: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize ``(indices [E, 2], types [E])`` to upper-triangular."""
    if indices.ndim != 2 or types.ndim != 1 or indices.size(1) != 2:  # noqa: PLR2004
        msg = "Expected indices [E, 2] and types [E]."
        raise ValueError(msg)
    if indices.size(0) != types.size(0):
        msg = "Lengths of indices and type bond tensors must be equal."
        raise ValueError(msg)

    edge_mask = types.nonzero().squeeze(-1)
    indices = indices[edge_mask, :]
    types = types[edge_mask]
    if len(indices) == 0:
        return indices, types

    from_indices = indices[:, 0].clone()
    to_indices = indices[:, 1].clone()
    swap_mask = from_indices > to_indices
    tmp = from_indices.clone()
    from_indices[swap_mask] = to_indices[swap_mask]
    to_indices[swap_mask] = tmp[swap_mask]

    bonds = torch.stack((from_indices, to_indices, types)).T
    unique_bonds = bonds.unique(dim=0, sorted=True)
    unique_bond_idxs = unique_bonds[:, :2].unique_consecutive(dim=0)
    if unique_bonds.size(0) != unique_bond_idxs.size(0):
        msg = (
            "Found at least one pair of atoms connected with multiple "
            "distinct bond types."
        )
        raise ValueError(msg)

    bond_indices = unique_bonds[:, :2]
    bond_types = unique_bonds[:, 2]
    if not bool((bond_indices[:, 0] <= bond_indices[:, 1]).all().item()):
        msg = "Bond indices failed upper-triangular check after cleanup."
        raise RuntimeError(msg)
    return bond_indices, bond_types


def adj_from_node_mask(
    node_mask: torch.Tensor, self_connect: bool = False
) -> torch.Tensor:
    """Build binary ``[B, N, N]`` pair mask from ``node_mask [B, N]``."""
    num_nodes = node_mask.size(1)
    mask = node_mask.float()
    adjacency = (mask.unsqueeze(2) * mask.unsqueeze(1)).long()
    diag = (
        node_mask.long()
        if self_connect
        else torch.zeros_like(node_mask, dtype=torch.long)
    )
    node_idxs = torch.arange(num_nodes, device=node_mask.device)
    adjacency[:, node_idxs, node_idxs] = diag
    return adjacency


def bonds_from_adj(
    adj_matrix: torch.Tensor, upper_tri: bool = True
) -> torch.Tensor:
    """Extract ``[E, 3]`` or ``[B, E, 3]`` upper-triangular non-zero bonds."""
    batched = True
    if adj_matrix.ndim == 2:  # noqa: PLR2004
        adj_matrix = adj_matrix.unsqueeze(0)
        batched = False
    if upper_tri:
        adj_matrix = torch.triu(adj_matrix, diagonal=1)

    bonds: list[torch.Tensor] = []
    for adj in list(adj_matrix):
        bond_indices = adj.nonzero()
        bond_types = adj[bond_indices[:, 0], bond_indices[:, 1]]
        bond_list = torch.cat(
            (bond_indices, bond_types.unsqueeze(-1)), dim=-1
        )
        bonds.append(bond_list)

    padded = pad_tensors(bonds)
    if not batched:
        padded = padded.squeeze(0)
    return padded


def adj_from_edges(
    edge_indices: torch.Tensor,
    edge_types: torch.Tensor,
    n_nodes: int,
    symmetric: bool = False,
) -> torch.Tensor:
    """Materialize dense ``[n_nodes, n_nodes]`` adjacency from sparse edges."""
    if (
        edge_indices.ndim != 2  # noqa: PLR2004
        or edge_types.ndim != 1
        or edge_indices.shape[0] != edge_types.shape[0]
        or edge_indices.size(1) != 2  # noqa: PLR2004
    ):
        msg = "Expected edge_indices [E, 2] and edge_types [E]."
        raise ValueError(msg)

    adj = torch.zeros(
        (n_nodes, n_nodes),
        device=edge_indices.device,
        dtype=edge_types.dtype,
    )
    if edge_indices.numel() == 0:
        return adj
    if not symmetric:
        adj[edge_indices[:, 0], edge_indices[:, 1]] = edge_types
        return adj

    if not bool((edge_indices[:, 0] <= edge_indices[:, 1]).all().item()):
        edge_indices, edge_types = cleanup_bonds(edge_indices, edge_types)
    if edge_indices.numel() == 0:
        return adj

    from_indices = edge_indices[:, 0]
    to_indices = edge_indices[:, 1]
    adj[from_indices, to_indices] = edge_types
    adj[to_indices, from_indices] = edge_types
    return adj


def mol_is_valid(
    mol: Chem.rdchem.Mol | None,
    with_hs: bool = True,
    connected: bool = True,
) -> bool:
    """Return True if ``mol`` sanitizes and (optionally) has 1 fragment."""
    if mol is None:
        return False
    mol_copy = Chem.Mol(mol)
    if not with_hs:
        mol_copy = Chem.RemoveAllHs(mol_copy)
    try:
        AllChem.SanitizeMol(mol_copy)
    except Exception:  # noqa: BLE001
        return False
    n_frags = len(AllChem.GetMolFrags(mol_copy))
    return not (connected and n_frags != 1)


def smiles_from_mol(
    mol: Chem.rdchem.Mol | None,
    canonical: bool = True,
    explicit_hs: bool = False,
) -> str | None:
    """Return SMILES string for ``mol`` or ``None`` on failure."""
    if mol is None:
        return None
    if explicit_hs:
        mol = Chem.AddHs(mol)
    try:
        return str(Chem.MolToSmiles(mol, canonical=canonical))
    except Exception:  # noqa: BLE001
        return None


def mol_from_smiles(
    smiles: str | None,
    preserve_hs: bool = True,
    embed_hs: bool = False,
) -> Chem.rdchem.Mol | None:
    """Parse ``smiles`` into an RDKit ``Mol`` or ``None``."""
    if smiles is None:
        return None
    smi_params = Chem.SmilesParserParams()
    if preserve_hs:
        smi_params.removeHs = False
    try:
        mol = Chem.MolFromSmiles(smiles, smi_params)
        return Chem.AddHs(mol) if (mol is not None and embed_hs) else mol
    except Exception:  # noqa: BLE001
        return None


def mol_from_atoms(
    atomics: np.ndarray,
    bonds: np.ndarray | None,
    coords: np.ndarray | None = None,
    charges: np.ndarray | None = None,
    sanitise: bool = True,
) -> Chem.rdchem.Mol | None:
    """Build an RDKit ``Mol`` from atomic numbers, 10-class bonds, coords."""
    if atomics.ndim != 1:
        msg = f"atomics must be 1D, got shape {atomics.shape}"
        raise RuntimeError(msg)
    if atomics.shape[0] == 0:
        return None

    bonds_arr = (
        np.zeros((0, 3), dtype=np.int32)
        if bonds is None
        else np.asarray(bonds, dtype=np.int32).reshape(-1, 3)
    )

    coords_3d: np.ndarray | None = None
    if coords is not None:
        if coords.ndim == 2:  # noqa: PLR2004
            if coords.shape != (atomics.shape[0], 3):
                msg = (
                    f"Expected coords ({atomics.shape[0]}, 3), "
                    f"got {coords.shape}"
                )
                raise ValueError(msg)
            coords_3d = np.expand_dims(coords, axis=0)
        elif coords.ndim == 3:  # noqa: PLR2004
            if coords.shape[1] != atomics.shape[0] or coords.shape[2] != 3:  # noqa: PLR2004
                msg = "Coords and atomics must have matching atom count."
                raise ValueError(msg)
            coords_3d = coords
        else:
            msg = (
                "Coords must have shape [n_confs, n_atoms, 3] "
                "or [n_atoms, 3]."
            )
            raise ValueError(msg)

    charges_list = (
        charges.astype(int).tolist()
        if charges is not None
        else [0] * int(atomics.shape[0])
    )

    rw = Chem.RWMol()
    try:
        for idx, atomic in enumerate(atomics.astype(int).tolist()):
            atom = Chem.Atom(int(atomic))
            atom.SetFormalCharge(int(charges_list[idx]))
            rw.AddAtom(atom)

        for start, end, bond_index in bonds_arr.tolist():
            if start == end:
                continue
            bond_type = BondVocab.get_bond_type(int(bond_index))
            is_arom = BondVocab.get_is_aromatic(int(bond_index))
            stereo = BondVocab.get_stereo(int(bond_index))
            if not isinstance(bond_type, Chem.BondType):
                continue
            b_idx = rw.AddBond(int(start), int(end), bond_type)
            rd_bond = rw.GetBondWithIdx(b_idx - 1)
            rd_bond.SetIsAromatic(is_arom)
            rd_bond.SetStereo(stereo)

        mol = rw.GetMol()
    except Exception:  # noqa: BLE001
        return None

    if coords_3d is not None:
        for conf_coords in list(coords_3d):
            conf = Chem.Conformer(int(conf_coords.shape[0]))
            for idx, coord in enumerate(conf_coords.tolist()):
                conf.SetAtomPosition(idx, tuple(float(v) for v in coord))
            mol.AddConformer(conf, assignId=True)
        try:
            Chem.AssignStereochemistryFrom3D(mol)
        except Exception:  # noqa: BLE001
            pass

    if sanitise:
        RDLogger.DisableLog("rdApp.*")
        try:
            Chem.SanitizeMol(mol)
        except Exception:  # noqa: BLE001
            return None
    return mol


class MolBuilder:
    """Decode ``EnsCond`` tensor predictions into RDKit ``Mol`` objects."""

    @staticmethod
    def mols_from_smiles(
        smiles: list[str],
        preserve_hs: bool = False,
        n_workers: int | None = None,
        batch_size: int = 1000,
    ) -> list[Chem.rdchem.Mol | None]:
        """Parse a batch of SMILES strings into RDKit molecules."""
        return MolBuilder._batched_proc(
            mol_from_smiles,
            smiles,
            n_workers=n_workers,
            batch_size=batch_size,
            preserve_hs=preserve_hs,
        )

    @staticmethod
    def mols_from_tensors(
        atom_dists: torch.Tensor,
        bond_dists: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sanitise: bool = True,
        n_workers: int | None = None,
        batch_size: int = 100,
    ) -> list[Chem.rdchem.Mol | None]:
        """Convert batched ``(atomics, bonds, coords, mask)`` to RDKit mols."""
        extracted = MolBuilder._separate_batch(
            atom_dists, bond_dists=bond_dists, coords=coords, mask=mask
        )
        return MolBuilder._batched_proc(
            MolBuilder._parse_mol,
            extracted,
            n_workers=n_workers,
            batch_size=batch_size,
            sanitise=sanitise,
        )

    @staticmethod
    def _separate_batch(
        atom_dists: torch.Tensor,
        bond_dists: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> list[
        tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
    ]:
        atom_cpu = atom_dists.detach().cpu()
        bond_cpu = (
            bond_dists.detach().cpu() if bond_dists is not None else None
        )
        coord_cpu = coords.detach().cpu() if coords is not None else None
        mask_cpu = mask.detach().cpu() if mask is not None else None

        items = []
        for idx in range(atom_cpu.size(0)):
            items.append(
                (
                    atom_cpu[idx],
                    bond_cpu[idx] if bond_cpu is not None else None,
                    coord_cpu[idx] if coord_cpu is not None else None,
                    mask_cpu[idx] if mask_cpu is not None else None,
                )
            )
        return items

    @staticmethod
    def _parse_mol(
        mol_info: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
        sanitise: bool = True,
    ) -> Chem.rdchem.Mol | None:
        atom_dists, bond_dists, coords, mask = mol_info
        tokens, bool_mask = MolBuilder._extract_tokens(atom_dists, mask=mask)
        if not tokens:
            return None

        splits = [
            token.split("_") if "_" in token else (token, "0")
            for token in tokens
        ]
        coords_np: np.ndarray | None = None
        if coords is not None:
            coords_np = coords[bool_mask].float().numpy()
            if coords_np.ndim == 3:  # noqa: PLR2004
                coords_np = coords_np.transpose(1, 0, 2)

        try:
            atoms, raw_charges = tuple(zip(*splits, strict=True))
            atomics = np.array(
                [PT.atomic_from_symbol(atom) for atom in atoms], dtype=np.int64
            )
            charges = np.array(
                [int(charge) for charge in raw_charges], dtype=np.int64
            )
        except Exception:  # noqa: BLE001
            return None

        bonds_np: np.ndarray | None = None
        if bond_dists is not None:
            bond_types = (
                torch.argmax(bond_dists, dim=-1)
                if bond_dists.ndim == 3  # noqa: PLR2004
                else bond_dists
            )
            bond_types = bond_types[bool_mask, :][:, bool_mask]
            bonds_np = bonds_from_adj(bond_types).long().numpy()

        return mol_from_atoms(
            atomics,
            bonds_np,
            coords=coords_np,
            charges=charges,
            sanitise=sanitise,
        )

    @staticmethod
    def _extract_tokens(
        atoms: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[list[str], torch.Tensor]:
        vocab_indices = (
            torch.argmax(atoms, dim=-1) if atoms.ndim == 2 else atoms  # noqa: PLR2004
        )
        pad_index = AtomVocab.get_index(PAD_TOKEN)
        mask_index = AtomVocab.get_index(MASK_TOKEN)

        bool_mask = (vocab_indices != pad_index) & (
            vocab_indices != mask_index
        )
        if mask is not None:
            bool_mask = (mask == 1) & bool_mask

        indices_list = vocab_indices[bool_mask].tolist()
        tokens = AtomVocab.tokens_from_indices(indices_list)
        return tokens, bool_mask

    @staticmethod
    def _batched_proc(
        proc_fn: Callable[..., Any],
        items: list[Any],
        n_workers: int | None,
        batch_size: int,
        *args: Any,
        **kwargs: Any,
    ) -> list[Any]:
        RDLogger.DisableLog("rdApp.*")
        if n_workers in (None, 0):
            return [
                proc_fn(item, *args, **kwargs)
                for item in items
                if item is not None
            ]

        omp_cap = min(4, max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
        capped_workers = min(int(n_workers), omp_cap)
        if capped_workers <= 1:
            return [
                proc_fn(item, *args, **kwargs)
                for item in items
                if item is not None
            ]

        step = max(1, int(batch_size))
        groups = [items[i : i + step] for i in range(0, len(items), step)]
        batch_fn = partial(
            MolBuilder._batched_proc_fn, proc_fn, *args, **kwargs
        )
        with ProcessPoolExecutor(max_workers=capped_workers) as executor:
            futures = [executor.submit(batch_fn, grp) for grp in groups]
            return [item for fut in futures for item in fut.result()]

    @staticmethod
    def _batched_proc_fn(
        proc_fn: Callable[..., Any],
        group: list[Any],
        *args: Any,
        **kwargs: Any,
    ) -> list[Any]:
        RDLogger.DisableLog("rdApp.*")
        return [
            proc_fn(item, *args, **kwargs)
            for item in group
            if item is not None
        ]
