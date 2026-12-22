"""Pocket encoders and biotite-1.6-compatible PDB pocket loading for CGFlow.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/models/model_residue.py``, ``src/cgflow/models/model.py``,
and ``src/cgflow/util/data/pocket.py``.
Never imports upstream ``autodock.py`` / ``AutoDockTools``.
"""

from __future__ import annotations

import copy
import tempfile
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .semla import (
    InvariantEmbedding,
    PairwiseMessages,
    SemlaLayer,
    adj_from_edges,
    aggregate_atoms_by_mean,
    convert_to_residue_format,
    get_adj_mask,
    pad_by_batch_id,
)
from .vocab import (
    NUM_ATOMS,
    NUM_BOND_TYPES,
    NUM_CHARGES,
    NUM_RESIDUES,
    RESIDUES,
    PocketBatch,
    PocketEmbedding,
    PocketTensor,
    encode_atoms,
    encode_charges,
    encode_residues,
)

STD_AA: set[str] = set(RESIDUES[:-1])


@dataclass
class PocketEncoderConfig:
    """Configuration for :class:`ResidueEncoder` and :class:`PocketEncoderV3`."""

    d_equi: int = 96
    d_inv: int = 384
    d_edge: int = 128
    n_layers: int = 4
    n_attn_heads: int = 64
    d_message: int = 128
    d_message_ff: int = 256
    fixed_equi: bool = False
    eps: float = 1e-3


class PocketEncoder(nn.Module, ABC):
    """Abstract base class for CGFlow pocket encoders."""

    d_inv: int
    d_equi: int

    def __init__(self, config: PocketEncoderConfig) -> None:
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(self, pocket: PocketBatch) -> PocketEmbedding:
        """Encode a batched pocket into equivariant and invariant features."""


class ResidueEncoder(PocketEncoder):
    """Residue-level Semla pocket encoder used by ``cgflow_crossdock.ckpt``."""

    def __init__(
        self,
        config: PocketEncoderConfig,
        n_atom_types: int = NUM_ATOMS,
        n_bond_types: int = NUM_BOND_TYPES,
        n_res_types: int = NUM_RESIDUES,
        n_charge_types: int = NUM_CHARGES,
    ) -> None:
        super().__init__(config)
        if config.fixed_equi and config.d_equi != 1:
            raise ValueError(
                f"If fixed_equi is True d_equi must be 1, got {config.d_equi}"
            )
        self.d_inv = config.d_inv
        self.d_equi = config.d_equi
        self.d_edge = config.d_edge
        self.d_message = config.d_message
        self.n_layers = config.n_layers
        self.n_attn_heads = config.n_attn_heads
        self.d_message_ff = config.d_message_ff
        self.fixed_equi = config.fixed_equi
        self.eps = config.eps

        res_emb_size = 128
        self.res_type_emb = nn.Embedding(n_res_types, res_emb_size)
        self.inv_emb = InvariantEmbedding(
            config.d_inv,
            config.d_edge,
            n_atom_types,
            n_bond_types,
            n_charge_types,
            n_extra_feats=res_emb_size,
        )
        self.bond_emb = PairwiseMessages(
            d_equi=config.d_equi,
            d_inv=config.d_inv,
            d_edge=config.d_edge,
            d_out=config.d_edge,
            d_message=config.d_message,
            d_ff=config.d_message_ff,
        )
        self.coord_emb: nn.Module = (
            nn.Linear(1, config.d_equi, bias=False)
            if not config.fixed_equi
            else nn.Identity()
        )
        layer = SemlaLayer(
            config.d_equi,
            config.d_inv,
            config.d_edge,
            config.d_message,
            config.n_attn_heads,
            config.d_message_ff,
            fixed_equi=config.fixed_equi,
            zero_com=False,
            eps=config.eps,
        )
        self.layers = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(config.n_layers)]
        )

    def forward(self, pocket: PocketBatch) -> PocketEmbedding:
        res_data = convert_to_residue_format(
            pocket.atoms,
            pocket.charges,
            pocket.residues,
            pocket.residue_ids,
            pocket.adjacency,
            pocket.coords,
            pocket.mask,
        )
        atom_types = res_data["atoms"]
        atom_charges = res_data["charges"]
        res_types = res_data["residues"]
        adjacency = res_data["adjacency"]
        coords = res_data["coords"]
        atom_mask = res_data["mask"]
        batch_ids = res_data["batch_ids"]

        # CA is atom index 1 in standard N, CA, C, O PDB residue ordering.
        c_alpha_coords = coords[:, 1, :]
        adj_mask = atom_mask.unsqueeze(-1) & atom_mask.unsqueeze(-2)

        x_equi = self.coord_emb(coords.unsqueeze(-1))
        res_emb = self.res_type_emb(res_types)
        x_inv, x_edge = self.inv_emb(
            atom_types, atom_charges, adjacency, atom_mask, res_emb
        )
        x_edge = self.bond_emb(x_equi, x_inv, x_equi, x_inv, x_edge)
        x_edge = x_edge * adj_mask.unsqueeze(-1)

        for layer in self.layers:
            x_equi, x_inv = layer(x_equi, x_inv, x_edge, atom_mask, adj_mask)

        equis_agg = aggregate_atoms_by_mean(x_equi, atom_mask)
        invs_agg = aggregate_atoms_by_mean(x_inv, atom_mask)
        equis_pad, residue_mask = pad_by_batch_id(equis_agg, batch_ids)
        invs_pad, _ = pad_by_batch_id(invs_agg, batch_ids)
        ca_pad, _ = pad_by_batch_id(c_alpha_coords, batch_ids)
        return PocketEmbedding(ca_pad, equis_pad, invs_pad, residue_mask)


class PocketEncoderV3(PocketEncoder):
    """All-atom Semla pocket encoder (alternate upstream architecture)."""

    def __init__(
        self,
        config: PocketEncoderConfig,
        n_atom_types: int = NUM_ATOMS,
        n_bond_types: int = NUM_BOND_TYPES,
        n_res_types: int = NUM_RESIDUES,
        n_charge_types: int = NUM_CHARGES,
    ) -> None:
        super().__init__(config)
        if config.fixed_equi and config.d_equi != 1:
            raise ValueError(
                f"If fixed_equi is True d_equi must be 1, got {config.d_equi}"
            )
        self.d_inv = config.d_inv
        self.d_equi = config.d_equi
        self.fixed_equi = config.fixed_equi
        self.eps = config.eps

        res_emb_size = config.d_inv
        self.res_type_emb = nn.Embedding(n_res_types, res_emb_size)
        self.inv_emb = InvariantEmbedding(
            config.d_inv,
            config.d_edge,
            n_atom_types,
            n_bond_types,
            n_charge_types,
            n_extra_feats=res_emb_size,
        )
        self.bond_emb = PairwiseMessages(
            d_equi=config.d_equi,
            d_inv=config.d_inv,
            d_edge=config.d_edge,
            d_out=config.d_edge,
            d_message=config.d_message,
            d_ff=config.d_message_ff,
        )
        self.coord_emb: nn.Module = (
            nn.Linear(1, config.d_equi, bias=False)
            if not config.fixed_equi
            else nn.Identity()
        )
        layer = SemlaLayer(
            config.d_equi,
            config.d_inv,
            config.d_edge,
            config.d_message,
            config.n_attn_heads,
            config.d_message_ff,
            fixed_equi=config.fixed_equi,
            zero_com=False,
            eps=config.eps,
        )
        self.layers = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(config.n_layers)]
        )

    def forward(self, pocket: PocketBatch) -> PocketEmbedding:
        x_equi = self.coord_emb(pocket.coords.unsqueeze(-1))
        res_emb = self.res_type_emb(pocket.residues)
        x_inv, x_edge = self.inv_emb(
            pocket.atoms, pocket.charges, pocket.adjacency, pocket.mask, res_emb
        )
        adj_mask = get_adj_mask(
            pocket.coords, node_mask=pocket.mask, self_connect=True
        )
        x_edge = self.bond_emb(x_equi, x_inv, x_equi, x_inv, x_edge)
        x_edge = x_edge * adj_mask.unsqueeze(-1)
        for layer in self.layers:
            x_equi, x_inv = layer(x_equi, x_inv, x_edge, pocket.mask, adj_mask)
        return PocketEmbedding(pocket.coords, x_equi, x_inv, pocket.mask)


def load_pocket_from_pdb(
    protein_pdb: str | Path,
    center: tuple[float, float, float] | np.ndarray,
    cutoff: float = 15.0,
    extract: bool = True,
) -> tuple[PocketTensor, np.ndarray]:
    """Load a protein pocket from PDB into a centered :class:`PocketTensor`.

    Uses ``Bio.PDB`` (15 A CA cutoff, standard AA, complete N/CA/C/O, heavy
    atoms) and ``biotite`` (tested on ``biotite 1.6.0``) for intra/inter-
    residue bond inference. Returns ``(pocket_tensor_centered, center_f32)``.
    """
    import biotite.structure as struc  # noqa: PLC0415
    import biotite.structure.io.pdb as b_pdb  # noqa: PLC0415
    from Bio.PDB import PDBIO, PDBParser, Select  # noqa: PLC0415
    from Bio.PDB.PDBExceptions import PDBConstructionWarning  # noqa: PLC0415

    center_arr = np.asarray(center, dtype=np.float32)

    class _PocketSelect(Select):
        def __init__(self) -> None:
            super().__init__()
            self.seen: dict[tuple[str, tuple], set[str]] = {}

        def accept_residue(self, residue: object) -> int:
            if residue.get_resname() not in STD_AA:  # type: ignore[attr-defined]
                return 0
            names = {a.get_name() for a in residue}  # type: ignore[attr-defined]
            if not {"N", "CA", "C", "O"}.issubset(names):
                return 0
            if not extract:
                return 1
            ca = np.asarray(residue["CA"].coord, dtype=np.float64)  # type: ignore[index]
            return int(np.linalg.norm(ca - center_arr) < cutoff)

        def accept_atom(self, atom: object) -> int:
            elem = (atom.element or "").strip().upper()  # type: ignore[attr-defined]
            if elem == "H" or atom.get_name().startswith("H"):  # type: ignore[attr-defined]
                return 0
            res = atom.get_parent()  # type: ignore[attr-defined]
            rid = (res.get_parent().get_id(), res.get_id())
            seen = self.seen.setdefault(rid, set())
            aname = atom.get_name()  # type: ignore[attr-defined]
            if aname in seen:
                return 0
            seen.add(aname)
            return 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PDBConstructionWarning)
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("prot", str(protein_pdb))
        io = PDBIO()
        io.set_structure(structure)
        with tempfile.NamedTemporaryFile(suffix=".pdb") as tmp:
            io.save(tmp.name, _PocketSelect())
            pfile = b_pdb.PDBFile.read(tmp.name)
            aa = pfile.get_structure(model=1, extra_fields=["charge"])

    aa = aa[aa.element != "H"]
    if len(aa) == 0:
        raise ValueError(f"Empty pocket extracted from {protein_pdb}")

    chain_res = list(
        zip(aa.chain_id.tolist(), aa.res_id.tolist(), strict=True)
    )
    unique_cr = sorted(set(chain_res))
    id_map = {cr: idx for idx, cr in enumerate(unique_cr)}
    res_ids = torch.tensor(
        [id_map[cr] for cr in chain_res], dtype=torch.int64
    )

    bond_list = struc.connect_via_residue_names(aa, inter_residue=True)
    raw_bonds = bond_list.as_array()
    aromatic_start = int(struc.BondType.AROMATIC_SINGLE)
    if len(raw_bonds) > 0:
        edge_idx = torch.as_tensor(raw_bonds[:, :2], dtype=torch.int64)
        bt = torch.as_tensor(raw_bonds[:, 2], dtype=torch.int64)
        bt[bt == 0] = 1
        bt[bt >= aromatic_start] = 4
        bt = bt.clamp(1, 4)
        adj = adj_from_edges(edge_idx, bt, len(aa), symmetric=True)
    else:
        adj = torch.zeros((len(aa), len(aa)), dtype=torch.int64)

    coords = torch.as_tensor(
        np.asarray(aa.coord, dtype=np.float32) - center_arr[None, :],
        dtype=torch.float32,
    )
    atoms = encode_atoms([str(e).strip() for e in aa.element.tolist()])
    raw_fc = (
        np.asarray(aa.charge, dtype=np.int64)
        if "charge" in aa.get_annotation_categories()
        else np.zeros(len(aa), dtype=np.int64)
    )
    charges = encode_charges(np.clip(raw_fc, -3, 3).tolist())
    residues = encode_residues([str(r).strip() for r in aa.res_name.tolist()])

    return PocketTensor(
        atoms=atoms,
        charges=charges,
        residues=residues,
        residue_ids=res_ids,
        adjacency=adj,
        coords=coords,
    ), center_arr
