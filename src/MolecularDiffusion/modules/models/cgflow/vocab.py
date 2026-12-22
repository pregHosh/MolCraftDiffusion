"""CGFlow vocabulary constants and batched tensor dataclasses.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/util/data/vocab.py`` and ``src/cgflow/util/dataclasses.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Generic, TypeVar

import torch
from rdkit import Chem

ATOMS: tuple[str, ...] = (
    "B",
    "C",
    "N",
    "O",
    "F",
    "P",
    "S",
    "Cl",
    "Br",
    "I",
    "X",
)
ATOM_VOCAB: dict[str, int] = {v: i for i, v in enumerate(ATOMS)}
NUM_ATOMS: int = len(ATOMS)

BOND_TYPES: dict[int, Chem.BondType] = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}
BOND_VOCAB: dict[Chem.BondType, int] = {v: i for i, v in BOND_TYPES.items()}
NUM_BOND_TYPES: int = len(BOND_TYPES) + 1  # 0: unconnected

# Non-contiguous formal-charge lookup matching upstream vocab.py:24-26.
CHARGES: tuple[int, ...] = (0, 1, 2, 3, -1, -2, -3)
CHARGE_VOCAB: dict[int, int] = {v: i for i, v in enumerate(CHARGES)}
NUM_CHARGES: int = len(CHARGES)

RESIDUES: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
)
RESIDUE_VOCAB: dict[str, int] = {v: i for i, v in enumerate(RESIDUES)}
NUM_RESIDUES: int = len(RESIDUES)


def encode_atoms(
    atoms: Sequence[str],
    dtype: torch.dtype = torch.int64,
    allow_unk: bool = True,
) -> torch.Tensor:
    """Encode atom symbols to CGFlow 11-class vocabulary indices."""
    unk_idx = NUM_ATOMS - 1
    if allow_unk:
        return torch.tensor(
            [ATOM_VOCAB.get(v, unk_idx) for v in atoms], dtype=dtype
        )
    return torch.tensor([ATOM_VOCAB[v] for v in atoms], dtype=dtype)


def decode_atoms(tensor: torch.Tensor) -> list[str]:
    """Decode CGFlow atom vocabulary indices back to element symbols."""
    return [ATOMS[int(i)] for i in tensor.tolist()]


def encode_bond_types(
    bond_types: Sequence[Chem.BondType],
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Encode RDKit bond types to canonical graph3d classes (1..4)."""
    return torch.tensor([BOND_VOCAB[v] for v in bond_types], dtype=dtype)


def decode_bond_types(tensor: torch.Tensor) -> list[Chem.BondType]:
    """Decode canonical graph3d bond classes (1..4) to RDKit BondType."""
    return [BOND_TYPES[int(i)] for i in tensor.tolist()]


def encode_charges(
    charges: Sequence[int],
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Encode raw signed formal charges (-3..+3) to CGFlow 7-class indices."""
    return torch.tensor(
        [CHARGE_VOCAB.get(int(v), 0) for v in charges], dtype=dtype
    )


def decode_charges(tensor: torch.Tensor) -> list[int]:
    """Decode CGFlow 7-class charge indices back to raw signed integers."""
    return [CHARGES[int(i)] for i in tensor.tolist()]


def encode_residues(
    residues: Sequence[str],
    dtype: torch.dtype = torch.int64,
    allow_unk: bool = True,
) -> torch.Tensor:
    """Encode 3-letter amino-acid names to CGFlow 21-class indices."""
    if allow_unk:
        # Match upstream vocab.py:94 (unk_idx = 0).
        return torch.tensor(
            [RESIDUE_VOCAB.get(v, 0) for v in residues], dtype=dtype
        )
    return torch.tensor([RESIDUE_VOCAB[v] for v in residues], dtype=dtype)


_TensorType = TypeVar("_TensorType", bound="BaseTensor")


@dataclass
class BaseTensor(ABC):
    """Shallow-copyable container of co-located PyTorch tensors."""

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def to(self, device: str | torch.device) -> BaseTensor:
        return self.__class__(
            **{k: v.to(device) for k, v in self.to_dict().items()}
        )

    def __len__(self) -> int:
        return self.length

    @property
    @abstractmethod
    def length(self) -> int:
        """Sequence length along the atom axis."""

    @property
    def device(self) -> torch.device:
        return next(iter(self.to_dict().values())).device

    def copy_with(self, **kwargs: torch.Tensor) -> BaseTensor:
        attrs = self.to_dict()
        attrs.update(kwargs)
        return self.__class__(**attrs)


@dataclass
class BatchTensor(BaseTensor, Generic[_TensorType], ABC):
    """Padded batch of :class:`BaseTensor` instances."""

    @property
    @abstractmethod
    def batch_size(self) -> int:
        """Number of items in the batch."""

    @staticmethod
    def get_stacked_length(
        tensors: Sequence[_TensorType], max_length: int | None = None
    ) -> int:
        length = max(len(t) for t in tensors)
        if max_length is not None:
            length = min(length, max_length)
        return length


@dataclass
class LigandTensor(BaseTensor):
    """Single ligand graph with 3D coordinates and dense adjacency."""

    atoms: torch.Tensor  # [L]
    charges: torch.Tensor  # [L]
    attachments: torch.Tensor  # [L] bool
    adjacency: torch.Tensor  # [L, L]
    coords: torch.Tensor  # [L, 3]

    @property
    def length(self) -> int:
        return int(self.atoms.shape[0])


@dataclass
class PocketTensor(BaseTensor):
    """Single protein pocket graph with residue ids and dense adjacency."""

    atoms: torch.Tensor  # [L]
    charges: torch.Tensor  # [L]
    residues: torch.Tensor  # [L]
    residue_ids: torch.Tensor  # [L]
    adjacency: torch.Tensor  # [L, L]
    coords: torch.Tensor  # [L, 3]

    @property
    def length(self) -> int:
        return int(self.atoms.shape[0])


@dataclass
class ConditionTensor(BaseTensor):
    """Per-atom time condition ``(t, rel_t, gen_t)`` and self-conditioning."""

    time_cond: torch.Tensor  # [L, 3]
    self_cond: torch.Tensor  # [L, 3]

    @property
    def length(self) -> int:
        return int(self.self_cond.shape[0])


@dataclass
class LigandBatch(BatchTensor[LigandTensor]):
    """Batched padded ligand tensors."""

    atoms: torch.Tensor  # [B, L]
    charges: torch.Tensor  # [B, L]
    attachments: torch.Tensor  # [B, L] bool
    adjacency: torch.Tensor  # [B, L, L]
    coords: torch.Tensor  # [B, L, 3]
    mask: torch.Tensor  # [B, L] bool

    @property
    def batch_size(self) -> int:
        return int(self.atoms.shape[0])

    @property
    def length(self) -> int:
        return int(self.atoms.shape[1])

    def __getitem__(self, index: int) -> LigandTensor:
        n = int(self.mask[index].sum().item())
        return LigandTensor(
            atoms=self.atoms[index, :n],
            charges=self.charges[index, :n],
            attachments=self.attachments[index, :n],
            adjacency=self.adjacency[index, :n, :n],
            coords=self.coords[index, :n],
        )

    @classmethod
    def from_tensors(
        cls, tensors: Sequence[LigandTensor], max_length: int | None = None
    ) -> LigandBatch:
        bsz = len(tensors)
        max_len = cls.get_stacked_length(tensors, max_length)
        base = tensors[0]
        dev = base.device
        atoms = torch.zeros((bsz, max_len), dtype=base.atoms.dtype, device=dev)
        charges = torch.zeros(
            (bsz, max_len), dtype=base.charges.dtype, device=dev
        )
        attachments = torch.zeros(
            (bsz, max_len), dtype=torch.bool, device=dev
        )
        adjacency = torch.zeros(
            (bsz, max_len, max_len), dtype=base.adjacency.dtype, device=dev
        )
        coords = torch.zeros(
            (bsz, max_len, 3), dtype=base.coords.dtype, device=dev
        )
        mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=dev)
        for i, t in enumerate(tensors):
            n = len(t)
            atoms[i, :n] = t.atoms
            charges[i, :n] = t.charges
            attachments[i, :n] = t.attachments.bool()
            adjacency[i, :n, :n] = t.adjacency
            coords[i, :n] = t.coords
            mask[i, :n] = True
        return cls(atoms, charges, attachments, adjacency, coords, mask)

    def to_tensors(self) -> list[LigandTensor]:
        return [self[i] for i in range(self.batch_size)]


@dataclass
class PocketBatch(BatchTensor[PocketTensor]):
    """Batched padded pocket tensors."""

    atoms: torch.Tensor  # [B, L]
    charges: torch.Tensor  # [B, L]
    residues: torch.Tensor  # [B, L]
    residue_ids: torch.Tensor  # [B, L]
    adjacency: torch.Tensor  # [B, L, L]
    coords: torch.Tensor  # [B, L, 3]
    mask: torch.Tensor  # [B, L] bool

    @property
    def batch_size(self) -> int:
        return int(self.atoms.shape[0])

    @property
    def length(self) -> int:
        return int(self.atoms.shape[1])

    def __getitem__(self, index: int) -> PocketTensor:
        n = int(self.mask[index].sum().item())
        return PocketTensor(
            atoms=self.atoms[index, :n],
            charges=self.charges[index, :n],
            residues=self.residues[index, :n],
            residue_ids=self.residue_ids[index, :n],
            adjacency=self.adjacency[index, :n, :n],
            coords=self.coords[index, :n],
        )

    @classmethod
    def from_tensors(
        cls, tensors: Sequence[PocketTensor], max_length: int | None = None
    ) -> PocketBatch:
        bsz = len(tensors)
        max_len = cls.get_stacked_length(tensors, max_length)
        base = tensors[0]
        dev = base.device
        atoms = torch.zeros((bsz, max_len), dtype=base.atoms.dtype, device=dev)
        charges = torch.zeros(
            (bsz, max_len), dtype=base.charges.dtype, device=dev
        )
        residues = torch.zeros(
            (bsz, max_len), dtype=base.residues.dtype, device=dev
        )
        residue_ids = torch.zeros(
            (bsz, max_len), dtype=base.residue_ids.dtype, device=dev
        )
        adjacency = torch.zeros(
            (bsz, max_len, max_len), dtype=base.adjacency.dtype, device=dev
        )
        coords = torch.zeros(
            (bsz, max_len, 3), dtype=base.coords.dtype, device=dev
        )
        mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=dev)
        for i, t in enumerate(tensors):
            n = len(t)
            atoms[i, :n] = t.atoms
            charges[i, :n] = t.charges
            residues[i, :n] = t.residues
            residue_ids[i, :n] = t.residue_ids
            adjacency[i, :n, :n] = t.adjacency
            coords[i, :n] = t.coords
            mask[i, :n] = True
        return cls(
            atoms, charges, residues, residue_ids, adjacency, coords, mask
        )

    def to_tensors(self) -> list[PocketTensor]:
        return [self[i] for i in range(self.batch_size)]


@dataclass
class ConditionBatch(BatchTensor[ConditionTensor]):
    """Batched time and self-conditioning tensors."""

    time_cond: torch.Tensor  # [B, L, 3]
    self_cond: torch.Tensor  # [B, L, 3]
    mask: torch.Tensor  # [B, L] bool

    @property
    def batch_size(self) -> int:
        return int(self.self_cond.shape[0])

    @property
    def length(self) -> int:
        return int(self.self_cond.shape[1])


@dataclass
class CGFlowEmbedding:
    """Encoded equivariant and invariant features for pocket or ligand."""

    coords: torch.Tensor  # [B, N, 3]
    equi: torch.Tensor  # [B, N, 3, d_equi]
    inv: torch.Tensor  # [B, N, d_inv]
    mask: torch.Tensor  # [B, N]

    def expand_batch(self, batch_size: int) -> CGFlowEmbedding:
        """Broadcast a single-item embedding to ``batch_size`` along dim 0."""
        return self.__class__(
            coords=self.coords.expand(batch_size, -1, -1),
            equi=self.equi.expand(batch_size, -1, -1, -1),
            inv=self.inv.expand(batch_size, -1, -1),
            mask=self.mask.expand(batch_size, -1),
        )


@dataclass
class PocketEmbedding(CGFlowEmbedding):
    """Encoded pocket representation returned by a :class:`PocketEncoder`."""


@dataclass
class LigandEmbedding(CGFlowEmbedding):
    """Encoded ligand representation."""
