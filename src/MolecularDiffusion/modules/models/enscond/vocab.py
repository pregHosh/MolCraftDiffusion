"""Atom, bond, and element vocabularies for EnsCond.

Ported from upstream ``enscondflow/repr/vocab.py``, ``repr/util.py``,
``repr/bonds.py``, and ``util/rdkit/pt.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``), adapted to Python 3.11 generics
and MolCraftDiffusion's canonical 5-class ``graph3d`` bond contract.
"""

from __future__ import annotations

import pickle
import threading
from collections.abc import Iterator, Mapping
from typing import Generic, TypeVar

from rdkit import Chem

T = TypeVar("T")

PAD_TOKEN = "PAD"
MASK_TOKEN = "MASK"
LIGAND_RES_TOKEN = "LIG"
PICKLE_PROTOCOL = 4

# Upstream `enscondflow/repr/util.py:83-120`: exact 36 charged-atom tokens
# (`AtomVocab` indices 1..36; 0="PAD", 37="MASK"). Order is fixed by weights.
CHARGED_ATOM_TYPES: list[str] = [
    "Br_1",
    "S_1",
    "S_0",
    "F_-1",
    "O_0",
    "I_0",
    "Bi_2",
    "N_1",
    "F_0",
    "O_-1",
    "C_1",
    "C_-1",
    "Bi_0",
    "P_0",
    "H_0",
    "Cl_1",
    "Cl_0",
    "Br_0",
    "Cl_-1",
    "S_2",
    "I_1",
    "B_-1",
    "N_0",
    "N_-1",
    "Si_0",
    "P_-1",
    "B_0",
    "N_-2",
    "H_1",
    "I_2",
    "P_1",
    "O_1",
    "C_0",
    "Si_1",
    "S_-1",
    "S_3",
]

# Heavy-atom element decode vocabulary (`sample()` one-hot channels, len == 12)
HEAVY_ATOM_VOCAB: list[str] = [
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
]

FULL_ATOM_VOCAB: list[str] = ["H", *HEAVY_ATOM_VOCAB]

SUPPORTED_STEREO: tuple[Chem.BondStereo, ...] = (
    Chem.BondStereo.STEREONONE,
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOZ,
)

# Reverse map from 10-class `BondVocab` index -> Kekule integer bond order
# (`0=none, 1=SINGLE, 2=DOUBLE, 3=TRIPLE`). Never maps 4/5/6 to 4=AROMATIC so
# H-stripped `build_rdkit_mol` can always Kekulize pyrrole/indole/purine rings.
ENSCOND_BOND_TO_KEKULE: dict[int, int] = {
    0: 0,  # 0_F (no bond)
    1: 1,  # 1_F
    2: 2,  # 2_F
    3: 3,  # 3_F
    4: 1,  # 1_T (kekulized single aromatic)
    5: 2,  # 2_T (kekulized double aromatic)
    6: 3,  # 3_T (kekulized triple aromatic)
    7: 2,  # 2_F_E
    8: 2,  # 2_F_Z
    9: 0,  # -1_F (MASK)
}


class _PeriodicTable:
    """Thread-safe wrapper around RDKit's periodic table."""

    def __init__(self) -> None:
        self._table = Chem.GetPeriodicTable()
        self._lock = threading.Lock()

    def atomic_from_symbol(self, symbol: str) -> int:
        """Return atomic number Z for an element symbol."""
        with self._lock:
            norm = symbol.upper() if len(symbol) == 1 else symbol
            return int(self._table.GetAtomicNumber(norm))

    def symbol_from_atomic(self, atomic_num: int) -> str:
        """Return element symbol for atomic number Z."""
        with self._lock:
            return str(self._table.GetElementSymbol(int(atomic_num)))

    def valence(self, atom: str | int) -> int:
        """Return RDKit default valence for element symbol or atomic number."""
        with self._lock:
            return int(self._table.GetDefaultValence(atom))


PT = _PeriodicTable()


class Vocabulary(Mapping[T, int], Generic[T]):
    """Bidirectional token <-> integer index mapping (`repr/vocab.py:28`)."""

    def __init__(self, tokens: list[T]) -> None:
        if len(tokens) != len(set(tokens)):
            msg = "tokens list cannot contain duplicates"
            raise RuntimeError(msg)
        self.token_idx_map: dict[T, int] = {
            token: idx for idx, token in enumerate(tokens)
        }
        self.idx_token_map: dict[int, T] = {
            idx: token for idx, token in enumerate(tokens)
        }

    def __len__(self) -> int:
        return len(self.token_idx_map)

    def __getitem__(self, token: T) -> int:
        return self.get_index(token)

    def __contains__(self, token: object) -> bool:
        return token in self.token_idx_map

    def __iter__(self) -> Iterator[T]:
        return self.iter_tokens()

    def get_token(self, index: int) -> T:
        """Return token at ``index``."""
        return self.idx_token_map[index]

    def get_index(self, token: T) -> int:
        """Return integer index for ``token``."""
        return self.token_idx_map[token]

    def tokens_from_indices(self, indices: list[int]) -> list[T]:
        """Convert a list of integer indices into tokens."""
        for obj in indices:
            if not isinstance(obj, int):
                msg = (
                    f"all objects in indices list must be int, got {type(obj)}"
                )
                raise TypeError(msg)
        return [self.get_token(idx) for idx in indices]

    def indices_from_tokens(self, tokens: list[T]) -> list[int]:
        """Convert a list of tokens into integer indices."""
        return [self.get_index(token) for token in tokens]

    def contains_token(self, token: T) -> bool:
        """Return True if ``token`` is in the vocabulary."""
        return token in self.token_idx_map

    def contains_index(self, index: int) -> bool:
        """Return True if ``index`` is in the vocabulary."""
        return index in self.idx_token_map

    def iter_tokens(self) -> Iterator[T]:
        """Iterate over vocabulary tokens in index order."""
        return iter(self.token_idx_map.keys())

    def iter_indices(self) -> Iterator[int]:
        """Iterate over vocabulary indices."""
        return iter(self.idx_token_map.keys())

    def to_bytes(self) -> bytes:
        """Serialize token list with pickle."""
        return pickle.dumps(
            list(self.token_idx_map.keys()), protocol=PICKLE_PROTOCOL
        )

    @staticmethod
    def from_bytes(data: bytes) -> Vocabulary[object]:
        """Deserialize a serialized token list."""
        tokens = pickle.loads(data)  # noqa: S301
        return Vocabulary(tokens)


_BondT = Chem.BondType | str
_StereoT = Chem.BondStereo | str | None


class _BondVocab(Mapping[int, tuple[_BondT, bool, Chem.BondStereo | None]]):
    """10-token bond vocabulary (`repr/vocab.py:113-237`)."""

    _enum_bond_map: dict[int, _BondT] = {
        0: "NONE",
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        -1: "MASK",
    }
    _bond_enum_map: dict[_BondT, int] = {
        bond: idx for idx, bond in _enum_bond_map.items()
    }

    _stereo_str_map: dict[Chem.BondStereo, str | None] = {
        Chem.BondStereo.STEREONONE: None,
        Chem.BondStereo.STEREOE: "E",
        Chem.BondStereo.STEREOZ: "Z",
    }
    _str_stereo_map: dict[str | None, Chem.BondStereo] = {
        s: stereo for stereo, s in _stereo_str_map.items()
    }

    _bond_strs: tuple[str, ...] = (
        "0_F",
        "1_F",
        "2_F",
        "3_F",
        "1_T",
        "2_T",
        "3_T",
        "2_F_E",
        "2_F_Z",
        "-1_F",
    )

    def __init__(self) -> None:
        self._vocab = Vocabulary[str](list(_BondVocab._bond_strs))

    def __len__(self) -> int:
        return len(self._vocab)

    def __contains__(self, index: object) -> bool:
        return isinstance(index, int) and self._vocab.contains_index(index)

    def __getitem__(
        self, index: int
    ) -> tuple[_BondT, bool, Chem.BondStereo | None]:
        return (
            self.get_bond_type(index),
            self.get_is_aromatic(index),
            self.get_stereo(index),
        )

    def __iter__(self) -> Iterator[int]:
        return self._vocab.iter_indices()

    def get_index(
        self,
        bond: _BondT,
        is_aromatic: bool = False,
        stereo: _StereoT = None,
    ) -> int:
        """Map ``(bond_type, is_aromatic, stereo)`` to `0..9`."""
        bond_enum = self._bond_to_enum(bond)
        bond_str = self._bond_str_from_info(bond_enum, is_aromatic, stereo)
        if bond_str in self._vocab:
            return self._vocab[bond_str]
        if bond_enum in (0, -1) and is_aromatic:
            msg = "is_aromatic must be False for NONE and MASK bonds."
            raise ValueError(msg)
        if stereo is not None and bond_enum != 2:  # noqa: PLR2004
            msg = (
                "stereo_type can only be provided for non-aromatic "
                "double bonds."
            )
            raise ValueError(msg)
        return self._vocab[bond_str]

    def get_bond_type(self, index: int) -> _BondT:
        """Return RDKit ``BondType`` or ``'NONE'``/``'MASK'`` for ``index``."""
        token = self._vocab.get_token(index)
        enum = int(token.split("_")[0])
        return self._enum_to_bond(enum)

    def get_is_aromatic(self, index: int) -> bool:
        """Return True if ``index`` represents an aromatic Kekule bond."""
        token = self._vocab.get_token(index)
        return token.split("_")[1] == "T"

    def get_stereo(self, index: int) -> Chem.BondStereo:
        """Return RDKit ``BondStereo`` for ``index``."""
        token = self._vocab.get_token(index)
        splits = token.split("_")
        if len(splits) not in (2, 3):
            msg = f"Unknown token in bond vocabulary {token}"
            raise RuntimeError(msg)
        stereo_str = None if len(splits) == 2 else splits[-1]  # noqa: PLR2004
        return self._str_stereo_map[stereo_str]

    @staticmethod
    def _bond_to_enum(bond: _BondT) -> int:
        return _BondVocab._bond_enum_map[bond]

    @staticmethod
    def _enum_to_bond(enum: int) -> _BondT:
        return _BondVocab._enum_bond_map[enum]

    @staticmethod
    def _stereo_to_str(stereo: _StereoT) -> str | None:
        if isinstance(stereo, Chem.BondStereo):
            if stereo not in _BondVocab._stereo_str_map:
                msg = (
                    "None, 'E', and 'Z' are the only supported RDKit "
                    "stereo types."
                )
                raise NotImplementedError(msg)
            stereo = _BondVocab._stereo_str_map[stereo]
        if stereo not in (None, "E", "Z", "e", "z"):
            msg = f"stereo_type must be either 'E', 'Z', or None, got {stereo}"
            raise ValueError(msg)
        return stereo

    @staticmethod
    def _bond_str_from_info(
        bond_enum: int, is_aromatic: bool, stereo: _StereoT
    ) -> str:
        stereo_str = _BondVocab._stereo_to_str(stereo)
        is_arom_str = "T" if is_aromatic else "F"
        bond_str = f"{bond_enum}_{is_arom_str}"
        if stereo_str is not None:
            bond_str = f"{bond_str}_{stereo_str.upper()}"
        return bond_str


AtomVocab: Vocabulary[str] = Vocabulary[str](
    [PAD_TOKEN, *CHARGED_ATOM_TYPES, MASK_TOKEN]
)
BondVocab = _BondVocab()


def enscond_bond_to_kekule_order(bond_idx: int) -> int:
    """Map a 10-class ``BondVocab`` index to a Kekule order ``0..3``."""
    return ENSCOND_BOND_TO_KEKULE.get(int(bond_idx), 0)
