"""LDDM vocabularies (ported from ``lddm/constants.py``, b561661d).

The 14-class ligand atom vocabulary folds ``NH`` / ``N+`` / ``O-`` states and
the virtual ``NOATOM`` into one channel; bonds are the canonical graph3d
five (0 none, 1 single, 2 double, 3 triple, 4 aromatic). Residues are the 20
amino acids with a ``CA+`` representation: one node per residue plus up to
14 side-chain displacement vectors.
"""

from __future__ import annotations

import torch

FLOAT_TYPE = torch.float32
INT_TYPE = torch.int64

ATOM_DECODER = [
    "C", "N", "O", "S", "B", "Br", "Cl", "P", "I", "F",
    "NH", "N+", "O-", "NOATOM",
]  # fmt: skip
ATOM_ENCODER = {a: i for i, a in enumerate(ATOM_DECODER)}
NOATOM_IDX = ATOM_ENCODER["NOATOM"]

#: Atomic number of each of the 14 classes; ``NOATOM`` has none.
ATOM_Z = [6, 7, 8, 16, 5, 35, 17, 15, 53, 9, 7, 7, 8, 0]
#: Formal charge each class implies (``NH`` is an explicit-H flag, not a
#: charge).
ATOM_CHARGE = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 0]
#: Heavy-element vocabulary used for the platform's ``.xyz`` writer.
XYZ_VOCAB = ATOM_DECODER[:10]

BOND_DECODER = ["NOBOND", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
BOND_ENCODER = {b: i for i, b in enumerate(BOND_DECODER)}
NOBOND_IDX = BOND_ENCODER["NOBOND"]

AA_DECODER = list("ACDEFGHIKLMNPQRSTVWY")
AA_ENCODER = {a: i for i, a in enumerate(AA_DECODER)}
RESIDUE_BOND_DECODER = ["CA-CA", "CA-SS", "NOBOND"]
RESIDUE_BOND_ENCODER = {b: i for i, b in enumerate(RESIDUE_BOND_DECODER)}

#: Slots of the per-residue side-chain vector tensor ``v`` (``(nR, 14, 3)``).
MAX_ATOMS_PER_RESIDUE = 14
