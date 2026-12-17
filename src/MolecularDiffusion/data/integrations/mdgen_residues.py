# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Residue tables and backbone, torsion and side-chain geometry.

Ported from MDGen ``mdgen/residue_constants.py``, ``geometry.py`` and
``tensor_utils.py`` (OpenFold, Apache-2.0, notice in
``modules/models/mdgen/LICENSE``). Everything here is deterministic
geometry; there is no learned part.

This module lives in the data layer (as :mod:`.lddm_data_utils` does for
LDDM) because the dataset turns atoms into frames and torsions in its
workers and the package layering (``tests/test_layering.py``) forbids a data
module from importing ``modules``; the network package imports it upward.
For the same reason :data:`ATOM14_NAMES` is defined here (the AlphaFold
atom14 table).

A residue is described the AlphaFold way:

- **atom14**: the heavy atoms of one residue in PDB order, padded to 14 slots
  (slots 0-3 are N, CA, C, O for every residue).
- **atom37**: the same atoms on a 37-name grid (N=0, CA=1, C=2, CB=3, O=4,
  ...). Torsions are computed on this grid because psi uses O (index 4).
- **frames and torsions**: one backbone frame per residue (N, CA, C by
  Gram-Schmidt, flipped by diag(-1, 1, -1) as AlphaFold does) and seven
  torsion angles (pre-omega, phi, psi, chi1-chi4) stored as ``(sin, cos)``.
  :func:`frames_torsions_to_atom14` rebuilds all atoms from them.
- **frame item**: a trajectory ``(F, L, 14, 3)`` as the dict of frames and
  torsions that tokens and batches are made of (:func:`frame_item`).

The two large literals (chi atom names and idealised rigid-group atom
positions) are copied from upstream by script, not typed; the derived arrays
are pinned by sha256 in ``tests/test_mdgen_ladder.py`` against the arrays
upstream's own constructors produce.

Residue order is ``ARNDCQEGHILKMFPSTWYV`` (index 20 is the unknown residue,
whose table rows are zero), as upstream and the released checkpoints.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from MolecularDiffusion.data.integrations.mdgen_rigid import Rigid

#: Per-frame entries of a frame item (the others are per structure).
FRAME_KEYS = ("trans", "rots", "torsions")
#: A frame item: ``trans (F, L, 3)``, ``rots (F, L, 3, 3)``, ``torsions
#: (F, L, 7, 2)``, ``torsion_mask (L, 7)``, ``seqres (L,)``, ``mask (L,)``.
Item = dict[str, torch.Tensor]

#: Atomic numbers of the four elements that appear in :data:`ATOM14_NAMES`.
ELEMENT_Z = {"N": 7, "C": 6, "O": 8, "S": 16}

ATOM14_NAMES: dict[str, tuple[str, ...]] = {
    "ALA": ("N", "CA", "C", "O", "CB"),
    "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "CYS": ("N", "CA", "C", "O", "CB", "SG"),
    "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "GLY": ("N", "CA", "C", "O"),
    "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "SER": ("N", "CA", "C", "O", "CB", "OG"),
    "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "TRP": (
        *("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2"),
        *("CE3", "CZ2", "CZ3", "CH2"),
    ),
    "TYR": (
        *("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2"),
        *("CZ", "OH"),
    ),
    "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
}

RESTYPES = "ARNDCQEGHILKMFPSTWYV"
RESNAMES = (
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
)
RESTYPE_ORDER = {letter: i for i, letter in enumerate(RESTYPES)}
RESNAME_ORDER = {name: i for i, name in enumerate(RESNAMES)}
NUM_RESTYPES = 20
UNK_RESTYPE = 20
NUM_ATOM14 = 14
NUM_TORSIONS = 7
BACKBONE_SLOTS = (0, 1, 2)

ATOM_TYPES = (
    "N",
    "CA",
    "C",
    "CB",
    "O",
    "CG",
    "CG1",
    "CG2",
    "OG",
    "OG1",
    "SG",
    "CD",
    "CD1",
    "CD2",
    "ND1",
    "ND2",
    "OD1",
    "OD2",
    "SD",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "NE",
    "NE1",
    "NE2",
    "OE1",
    "OE2",
    "CH2",
    "NH1",
    "NH2",
    "OH",
    "CZ",
    "CZ2",
    "CZ3",
    "NZ",
    "OXT",
)
ATOM_ORDER = {name: i for i, name in enumerate(ATOM_TYPES)}

# Chi-angle atom names per residue, and atom positions relative to the eight
# rigid groups (0 backbone, 1 pre-omega, 2 phi, 3 psi, 4-7 chi1-chi4), both
# generated from upstream's residue_constants.py.
CHI_ANGLES_ATOMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "ALA": (),
    "ARG": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "NE"),
        ("CG", "CD", "NE", "CZ"),
    ),
    "ASN": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "OD1"),
    ),
    "ASP": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "OD1"),
    ),
    "CYS": (("N", "CA", "CB", "SG"),),
    "GLN": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "OE1"),
    ),
    "GLU": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "OE1"),
    ),
    "GLY": (),
    "HIS": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "ND1"),
    ),
    "ILE": (
        ("N", "CA", "CB", "CG1"),
        ("CA", "CB", "CG1", "CD1"),
    ),
    "LEU": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ),
    "LYS": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "CE"),
        ("CG", "CD", "CE", "NZ"),
    ),
    "MET": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "SD"),
        ("CB", "CG", "SD", "CE"),
    ),
    "PHE": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ),
    "PRO": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
    ),
    "SER": (("N", "CA", "CB", "OG"),),
    "THR": (("N", "CA", "CB", "OG1"),),
    "TRP": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ),
    "TYR": (
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ),
    "VAL": (("N", "CA", "CB", "CG1"),),
}

RIGID_GROUP_ATOM_POSITIONS: dict[
    str, tuple[tuple[str, int, tuple[float, float, float]], ...]
] = {
    "ALA": (
        ("N", 0, (-0.525, 1.363, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.526, -0.0, -0.0)),
        ("CB", 0, (-0.529, -0.774, -1.205)),
        ("O", 3, (0.627, 1.062, 0.0)),
    ),
    "ARG": (
        ("N", 0, (-0.524, 1.362, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, -0.0, -0.0)),
        ("CB", 0, (-0.524, -0.778, -1.209)),
        ("O", 3, (0.626, 1.062, 0.0)),
        ("CG", 4, (0.616, 1.39, -0.0)),
        ("CD", 5, (0.564, 1.414, 0.0)),
        ("NE", 6, (0.539, 1.357, -0.0)),
        ("NH1", 7, (0.206, 2.301, 0.0)),
        ("NH2", 7, (2.078, 0.978, -0.0)),
        ("CZ", 7, (0.758, 1.093, -0.0)),
    ),
    "ASN": (
        ("N", 0, (-0.536, 1.357, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.526, -0.0, -0.0)),
        ("CB", 0, (-0.531, -0.787, -1.2)),
        ("O", 3, (0.625, 1.062, 0.0)),
        ("CG", 4, (0.584, 1.399, 0.0)),
        ("ND2", 5, (0.593, -1.188, 0.001)),
        ("OD1", 5, (0.633, 1.059, 0.0)),
    ),
    "ASP": (
        ("N", 0, (-0.525, 1.362, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.527, 0.0, -0.0)),
        ("CB", 0, (-0.526, -0.778, -1.208)),
        ("O", 3, (0.626, 1.062, -0.0)),
        ("CG", 4, (0.593, 1.398, -0.0)),
        ("OD1", 5, (0.61, 1.091, 0.0)),
        ("OD2", 5, (0.592, -1.101, -0.003)),
    ),
    "CYS": (
        ("N", 0, (-0.522, 1.362, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.524, 0.0, 0.0)),
        ("CB", 0, (-0.519, -0.773, -1.212)),
        ("O", 3, (0.625, 1.062, -0.0)),
        ("SG", 4, (0.728, 1.653, 0.0)),
    ),
    "GLN": (
        ("N", 0, (-0.526, 1.361, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.526, 0.0, 0.0)),
        ("CB", 0, (-0.525, -0.779, -1.207)),
        ("O", 3, (0.626, 1.062, -0.0)),
        ("CG", 4, (0.615, 1.393, 0.0)),
        ("CD", 5, (0.587, 1.399, -0.0)),
        ("NE2", 6, (0.593, -1.189, -0.001)),
        ("OE1", 6, (0.634, 1.06, 0.0)),
    ),
    "GLU": (
        ("N", 0, (-0.528, 1.361, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.526, -0.0, -0.0)),
        ("CB", 0, (-0.526, -0.781, -1.207)),
        ("O", 3, (0.626, 1.062, 0.0)),
        ("CG", 4, (0.615, 1.392, 0.0)),
        ("CD", 5, (0.6, 1.397, 0.0)),
        ("OE1", 6, (0.607, 1.095, -0.0)),
        ("OE2", 6, (0.589, -1.104, -0.001)),
    ),
    "GLY": (
        ("N", 0, (-0.572, 1.337, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.517, -0.0, -0.0)),
        ("O", 3, (0.626, 1.062, -0.0)),
    ),
    "HIS": (
        ("N", 0, (-0.527, 1.36, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, 0.0, 0.0)),
        ("CB", 0, (-0.525, -0.778, -1.208)),
        ("O", 3, (0.625, 1.063, 0.0)),
        ("CG", 4, (0.6, 1.37, -0.0)),
        ("CD2", 5, (0.889, -1.021, 0.003)),
        ("ND1", 5, (0.744, 1.16, -0.0)),
        ("CE1", 5, (2.03, 0.851, 0.002)),
        ("NE2", 5, (2.145, -0.466, 0.004)),
    ),
    "ILE": (
        ("N", 0, (-0.493, 1.373, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.527, -0.0, -0.0)),
        ("CB", 0, (-0.536, -0.793, -1.213)),
        ("O", 3, (0.627, 1.062, -0.0)),
        ("CG1", 4, (0.534, 1.437, -0.0)),
        ("CG2", 4, (0.54, -0.785, -1.199)),
        ("CD1", 5, (0.619, 1.391, 0.0)),
    ),
    "LEU": (
        ("N", 0, (-0.52, 1.363, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, -0.0, -0.0)),
        ("CB", 0, (-0.522, -0.773, -1.214)),
        ("O", 3, (0.625, 1.063, -0.0)),
        ("CG", 4, (0.678, 1.371, 0.0)),
        ("CD1", 5, (0.53, 1.43, -0.0)),
        ("CD2", 5, (0.535, -0.774, 1.2)),
    ),
    "LYS": (
        ("N", 0, (-0.526, 1.362, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.526, 0.0, 0.0)),
        ("CB", 0, (-0.524, -0.778, -1.208)),
        ("O", 3, (0.626, 1.062, -0.0)),
        ("CG", 4, (0.619, 1.39, 0.0)),
        ("CD", 5, (0.559, 1.417, 0.0)),
        ("CE", 6, (0.56, 1.416, 0.0)),
        ("NZ", 7, (0.554, 1.387, 0.0)),
    ),
    "MET": (
        ("N", 0, (-0.521, 1.364, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, 0.0, 0.0)),
        ("CB", 0, (-0.523, -0.776, -1.21)),
        ("O", 3, (0.625, 1.062, -0.0)),
        ("CG", 4, (0.613, 1.391, -0.0)),
        ("SD", 5, (0.703, 1.695, 0.0)),
        ("CE", 6, (0.32, 1.786, -0.0)),
    ),
    "PHE": (
        ("N", 0, (-0.518, 1.363, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.524, 0.0, -0.0)),
        ("CB", 0, (-0.525, -0.776, -1.212)),
        ("O", 3, (0.626, 1.062, -0.0)),
        ("CG", 4, (0.607, 1.377, 0.0)),
        ("CD1", 5, (0.709, 1.195, -0.0)),
        ("CD2", 5, (0.706, -1.196, 0.0)),
        ("CE1", 5, (2.102, 1.198, -0.0)),
        ("CE2", 5, (2.098, -1.201, -0.0)),
        ("CZ", 5, (2.794, -0.003, -0.001)),
    ),
    "PRO": (
        ("N", 0, (-0.566, 1.351, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.527, -0.0, 0.0)),
        ("CB", 0, (-0.546, -0.611, -1.293)),
        ("O", 3, (0.621, 1.066, 0.0)),
        ("CG", 4, (0.382, 1.445, 0.0)),
        ("CD", 5, (0.477, 1.424, 0.0)),
    ),
    "SER": (
        ("N", 0, (-0.529, 1.36, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, -0.0, -0.0)),
        ("CB", 0, (-0.518, -0.777, -1.211)),
        ("O", 3, (0.626, 1.062, -0.0)),
        ("OG", 4, (0.503, 1.325, 0.0)),
    ),
    "THR": (
        ("N", 0, (-0.517, 1.364, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.526, 0.0, -0.0)),
        ("CB", 0, (-0.516, -0.793, -1.215)),
        ("O", 3, (0.626, 1.062, 0.0)),
        ("CG2", 4, (0.55, -0.718, -1.228)),
        ("OG1", 4, (0.472, 1.353, 0.0)),
    ),
    "TRP": (
        ("N", 0, (-0.521, 1.363, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, -0.0, 0.0)),
        ("CB", 0, (-0.523, -0.776, -1.212)),
        ("O", 3, (0.627, 1.062, 0.0)),
        ("CG", 4, (0.609, 1.37, -0.0)),
        ("CD1", 5, (0.824, 1.091, 0.0)),
        ("CD2", 5, (0.854, -1.148, -0.005)),
        ("CE2", 5, (2.186, -0.678, -0.007)),
        ("CE3", 5, (0.622, -2.53, -0.007)),
        ("NE1", 5, (2.14, 0.69, -0.004)),
        ("CH2", 5, (3.028, -2.89, -0.013)),
        ("CZ2", 5, (3.283, -1.543, -0.011)),
        ("CZ3", 5, (1.715, -3.389, -0.011)),
    ),
    "TYR": (
        ("N", 0, (-0.522, 1.362, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.524, -0.0, -0.0)),
        ("CB", 0, (-0.522, -0.776, -1.213)),
        ("O", 3, (0.627, 1.062, -0.0)),
        ("CG", 4, (0.607, 1.382, -0.0)),
        ("CD1", 5, (0.716, 1.195, -0.0)),
        ("CD2", 5, (0.713, -1.194, -0.001)),
        ("CE1", 5, (2.107, 1.2, -0.002)),
        ("CE2", 5, (2.104, -1.201, -0.003)),
        ("OH", 5, (4.168, -0.002, -0.005)),
        ("CZ", 5, (2.791, -0.001, -0.003)),
    ),
    "VAL": (
        ("N", 0, (-0.494, 1.373, -0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.527, -0.0, -0.0)),
        ("CB", 0, (-0.533, -0.795, -1.213)),
        ("O", 3, (0.627, 1.062, -0.0)),
        ("CG1", 4, (0.54, 1.429, -0.0)),
        ("CG2", 4, (0.533, -0.776, 1.203)),
    ),
}

_BACKBONE_FLIP = (-1.0, 1.0, -1.0)
_TORSION_SIGN = (1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
_NUM_GROUPS = 8
_EPS = 1e-8


def _frame_4x4(
    ex: np.ndarray, ey: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Build a rigid 4x4 matrix from two axes and a translation.

    Args:
        ex: The x axis (normalised here).
        ey: A vector in the xy plane (made orthogonal to ``ex`` here).
        translation: The origin.

    Returns:
        The homogeneous matrix whose columns are ex, ey, ex x ey, origin.
    """
    ex_n = ex / np.linalg.norm(ex)
    ey_n = ey - np.dot(ey, ex_n) * ex_n
    ey_n /= np.linalg.norm(ey_n)
    ez_n = np.cross(ex_n, ey_n)
    mat = np.stack([ex_n, ey_n, ez_n, translation]).transpose()
    return np.concatenate([mat, [[0.0, 0.0, 0.0, 1.0]]], axis=0)


class ResidueTables(NamedTuple):
    """Per-residue lookup tables, row 20 being the unknown residue (zeros)."""

    atom37_to_atom14: np.ndarray
    atom14_to_atom37: np.ndarray
    atom37_mask: np.ndarray
    atom14_mask: np.ndarray
    atom14_to_rigid_group: np.ndarray
    atom14_rigid_group_positions: np.ndarray
    rigid_group_default_frame: np.ndarray
    chi_atom_indices: np.ndarray
    chi_angles_mask: np.ndarray


def _build_tables() -> ResidueTables:
    """Derive the lookup tables (what upstream builds at import time).

    Returns:
        The tables as numpy arrays (int64 indices, float32 values).
    """
    n_rows = NUM_RESTYPES + 1
    a37_to_14 = np.zeros((n_rows, 37), dtype=np.int64)
    a14_to_37 = np.zeros((n_rows, NUM_ATOM14), dtype=np.int64)
    mask37 = np.zeros((n_rows, 37), dtype=np.float32)
    mask14 = np.zeros((n_rows, NUM_ATOM14), dtype=np.float32)
    group = np.zeros((n_rows, NUM_ATOM14), dtype=np.int64)
    lit = np.zeros((n_rows, NUM_ATOM14, 3), dtype=np.float32)
    frames = np.zeros((n_rows, _NUM_GROUPS, 4, 4), dtype=np.float32)
    chi_idx = np.zeros((n_rows, 4, 4), dtype=np.int64)
    chi_mask = np.zeros((n_rows, 4), dtype=np.float32)
    for restype, resname in enumerate(RESNAMES):
        names = ATOM14_NAMES[resname]
        for slot, name in enumerate(names):
            a14_to_37[restype, slot] = ATOM_ORDER[name]
            a37_to_14[restype, ATOM_ORDER[name]] = slot
            mask37[restype, ATOM_ORDER[name]] = 1
            mask14[restype, slot] = 1
        positions = {}
        for name, group_idx, position in RIGID_GROUP_ATOM_POSITIONS[resname]:
            group[restype, names.index(name)] = group_idx
            lit[restype, names.index(name)] = position
            positions[name] = np.array(position)
        chis = CHI_ANGLES_ATOMS[resname]
        for i, chi in enumerate(chis):
            chi_idx[restype, i] = [ATOM_ORDER[atom] for atom in chi]
            chi_mask[restype, i] = 1
        # Frame of each rigid group relative to the one before it.
        frames[restype, 0] = np.eye(4)
        frames[restype, 1] = np.eye(4)
        frames[restype, 2] = _frame_4x4(
            ex=positions["N"] - positions["CA"],
            ey=np.array([1.0, 0.0, 0.0]),
            translation=positions["N"],
        )
        frames[restype, 3] = _frame_4x4(
            ex=positions["C"] - positions["CA"],
            ey=positions["CA"] - positions["N"],
            translation=positions["C"],
        )
        if chis:
            base = [positions[name] for name in chis[0]]
            frames[restype, 4] = _frame_4x4(
                ex=base[2] - base[1],
                ey=base[0] - base[1],
                translation=base[2],
            )
        for i in range(1, len(chis)):
            axis_end = positions[chis[i][2]]
            frames[restype, 4 + i] = _frame_4x4(
                ex=axis_end,
                ey=np.array([-1.0, 0.0, 0.0]),
                translation=axis_end,
            )
    return ResidueTables(
        a37_to_14,
        a14_to_37,
        mask37,
        mask14,
        group,
        lit,
        frames,
        chi_idx,
        chi_mask,
    )


TABLES = _build_tables()


class _TorchTables(NamedTuple):
    """The tables of :data:`TABLES` as tensors on one device."""

    atom37_to_atom14: torch.Tensor
    atom14_to_atom37: torch.Tensor
    atom37_mask: torch.Tensor
    atom14_mask: torch.Tensor
    atom14_to_rigid_group: torch.Tensor
    atom14_rigid_group_positions: torch.Tensor
    rigid_group_default_frame: torch.Tensor
    chi_atom_indices: torch.Tensor
    chi_angles_mask: torch.Tensor


@lru_cache(maxsize=8)
def _torch_tables(device: torch.device) -> _TorchTables:
    """Copy :data:`TABLES` to a device.

    Args:
        device: The target device.

    Returns:
        The tables as tensors on ``device``.
    """
    return _TorchTables(*(torch.from_numpy(t).to(device) for t in TABLES))


def _gather_atoms(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Pick atoms by index along the atom axis.

    Args:
        x: ``(*, A, 3)`` coordinates.
        idx: ``(*, C, K)`` atom indices into the ``A`` axis.

    Returns:
        ``(*, C, K, 3)`` coordinates ``x[*, idx[*, c, k]]``.
    """
    spread = x.unsqueeze(-3).expand(*idx.shape[:-1], x.shape[-2], 3)
    return torch.gather(spread, -2, idx.unsqueeze(-1).expand(*idx.shape, 3))


def _gather_flags(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Pick per-atom scalars by index along the atom axis.

    Args:
        x: ``(*, A)`` values.
        idx: ``(*, C, K)`` atom indices into the ``A`` axis.

    Returns:
        ``(*, C, K)`` values ``x[*, idx[*, c, k]]``.
    """
    spread = x.unsqueeze(-2).expand(*idx.shape[:-1], x.shape[-1])
    return torch.gather(spread, -1, idx)


def atom14_to_atom37(
    atom14: torch.Tensor, aatype: torch.Tensor
) -> torch.Tensor:
    """Re-index atom14 coordinates onto the atom37 grid.

    Args:
        atom14: ``(*, 14, 3)`` coordinates.
        aatype: ``(*)`` residue types in ``0..19``.

    Returns:
        ``(*, 37, 3)`` coordinates, zero where the residue has no such atom.
    """
    tab = _torch_tables(atom14.device)
    idx = tab.atom37_to_atom14[aatype]
    out = torch.gather(atom14, -2, idx.unsqueeze(-1).expand(*idx.shape, 3))
    return out * tab.atom37_mask[aatype].to(atom14.dtype).unsqueeze(-1)


def atom14_to_frames(atom14: torch.Tensor) -> Rigid:
    """Backbone frame of each residue from its N, CA and C atoms.

    Args:
        atom14: ``(*, 14, 3)`` coordinates (only slots 0-2 are read).

    Returns:
        AlphaFold backbone frames of shape ``*``: origin at CA, x axis from
        the CA towards C, then composed with ``diag(-1, 1, -1)``.
    """
    frames = Rigid.from_3_points(
        atom14[..., 2, :], atom14[..., 1, :], atom14[..., 0, :]
    )
    flip = torch.diag(
        torch.tensor(_BACKBONE_FLIP, dtype=frames.dtype, device=frames.device)
    )
    return frames.compose(
        Rigid(
            flip.expand(*frames.shape, 3, 3),
            torch.zeros_like(frames.trans),
        )
    )


def atom37_to_torsions(
    atom37: torch.Tensor, aatype: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pre-omega, phi, psi and chi1-chi4 as ``(sin, cos)`` pairs.

    The residue axis is the one before the atom axis, the first residue has
    no predecessor (its pre-omega and phi are masked) and psi uses the
    carbonyl oxygen (atom37 index 4), as in AlphaFold.

    Args:
        atom37: ``(*, L, 37, 3)`` coordinates of consecutive residues.
        aatype: ``(*, L)`` residue types in ``0..19``.

    Returns:
        ``(torsions (*, L, 7, 2), mask (*, L, 7))``. Masked entries hold
        finite but meaningless values.
    """
    tab = _torch_tables(atom37.device)
    mask37 = tab.atom37_mask[aatype].to(atom37.dtype)
    pad = atom37.new_zeros((*atom37.shape[:-3], 1, 37, 3))
    prev = torch.cat([pad, atom37[..., :-1, :, :]], dim=-3)
    pad = mask37.new_zeros((*mask37.shape[:-2], 1, 37))
    prev_mask = torch.cat([pad, mask37[..., :-1, :]], dim=-2)

    pre_omega_pos = torch.cat([prev[..., 1:3, :], atom37[..., :2, :]], dim=-2)
    phi_pos = torch.cat([prev[..., 2:3, :], atom37[..., :3, :]], dim=-2)
    psi_pos = torch.cat([atom37[..., :3, :], atom37[..., 4:5, :]], dim=-2)
    pre_omega_mask = torch.prod(prev_mask[..., 1:3], dim=-1) * torch.prod(
        mask37[..., :2], dim=-1
    )
    phi_mask = prev_mask[..., 2] * torch.prod(mask37[..., :3], dim=-1)
    psi_mask = torch.prod(mask37[..., :3], dim=-1) * mask37[..., 4]

    chi_idx = tab.chi_atom_indices[aatype]
    chi_pos = _gather_atoms(atom37, chi_idx)
    chi_mask = tab.chi_angles_mask[aatype].to(atom37.dtype) * torch.prod(
        _gather_flags(mask37, chi_idx), dim=-1
    )

    pos = torch.cat(
        [
            pre_omega_pos[..., None, :, :],
            phi_pos[..., None, :, :],
            psi_pos[..., None, :, :],
            chi_pos,
        ],
        dim=-3,
    )
    mask = torch.cat(
        [
            pre_omega_mask[..., None],
            phi_mask[..., None],
            psi_mask[..., None],
            chi_mask,
        ],
        dim=-1,
    )

    torsion_frames = Rigid.from_3_points(
        pos[..., 1, :], pos[..., 2, :], pos[..., 0, :], eps=_EPS
    )
    fourth = torsion_frames.invert().apply(pos[..., 3, :])
    sin_cos = torch.stack([fourth[..., 2], fourth[..., 1]], dim=-1)
    sin_cos = sin_cos / torch.sqrt(
        torch.sum(torch.square(sin_cos), dim=-1, keepdim=True) + _EPS
    )
    sign = sin_cos.new_tensor(_TORSION_SIGN).unsqueeze(-1)
    return sin_cos * sign, mask


def torsion_angles_to_frames(
    frames: Rigid, alpha: torch.Tensor, aatype: torch.Tensor
) -> Rigid:
    """Frames of the eight rigid groups of every residue.

    Args:
        frames: ``(*)`` backbone frames.
        alpha: ``(*, 7, 2)`` torsions as ``(sin, cos)`` (pre-omega, phi, psi,
            chi1-chi4); each pair must be unit length.
        aatype: ``(*)`` residue types.

    Returns:
        ``(*, 8)`` frames from each rigid group to the global frame.
    """
    tab = _torch_tables(alpha.device)
    default = Rigid.from_tensor_4x4(
        tab.rigid_group_default_frame[aatype].to(alpha.dtype)
    )
    bb_rot = alpha.new_zeros((*alpha.shape[:-2], 1, 2))
    bb_rot[..., 1] = 1
    alpha = torch.cat([bb_rot, alpha], dim=-2)
    rots = alpha.new_zeros((*alpha.shape[:-1], 3, 3))
    rots[..., 0, 0] = 1
    rots[..., 1, 1] = alpha[..., 1]
    rots[..., 1, 2] = -alpha[..., 0]
    rots[..., 2, 1:] = alpha
    all_frames = default.compose(Rigid(rots, torch.zeros_like(default.trans)))

    chi1_to_bb = all_frames[..., 4]
    chi2_to_bb = chi1_to_bb.compose(all_frames[..., 5])
    chi3_to_bb = chi2_to_bb.compose(all_frames[..., 6])
    chi4_to_bb = chi3_to_bb.compose(all_frames[..., 7])
    to_bb = Rigid.cat(
        [
            all_frames[..., :5],
            chi2_to_bb.unsqueeze(-1),
            chi3_to_bb.unsqueeze(-1),
            chi4_to_bb.unsqueeze(-1),
        ],
        dim=-1,
    )
    return frames[..., None].compose(to_bb)


def frames_torsions_to_atom14(
    frames: Rigid, torsions: torch.Tensor, aatype: torch.Tensor
) -> torch.Tensor:
    """Place every atom of every residue from its frame and torsions.

    Args:
        frames: ``(*)`` backbone frames.
        torsions: ``(*, 7, 2)`` unit ``(sin, cos)`` pairs.
        aatype: ``(*)`` residue types in ``0..19``.

    Returns:
        ``(*, 14, 3)`` coordinates, zero in the unused slots.
    """
    tab = _torch_tables(torsions.device)
    group_frames = torsion_angles_to_frames(frames, torsions, aatype)
    group_idx = tab.atom14_to_rigid_group[aatype]
    rots = torch.gather(
        group_frames.rots,
        -3,
        group_idx[..., None, None].expand(*group_idx.shape, 3, 3),
    )
    trans = torch.gather(
        group_frames.trans,
        -2,
        group_idx[..., None].expand(*group_idx.shape, 3),
    )
    pos = Rigid(rots, trans).apply(
        tab.atom14_rigid_group_positions[aatype].to(group_frames.dtype)
    )
    return pos * tab.atom14_mask[aatype].to(pos.dtype).unsqueeze(-1)


def frame_item(atom14: torch.Tensor, seqres: torch.Tensor) -> Item:
    """Backbone frames and torsions of a trajectory.

    Args:
        atom14: ``(F, L, 14, 3)`` heavy-atom coordinates in Angstrom.
        seqres: ``(L,)`` residue types in ``0..19``.

    Returns:
        The frame item (``mask`` all ones).
    """
    frames = atom14_to_frames(atom14)
    aatype = seqres[None].expand(atom14.shape[0], -1)
    atom37 = atom14_to_atom37(atom14, aatype)
    torsions, torsion_mask = atom37_to_torsions(atom37, aatype)
    return {
        "trans": frames.trans,
        "rots": frames.rots,
        "torsions": torsions,
        "torsion_mask": torsion_mask[0],
        "seqres": seqres,
        "mask": torch.ones(seqres.shape[0], dtype=atom14.dtype),
    }
