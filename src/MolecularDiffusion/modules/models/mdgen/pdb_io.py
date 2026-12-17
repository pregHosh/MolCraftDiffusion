"""Read a peptide or protein PDB into MDGen's atom14 layout.

Generation takes its start structure (and, for some checkpoints, an end
structure or a whole trajectory) from a PDB file. The reader is ASE's
(``format="proteindatabank"``, the same one the platform's PDB writer pairs
with), so a multi-model file is a trajectory. Only what the checkpoints were
trained on is accepted: the 20 standard residues, heavy atoms, one chain with
consecutive residue numbers. Hydrogens and ``OXT`` are dropped with one log
line; anything else that does not fit stops the run with a message naming the
residue and atom. Alternate locations are not supported (ASE reads each
location as its own atom, which shows up as a repeated atom name).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read as ase_read

from MolecularDiffusion.data.integrations.mdgen_residues import (
    ATOM14_NAMES,
    NUM_ATOM14,
    RESNAME_ORDER,
    UNK_RESTYPE,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ase import Atoms

logger = logging.getLogger(__name__)

_BACKBONE = ("N", "CA", "C")
_DROPPED_NAMES = ("OXT",)


@dataclass(frozen=True)
class PdbStructure:
    """A trajectory read from a PDB file.

    Attributes:
        atom14: ``(F, L, 14, 3)`` float32 coordinates in Angstrom; unused
            slots are zero.
        resnames: Three-letter residue names, ``(L,)``.
        resnumbers: Residue numbers of the file, ``(L,)``.
        seqres: Residue types in ``0..19`` (``20`` for a non-standard
            residue read with ``backbone_only``), ``(L,)``.
    """

    atom14: np.ndarray
    resnames: tuple[str, ...]
    resnumbers: tuple[int, ...]
    seqres: np.ndarray


def _is_dropped(name: str) -> bool:
    """Hydrogens (any naming style) and ``OXT``."""
    return name in _DROPPED_NAMES or name.lstrip("0123456789").startswith(
        ("H", "D")
    )


def _model_atoms(
    atoms: Atoms, index: int, *, backbone_only: bool
) -> tuple[list[tuple[int, str, str]], np.ndarray, int]:
    """Kept (resnumber, resname, atomname) rows, coordinates, dropped count.

    Hydrogens and ``OXT`` are always dropped; with ``backbone_only`` so is
    every atom but N, CA and C.
    """
    try:
        names = [str(n).strip() for n in atoms.arrays["atomtypes"]]
        resnames = [str(n).strip() for n in atoms.arrays["residuenames"]]
        resnums = [int(n) for n in atoms.arrays["residuenumbers"]]
    except KeyError as err:
        msg = f"model {index} has no ATOM records with residue labels"
        raise ValueError(msg) from err
    keep = [
        i
        for i, n in enumerate(names)
        if not _is_dropped(n) and (not backbone_only or n in _BACKBONE)
    ]
    rows = [(resnums[i], resnames[i], names[i]) for i in keep]
    return rows, atoms.positions[keep], len(names) - len(keep)


def read_pdb(  # noqa: C901, PLR0912 - one branch per PDB record check
    path: str | Path, *, backbone_only: bool = False
) -> PdbStructure:
    """Read every model of a PDB file as atom14 coordinates.

    Args:
        path: The PDB file.
        backbone_only: Read only N, CA and C of each residue (any other
            atom is ignored) and accept any residue name; the design
            checkpoint reads nothing else.

    Returns:
        The structure, one frame per model, in file order.

    Raises:
        ValueError: If the file has no atoms, a residue is not one of the
            20 standard ones, a heavy atom is missing, repeated or
            unknown, residue numbers are not consecutive, or the models do
            not share one atom list.
    """
    images = [
        a
        for a in ase_read(str(path), format="proteindatabank", index=":")
        if len(a)
    ]
    if not images:
        msg = f"{path} contains no atoms"
        raise ValueError(msg)
    layout, first, dropped = _model_atoms(
        images[0], 0, backbone_only=backbone_only
    )
    if not layout:
        msg = f"{path} has no heavy atoms to read"
        raise ValueError(msg)
    residues: list[tuple[int, str]] = []
    for resnum, resname, _ in layout:
        if not residues or residues[-1] != (resnum, resname):
            residues.append((resnum, resname))
    numbers = [r[0] for r in residues]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        msg = (
            f"{path}: residue numbers are not consecutive; a chain break "
            "or several chains cannot be read (one chain per file)"
        )
        raise ValueError(msg)
    unknown = [r for r in residues if r[1] not in RESNAME_ORDER]
    if unknown and not backbone_only:
        msg = (
            f"{path}: residue {unknown[0][0]} is {unknown[0][1]!r}, not one "
            "of the 20 standard amino acids"
        )
        raise ValueError(msg)

    slot_of = []
    for resnum, resname, atom in layout:
        table = _BACKBONE if backbone_only else ATOM14_NAMES.get(resname, ())
        if atom not in table:
            msg = (
                f"{path}: residue {resnum} {resname} has atom {atom!r}, "
                "which is not a heavy atom of that residue"
            )
            raise ValueError(msg)
        slot_of.append(table.index(atom))
    seen = set()
    for (resnum, resname, atom), _slot in zip(layout, slot_of, strict=True):
        if (resnum, atom) in seen:
            msg = (
                f"{path}: atom {atom!r} of residue {resnum} {resname} "
                "appears twice (alternate locations are not supported)"
            )
            raise ValueError(msg)
        seen.add((resnum, atom))
    for resnum, resname in residues:
        table = _BACKBONE if backbone_only else ATOM14_NAMES[resname]
        have = {a for r, _, a in layout if r == resnum}
        missing = [a for a in table if a not in have]
        if missing:
            msg = (
                f"{path}: residue {resnum} {resname} is missing atom "
                f"{missing[0]!r}"
            )
            raise ValueError(msg)

    res_of = {r: i for i, r in enumerate(residues)}
    index = [
        (res_of[(resnum, resname)], slot)
        for (resnum, resname, _), slot in zip(layout, slot_of, strict=True)
    ]
    atom14 = np.zeros((len(images), len(residues), NUM_ATOM14, 3), np.float32)
    for k, image in enumerate(images):
        rows, xyz = (
            (layout, first)
            if k == 0
            else _model_atoms(image, k, backbone_only=backbone_only)[:2]
        )
        if rows != layout:
            msg = f"{path}: model {k} does not have the atoms of model 0"
            raise ValueError(msg)
        for (r, s), pos in zip(index, xyz, strict=True):
            atom14[k, r, s] = pos
    if dropped:
        logger.info(
            "%s: ignored %d hydrogen, OXT or non-backbone atoms per model",
            path,
            dropped,
        )
    resnames = tuple(r[1] for r in residues)
    seqres = np.array(
        [RESNAME_ORDER.get(n, UNK_RESTYPE) for n in resnames], dtype=np.int64
    )
    return PdbStructure(atom14, resnames, tuple(numbers), seqres)
