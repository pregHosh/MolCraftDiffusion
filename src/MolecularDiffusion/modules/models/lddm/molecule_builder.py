"""Tensors -> RDKit molecules for LDDM samples (``lddm/data/
molecule_builder.py``, b561661d). RDKit is imported lazily.
"""

from __future__ import annotations

import torch

from MolecularDiffusion.data.integrations.lddm_constants import (
    ATOM_DECODER,
    BOND_DECODER,
)


def build_molecule(
    coords: torch.Tensor,
    atom_types: torch.Tensor,
    bonds: torch.Tensor | None = None,
    bond_types: torch.Tensor | None = None,
    atom_props: dict[str, torch.Tensor] | None = None,
):
    """RDKit mol with the 14-class atom states and the 5-class bonds.

    ``NH`` -> one explicit H, ``N+`` / ``O-`` -> formal charge, ``NOATOM`` ->
    dummy ``*`` that is removed again (the learned-size mechanism). Bonds
    touching a dummy, or of type ``NOBOND``, are skipped.
    """
    from rdkit import Chem  # noqa: PLC0415

    bond_decoder = [
        None,
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ]
    assert len(bond_decoder) == len(BOND_DECODER)
    assert len(coords) == len(atom_types)
    assert bonds is None or bonds.size(1) == len(bond_types)

    mol = Chem.RWMol()
    for i, atom in enumerate(atom_types):
        element = ATOM_DECODER[atom.item()]
        charge = explicit_h = None
        if len(element) > 1 and element.endswith("H"):
            explicit_h, element = 1, element[:-1]
        elif element.endswith("+"):
            charge, element = 1, element[:-1]
        elif element.endswith("-"):
            charge, element = -1, element[:-1]
        if element == "NOATOM":
            element = "*"
        a = Chem.Atom(element)
        if explicit_h is not None:
            a.SetNumExplicitHs(explicit_h)
        if charge is not None:
            a.SetFormalCharge(charge)
        if atom_props is not None:
            for k, vals in atom_props.items():
                a.SetDoubleProp(k, vals[i].item())
        mol.AddAtom(a)

    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, tuple(float(c) for c in coords[i]))
    mol.AddConformer(conf)

    if bonds is not None:
        for bond, bond_type in zip(bonds.T, bond_types):
            btype = bond_decoder[int(bond_type)]
            src, dst = int(bond[0]), int(bond[1])
            if (
                btype is None
                or src == dst
                or mol.GetAtomWithIdx(src).GetSymbol() == "*"
                or mol.GetAtomWithIdx(dst).GetSymbol() == "*"
            ):
                continue
            if mol.GetBondBetweenAtoms(src, dst) is not None:
                continue
            mol.AddBond(src, dst, btype)

    dummies = sorted(
        (a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "*"),
        reverse=True,
    )
    edit = Chem.EditableMol(mol)
    for idx in dummies:
        edit.RemoveAtom(idx)
    return edit.GetMol()
