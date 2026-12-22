"""Reaction-based fragment decomposition and RDKit molecule reconstruction.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/util/data/reaction/*``, ``src/cgflow/util/data/rdkit.py``,
and ``src/cgflow/util/misc/algorithms.py`` (BFS ordering only; no Kabsch copy).
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import BRICS
from rdkit.Chem.rdChemReactions import ChemicalReaction, ReactionFromSmarts

from .semla import adj_from_edges, bonds_from_adj
from .vocab import (
    BOND_VOCAB,
    LigandBatch,
    LigandTensor,
    decode_atoms,
    decode_bond_types,
    decode_charges,
    encode_atoms,
    encode_charges,
)

# Inlined from tsa87/cgflow @ 89fe0213:
# src/cgflow/util/data/reaction/reaction_cgflow.yaml (38 Enamine REAL rules).
# Embedded directly in Python because pyproject.toml only packages
# configs/**/*.yaml.
_CGFLOW_REACTION_RULES: tuple[
    tuple[str, tuple[str, str], tuple[tuple[int, int], ...]], ...
] = (
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=O))[C,S]=[N,O,S]):1]-C(=O)-[#6:2]>>[#7:1]-[1*].[#6:2]-[3*]",
        ("1", "3"),
        ((0, 1), (1, 3)),
    ),
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=O))[C,S]=[N,O,S]):1]C(=O)[#6:2]>>[#7:1]-[1*].[#6:2]-[5*]",
        ("1", "5"),
        ((0, 1), (1, 3)),
    ),
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=[N,O,S]))[C,S]=[N,O,S]):1]-[#6:2]>>[#7:1]-[1*].[#6:2]-[8*]",
        ("1", "8"),
        ((0, 1),),
    ),
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=[N,O,S]))[C,S]=[N,O,S]):1][SX4;$(S(=O)(=O))][#6:2]>>[#7:1]-[1*].[#6:2]-[13*]",
        ("1", "13"),
        ((0, 1), (1, 2)),
    ),
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=O))[C,S]=[N,O,S]):1]-C(=O)[NH1+0]-[C;!$(C=[N,O,S]):2]>>[#7:1]-[1*].[#6:2]-[14*]",
        ("1", "14"),
        ((0, 1), (3, 4)),
    ),
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=O))[C,S]=[N,O,S]):1]-C(=O)C(=O)-[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=O))[C,S]=[N,O,S]):2]>>[#7:1]-[1*].[#7:2]-[1*]",
        ("1", "1"),
        ((0, 1), (3, 5)),
    ),
    (
        "[N;$(N[#6][#6]);!$(N[#7]);!$(N(-C(=O))[C,S]=[N,O,S]):1]-[CH2]-[#6:2]>>[#7:1]-[1*].[#6:2]-[4*]",
        ("1", "4"),
        ((0, 1), (1, 2)),
    ),
    (
        "[NX3;$(N[#6]);!$(N[#7]);!$(N[C,S]=[N,O,S]):1]-[CH1;$(C([#6])[#6]):2]>>[#7:1]-[1*].[CH0:2]=[7*]",
        ("1", "7"),
        ((0, 1),),
    ),
    (
        "[NX3;$(N[#6]);!$(N[#7]);!$(N[C,S]=[N,O,S]):1]-[C;$(CC[OH]):2]>>[#7:1]-[1*].[#6:2]-[20*]",
        ("1", "20"),
        ((0, 1),),
    ),
    (
        "[NX3;$(N[#6]);!$(N[#7]);!$(N[C,S]=[N,O,S]):1][C$(CC[$(C=O),$(C#N),$(S=O),$([N+](=O)[O-])]):2]>>[#7:1]-[1*].[#6:2]-[26*]",
        ("1", "26"),
        ((0, 1),),
    ),
    (
        "[CH1;$(C1NC(=O)cc[NX3;!$(N[C,S]=[N,O,S])]1):1]-[#6:2]>>[#6:1]=[28*].[#6:2]-[4*]",
        ("28", "4"),
        ((0, 1),),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[SX4;$(S(=O)(=O))]-[C;!$(C=[N,O,S]):2]>>[#6:1]-[18*].[#6:2]-[18*]",
        ("18", "18"),
        ((0, 1), (1, 2)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[SX4;$(S(=O)(=O))]-[C;!$(C=[N,O,S]):2]>>[#6:1]-[18*].[#6:2]-[16*]",
        ("18", "16"),
        ((0, 1), (1, 2)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[SX3;$(S=O)]-[C;!$(C=[N,O,S]):2]>>[#6:1]-[18*].[#6:2]-[16*]",
        ("18", "16"),
        ((0, 1), (1, 2)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[SX2]-[C;!$(C=[N,O,S]):2]>>[#6:1]-[17*].[#6:2]-[17*]",
        ("17", "17"),
        ((0, 1), (1, 2)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-OC(=O)-[#6:2]>>[#6:1]-[17*].[#6:2]-[3*]",
        ("17", "3"),
        ((0, 1), (2, 4)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-OC(=O)-[#6:2]>>[#6:1]-[15*].[#6:2]-[3*]",
        ("15", "3"),
        ((0, 1), (2, 4)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-O-[C;!$(C=[N,O,S]):2]>>[#6:1]-[15*].[#6:2]-[17*]",
        ("15", "17"),
        ((0, 1), (1, 2)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[SX2]-[C;!$(C=[N,O,S]):2]>>[#6:1]-[16*].[#6:2]-[17*]",
        ("16", "17"),
        ((0, 1), (1, 2)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[N;$(N1C(=O)[NX3;!$(N[!#6])]CC(=O)1):2]>>[#6:1]-[14*].[#7:2]-[27*]",
        ("14", "27"),
        ((0, 1),),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[NH]-[cH0]1[nH0][cH1][nH0]c2c1[nH0][cH1][nH0]2-[C;!$(C=[N,O,S]):2]>>[#6:1]-[14*].[#6:2]-[14*]",
        ("14", "14"),
        ((0, 1), (10, 11)),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[N;$(N1C(=O)C[C;!$(C=[N,O,S])][NH]C(=O)1):2]>>[#6:1]-[14*].[#7:2]-[29*]",
        ("14", "29"),
        ((0, 1),),
    ),
    (
        "[C;!$(C=[N,O,S]):1]-[#7;$(n1c(=O)cc[nH]c(=O)1):2]>>[#6:1]-[14*].[#7:2]-[32*]",
        ("14", "32"),
        ((0, 1),),
    ),
    (
        "[#6:1]-[CH]=[CH1,CH0&$(C(-[#6])-[#6]):2]-[$(C=O),$(C#N),$(S=O),$([N+](=O)[O-]):3]>>[#6:1]-[4*].[*:3]-[#6:2]=[24*]",
        ("4", "24"),
        ((0, 1), (1, 2)),
    ),
    (
        "[#6:1]-[CH]=[C:2](-[$(C=O),$(C#N),$(S=O),$([N+](=O)[O-]):3])-[$(C=O),$(C#N),$(S=O),$([N+](=O)[O-]):4]>>[#6:1]-[4*].[25*]=[#6:2](-[*:3])-[*:4]",
        ("4", "25"),
        ((0, 1), (1, 2)),
    ),
    (
        "[#6:1]-[CH]=[NX2][NH1+0]-[#6:2]>>[#6:1]-[4*].[#6:2]-[9*]",
        ("4", "9"),
        ((0, 1), (3, 4)),
    ),
    (
        "[#6:1]-[c;$(c1[nH0+0][cX3;!$(c-*)][cX3;!$(c-*)][n,s,o]1):2]>>[#6:1]-[4*].[#6:2]-[30*]",
        ("4", "30"),
        ((0, 1),),
    ),
    (
        "[#6:1]-[c;$(c1[nH0+0][cX3;!$(c-*)][cX3;!$(c-*)][n,s,o]1):2]>>[#6:1]-[3*].[#6:2]-[30*]",
        ("3", "30"),
        ((0, 1),),
    ),
    (
        "[#6:2]-c1[nH0][nH0]c(-[#6:1])[oH0]1>>[#6:1]-[3*].[#6:2]-[6*]",
        ("3", "6"),
        ((0, 1), (4, 5)),
    ),
    (
        "[c:1]-O-[C$(CC[OH]):2]>>[#6:1]-[22*].[#6:2]-[20*]",
        ("22", "20"),
        ((0, 1), (1, 2)),
    ),
    (
        "[c:1]-O-[C:2]-[C;$(C[$(C=O),$(C#N),$(S=O),$([N+](=O)[O-])]):3]>>[#6:1]-[22*].[#6:3]-[#6:2]-[26*]",
        ("22", "26"),
        ((0, 1), (1, 2)),
    ),
    (
        "[#6:1]-[#6;$(c1n[c;!$(c-[*])][c;!$(c-[*])]c(=O)[nH1+0]1):2]>>[#6:1]-[11*].[#6:2]-[31*]",
        ("11", "31"),
        ((0, 1),),
    ),
    (
        "[#6:1]-c1[nH0+0][oH0+0]c(-[#6:2])[nH0]1>>[#6:1]-[11*].[#6:2]-[3*]",
        ("11", "3"),
        ((0, 1), (4, 5)),
    ),
    (
        "[c:1]-[c:2]>>[c:1]-[23*].[c:2]-[21*]",
        ("23", "21"),
        ((0, 1),),
    ),
    (
        "[#6:3][O,#7:2]-[C;$(C([#6])[#6]):1]-C(=O)[OH]>>[CH0:1]=[7*].[#6:3]-[*:2]-[2*]",
        ("7", "2"),
        ((1, 2),),
    ),
    (
        "[#6:2]-c1[cH1][nH0](-[#6:1])[nH0][nH0]1>>[#6:1]-[19*].[#6:2]-[12*]",
        ("19", "12"),
        ((0, 1), (3, 4)),
    ),
    (
        "[#6:2]c1[cH1][nH0]([#6:1])[nH0][nH0]1>>[#6:1]-[10*].[#6:2]-[12*]",
        ("10", "12"),
        ((0, 1), (3, 4)),
    ),
    (
        "[#6:2]-[NH1][CH2][cH0+0]1[cH1+0][nH0](-[#6:1])[nH0][nH0]1>>[#6:1]-[10*].[#6:2]-[14*]",
        ("10", "14"),
        ((0, 1), (5, 6)),
    ),
)


class _DecomposeRule:
    """Single reaction decomposition SMARTS rule."""

    def __init__(
        self,
        decompose_smarts: str,
        label: tuple[str, str],
        order: Sequence[tuple[int, int]],
    ) -> None:
        self.label = label
        self.order = [(int(a), int(b)) for a, b in order]
        # Keep _rxn alive on self: GetReactantTemplate returns a non-owning C++ ref.
        rxn = ReactionFromSmarts(decompose_smarts)
        if rxn is None:
            raise ValueError(
                f"Invalid CGFlow reaction SMARTS: {decompose_smarts!r}"
            )
        self._rxn: ChemicalReaction = rxn
        ChemicalReaction.Initialize(self._rxn)
        self.product_pattern: Chem.Mol = self._rxn.GetReactantTemplate(0)


_RULES_CACHE: list[_DecomposeRule] | None = None


def _load_cgflow_rules() -> list[_DecomposeRule]:
    global _RULES_CACHE  # noqa: PLW0603
    if _RULES_CACHE is None:
        _RULES_CACHE = [
            _DecomposeRule(decompose, label, order)
            for decompose, label, order in _CGFLOW_REACTION_RULES
        ]
    return _RULES_CACHE


def break_bonds(
    mol: Chem.Mol, bonds: Sequence[tuple[int, int]], sanitize: bool = True
) -> tuple[Chem.Mol, ...]:
    """Break listed bonds in ``mol``, capping severed ends with dummy ``*``."""
    emol = Chem.EditableMol(mol)
    n_ats = mol.GetNumAtoms()
    dummy_positions: list[tuple[int, int]] = []
    for ia, ib in bonds:
        obond = mol.GetBondBetweenAtoms(ia, ib)
        if obond is None:
            continue
        bond_type = obond.GetBondType()
        emol.RemoveBond(ia, ib)

        atoma = Chem.Atom(0)
        atoma.SetNoImplicit(True)
        idxa = n_ats
        n_ats += 1
        emol.AddAtom(atoma)
        emol.AddBond(ia, idxa, bond_type)

        atomb = Chem.Atom(0)
        atomb.SetNoImplicit(True)
        idxb = n_ats
        n_ats += 1
        emol.AddAtom(atomb)
        emol.AddBond(ib, idxb, bond_type)
        if mol.GetNumConformers():
            dummy_positions.append((idxa, ib))
            dummy_positions.append((idxb, ia))

    res = emol.GetMol()
    if sanitize:
        Chem.SanitizeMol(res)
    if mol.GetNumConformers():
        for conf in mol.GetConformers():
            res_conf = res.GetConformer(conf.GetId())
            for ia, pa in dummy_positions:
                res_conf.SetAtomPosition(ia, conf.GetAtomPosition(pa))
    return tuple(Chem.GetMolFrags(res, asMols=True))


def find_rxn_bonds(
    mol: Chem.Mol,
) -> list[tuple[tuple[int, int], tuple[str, str], int]]:
    """Find reaction-cleavable bonds matching CGFlow's Enamine REAL rules."""
    rules = _load_cgflow_rules()
    res: list[tuple[tuple[int, int], tuple[str, str], int]] = []
    for idx, rule in enumerate(rules):
        for matches in mol.GetSubstructMatches(rule.product_pattern):
            i1, i2 = random.choice(rule.order)
            res.append(((matches[i1], matches[i2]), rule.label, idx))
    random.shuffle(res)
    seen: set[tuple[int, int]] = set()
    final: list[tuple[tuple[int, int], tuple[str, str], int]] = []
    for item in res:
        if item[0] in seen:
            continue
        seen.add(item[0])
        final.append(item)
    return final


def _break_mol_with_bonds(
    mol: Chem.Mol,
    bond_idcs: Sequence[tuple[int, int]],
    min_group_size: int = 1,
) -> tuple[Chem.Mol, ...] | None:
    num_to_cut = len(bond_idcs)
    try:
        outcomes = break_bonds(mol, bond_idcs, sanitize=True)
    except Exception:  # noqa: BLE001
        return None
    if len(outcomes) != num_to_cut + 1:
        return None
    for frag in outcomes:
        n_attach = sum(a.GetAtomicNum() == 0 for a in frag.GetAtoms())
        if n_attach > 2:
            return None
        if frag.GetNumAtoms() - n_attach < min_group_size:
            return None
    return outcomes


def get_decompose_assignment(
    mol: Chem.Mol,
    rule: str = "reaction",
    max_num_cuts: int | None = 2,
    min_group_size: int = 5,
) -> tuple[set[int], dict[int, int], dict[int, list[int]]]:
    """Decompose ``mol`` into reaction/BRICS fragments and return connectivity."""
    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    for i, atom in enumerate(work.GetAtoms()):
        atom.SetAtomMapNum(i + 1)

    if rule == "reaction":
        raw_bonds = find_rxn_bonds(work)
    elif rule == "brics":
        raw_bonds = list(BRICS.FindBRICSBonds(work))
    else:
        raise ValueError(f"Unsupported decomposition rule: {rule!r}")

    bond_idcs = list(
        {(min(int(b[0][0]), int(b[0][1])), max(int(b[0][0]), int(b[0][1]))) for b in raw_bonds}
    )
    num_break = len(bond_idcs)
    if max_num_cuts is not None:
        num_break = min(max_num_cuts, num_break)

    if random.random() < 0.5 and num_break > 0:
        num_break = random.randint(0, num_break)

    frag_list: tuple[Chem.Mol, ...] = (work,)
    for num_to_cut in range(num_break, 0, -1):
        possible = list(itertools.permutations(bond_idcs, num_to_cut))
        random.shuffle(possible)
        found: tuple[Chem.Mol, ...] | None = None
        for b_tuple in possible[:64]:
            found = _break_mol_with_bonds(work, b_tuple, min_group_size)
            if found is not None:
                break
        if found is not None:
            frag_list = found
            break

    stem_atoms: set[int] = set()
    atom_to_group: dict[int, int] = {}
    for gidx, frag in enumerate(frag_list):
        for atom in frag.GetAtoms():
            if atom.GetSymbol() == "*":
                neigh = list(atom.GetNeighbors())
                if neigh:
                    stem_atoms.add(neigh[0].GetAtomMapNum() - 1)
                    atom_to_group[neigh[0].GetAtomMapNum() - 1] = gidx
            else:
                atom_to_group[atom.GetAtomMapNum() - 1] = gidx

    group_conn: dict[int, list[int]] = {
        gidx: [] for gidx in atom_to_group.values()
    }
    for bond in work.GetBonds():
        g1 = atom_to_group[bond.GetBeginAtom().GetAtomMapNum() - 1]
        g2 = atom_to_group[bond.GetEndAtom().GetAtomMapNum() - 1]
        if g1 != g2:
            group_conn[g1].append(g2)
            group_conn[g2].append(g1)
    group_conn = {k: list(set(v)) for k, v in group_conn.items()}
    return stem_atoms, atom_to_group, group_conn


def sample_connected_trajectory_bfs(graph: dict[int, list[int]]) -> list[int]:
    """Sample a random connected BFS ordering over fragment groups."""
    if not graph:
        return [0]
    start = random.choice(list(graph.keys()))
    traj = [start]
    frontier = set(graph[start])
    visited = {start}
    while len(traj) < len(graph):
        if not frontier:
            frontier = set(graph.keys()).difference(visited)
        curr = random.choice(list(frontier))
        traj.append(curr)
        visited.add(curr)
        frontier = frontier.union(graph.get(curr, [])).difference(visited)
    return traj


def construct_mol(
    atoms: list[str],
    charges: list[int],
    bond_indices: list[tuple[int, int]],
    bond_types: list[Chem.BondType],
    coords: np.ndarray,
    sanitise: bool = True,
) -> Chem.Mol | None:
    """Build an RDKit ``Chem.Mol`` with explicit bonds, charges, and 3D coords."""
    n_atom = len(atoms)
    emol = Chem.EditableMol(Chem.Mol())
    for i in range(n_atom):
        sym = "C" if atoms[i] == "X" else atoms[i]
        a = Chem.Atom(sym)
        a.SetFormalCharge(int(charges[i]))
        emol.AddAtom(a)
    for (u, v), bt in zip(bond_indices, bond_types, strict=True):
        if u != v:
            emol.AddBond(int(u), int(v), bt)
    mol = emol.GetMol()
    try:
        for atom in mol.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
    except Exception:  # noqa: BLE001
        return None

    if sanitise:
        arom_n = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetIsAromatic()
            and a.GetSymbol() == "N"
            and a.GetDegree() == 2
        ]
        # Bound combinatorics on pathological molecules.
        subsets = [
            sub
            for k in range(min(len(arom_n), 6) + 1)
            for sub in itertools.combinations(arom_n, k)
        ]
        for n_idxs in subsets:
            cand = Chem.Mol(mol)
            for idx in n_idxs:
                cand.GetAtomWithIdx(idx).SetNumExplicitHs(1)
            try:
                Chem.SanitizeMol(cand)
            except Exception:  # noqa: BLE001
                continue
            mol = cand
            break
        else:
            return None

    conf = Chem.Conformer(n_atom)
    conf.SetPositions(np.asarray(coords, dtype=np.float64))
    mol.AddConformer(conf)
    return mol


def mol_from_tensor(
    ligand: LigandTensor, sanitise: bool = True
) -> Chem.Mol | None:
    """Reconstruct an RDKit molecule from a :class:`LigandTensor`."""
    lig_cpu: LigandTensor = ligand.to("cpu")  # type: ignore[assignment]
    bond_indices, bond_types = bonds_from_adj(lig_cpu.adjacency)
    mol = construct_mol(
        decode_atoms(lig_cpu.atoms),
        decode_charges(lig_cpu.charges),
        [(int(u), int(v)) for u, v in bond_indices.tolist()],
        decode_bond_types(bond_types),
        lig_cpu.coords.double().numpy(),
        sanitise=sanitise,
    )
    if mol is None and sanitise:
        mol = construct_mol(
            decode_atoms(lig_cpu.atoms),
            decode_charges(lig_cpu.charges),
            [(int(u), int(v)) for u, v in bond_indices.tolist()],
            decode_bond_types(bond_types),
            lig_cpu.coords.double().numpy(),
            sanitise=False,
        )
    return mol


def mols_from_batch(
    batch: LigandBatch, sanitise: bool = True
) -> list[Chem.Mol | None]:
    """Reconstruct RDKit molecules from a :class:`LigandBatch`."""
    return [mol_from_tensor(t, sanitise=sanitise) for t in batch.to_tensors()]


def ligand_tensor_from_rdkit(
    mol: Chem.Mol,
    attachments: torch.Tensor | None = None,
) -> LigandTensor:
    """Convert an RDKit molecule (heavy atoms, with conformer) to LigandTensor."""
    n = mol.GetNumAtoms()
    atoms = encode_atoms([a.GetSymbol() for a in mol.GetAtoms()])
    charges = encode_charges([a.GetFormalCharge() for a in mol.GetAtoms()])
    src, dst, bt = [], [], []
    for bond in mol.GetBonds():
        b_cls = BOND_VOCAB.get(bond.GetBondType(), 1)
        src.append(bond.GetBeginAtomIdx())
        dst.append(bond.GetEndAtomIdx())
        bt.append(b_cls)
    if bt:
        edge_idx = torch.tensor(list(zip(src, dst, strict=True)), dtype=torch.int64)
        edge_t = torch.tensor(bt, dtype=torch.int64)
        adj = adj_from_edges(edge_idx, edge_t, n, symmetric=True)
    else:
        adj = torch.zeros((n, n), dtype=torch.int64)
    if mol.GetNumConformers() > 0:
        coords = torch.as_tensor(
            np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32),
            dtype=torch.float32,
        )
    else:
        coords = torch.zeros((n, 3), dtype=torch.float32)
    if attachments is None:
        attachments = torch.zeros(n, dtype=torch.bool)
    return LigandTensor(
        atoms=atoms,
        charges=charges,
        attachments=attachments.bool(),
        adjacency=adj,
        coords=coords,
    )
