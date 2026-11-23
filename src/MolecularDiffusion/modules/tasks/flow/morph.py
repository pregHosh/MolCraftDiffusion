"""Morph task, graph3d batch adapter, and pocket-conditioned generator."""

from __future__ import annotations

import io
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from ase.data import atomic_numbers as _ASE_ATOMIC_NUMBERS
from rdkit import Chem
from rdkit.Chem import Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold

from MolecularDiffusion.modules.models.morph import (
    DEFAULT_LOSS_WEIGHTS,
    LOSS_GROUPS,
    ChemAtomicData,
    ChemBatch,
    Distributions,
    Interpolator,
    InverseSquaredTimeLossWeighting,
    LossAccumulator,
    MorphDiTBackboneWithHeads,
    MorphFlowLoss,
    RateIntegrator,
    Representation,
    SmoothstepSchedule,
    UnifiedWeightedLoss,
    Vocab,
    build_morph_backbone_with_heads,
    load_pretrained_into_morph_model,
    make_uniform_type_prior,
    project_distributions_to_representation,
    run_morph_sampling,
    sample_prior_graph,
    setup_token_weights,
    uniform_n_atoms_range,
)
from MolecularDiffusion.modules.models.morph.vocab import (
    BOND_IDX_MAP,
    chembatch_from_graphs,
    collate_insertion_targets,
    evaluation_pair,
    iter_geometry,
    make_chem_atomic,
    project_molecule_to_representation,
)
from MolecularDiffusion.modules.tasks.conditional.pocket_generator import (
    PocketGenerator,
)
from MolecularDiffusion.modules.tasks.flow.tabasco import (
    TabascoNodeDistribution,
)
from MolecularDiffusion.modules.tasks.task import Task
from MolecularDiffusion.utils.geom_utils import (
    sample_uniform_rotation_matrices,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Published GEOM explicit-H defaults (raw_download/hf_morph/geom/explicit_h)
GEOM_ATOM_VOCAB: list[str] = [
    "Br",
    "C",
    "Cl",
    "F",
    "H",
    "I",
    "N",
    "O",
    "P",
    "S",
]
GEOM_EDGE_TOKENS: list[str] = ["<NO_BOND>", "1", "2", "3"]
GEOM_CHARGE_TOKENS: list[str] = ["-2", "-1", "0", "1", "2"]
GEOM_ATOM_DIST: list[float] = [
    0.0009399419,
    0.4024649560,
    0.0038200417,
    0.0046220524,
    0.4455429018,
    0.0000174633,
    0.0632230863,
    0.0667590722,
    0.0000751897,
    0.0125353746,
]
GEOM_EDGE_DIST: list[float] = [
    0.9558339715,
    0.0369106568,
    0.0072185327,
    0.0000368054,
]
GEOM_CHARGE_DIST: list[float] = [
    1.29301e-6,
    0.0020575423,
    0.9950409532,
    0.0029000416,
    1.64495e-7,
]
GEOM_N_ATOMS_DIST: list[float] = [
    0.0,
    0.0,
    0.0,
    1.771274e-7,
    0.0,
    3.542548e-7,
    3.542548e-7,
    3.542548e-7,
    1.239892e-6,
    2.834038e-6,
    8.502115e-6,
    4.782440e-6,
    1.558721e-5,
    3.648824e-5,
    4.977280e-5,
    6.004619e-5,
    7.350787e-5,
    1.101732e-4,
    1.969657e-4,
    2.679937e-4,
    3.774585e-4,
    5.579513e-4,
    9.449747e-4,
    1.283997e-3,
    2.041748e-3,
    2.648586e-3,
    3.803457e-3,
    4.636487e-3,
    6.434684e-3,
    8.230401e-3,
    1.023300e-2,
    1.214191e-2,
    1.493060e-2,
    1.778217e-2,
    2.023716e-2,
    2.391680e-2,
    2.676625e-2,
    2.815670e-2,
    3.154657e-2,
    3.363773e-2,
    3.449538e-2,
    3.702193e-2,
    3.860350e-2,
    3.938251e-2,
    4.004160e-2,
    3.986890e-2,
    4.040772e-2,
    3.973729e-2,
    3.794636e-2,
    3.651163e-2,
    3.570268e-2,
    3.375287e-2,
    3.189923e-2,
    3.049000e-2,
    2.852035e-2,
    2.656574e-2,
    2.402131e-2,
    2.276406e-2,
    2.050799e-2,
    1.766757e-2,
    1.609362e-2,
    1.404301e-2,
    1.241344e-2,
    1.003639e-2,
    9.312295e-3,
    7.565111e-3,
    5.838650e-3,
    5.072043e-3,
    4.129017e-3,
    3.077234e-3,
    2.976095e-3,
    2.396711e-3,
]
GEOM_COORDINATE_STD: float = 2.4406259059906006

DEFAULT_POCKET_ATOM_TOKENS: list[str] = ["C", "N", "O", "S"]


def _normalize_simplex(vec: Sequence[float] | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(vec, dtype=torch.float32).flatten()
    total = t.sum()
    if float(total.item()) <= 0.0:
        return torch.ones_like(t) / max(t.numel(), 1)
    return t / total


def parse_pocket_pdb(pdb_path: str | Path) -> dict[str, Any]:
    """Parse heavy ATOM/HETATM coordinates and elements from a PDB file."""
    positions: list[tuple[float, float, float]] = []
    elements: list[str] = []
    with Path(pdb_path).open(encoding="utf-8") as handle:
        for line in handle:
            record = line[:6].strip()
            if record not in ("ATOM", "HETATM"):
                continue
            elem = line[76:78].strip().capitalize()
            if not elem:
                atom_name = line[12:16].strip()
                alpha = "".join(ch for ch in atom_name if ch.isalpha())
                elem = alpha[:1].upper() if alpha else ""
            if not elem or elem in ("H", "D"):
                continue
            positions.append(
                (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )
            )
            elements.append(elem)
    if not positions:
        msg = f"No heavy atoms found in pocket PDB: {pdb_path}"
        raise ValueError(msg)
    pos_np = np.asarray(positions, dtype=np.float32)
    return {"pos": pos_np, "elem": elements}


def _prepare_scaffold_mol(
    mol: Chem.Mol,
    *,
    explicit_hydrogens: bool = True,
    kekulize: bool = True,
) -> Chem.Mol:
    mol_copy = Chem.Mol(mol)
    has_explicit_h = any(
        atom.GetAtomicNum() == 1 for atom in mol_copy.GetAtoms()
    ) or (
        mol_copy.HasProp("implicit_hydrogens")
        and mol_copy.GetProp("implicit_hydrogens") == "0"
    )
    try:
        if explicit_hydrogens:
            if not has_explicit_h:
                Chem.SanitizeMol(mol_copy)
                mol_copy = Chem.AddHs(mol_copy, addCoords=True)
                if kekulize:
                    Chem.Kekulize(mol_copy, clearAromaticFlags=True)
            else:
                if kekulize and any(
                    b.GetIsAromatic() for b in mol_copy.GetBonds()
                ):
                    Chem.SanitizeMol(mol_copy)
                    Chem.Kekulize(mol_copy, clearAromaticFlags=True)
                for atom in mol_copy.GetAtoms():
                    atom.UpdatePropertyCache(strict=False)
        else:
            mol_copy = Chem.RemoveAllHs(mol_copy)
            if kekulize:
                Chem.SanitizeMol(mol_copy)
                Chem.Kekulize(mol_copy, clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        for atom in mol_copy.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
    return mol_copy


def _read_scaffold_mol(
    sdf_path: str | Path,
    *,
    mol_index: int = 0,
    explicit_hydrogens: bool = True,
    kekulize: bool = True,
) -> Chem.Mol:
    supplier = Chem.ForwardSDMolSupplier(
        str(sdf_path), sanitize=False, removeHs=False
    )
    chosen: Chem.Mol | None = None
    for idx, mol in enumerate(supplier):
        if idx == mol_index:
            chosen = mol
            break
    if chosen is None:
        msg = f"Could not read molecule index {mol_index} from {sdf_path}"
        raise ValueError(msg)
    return _prepare_scaffold_mol(
        chosen, explicit_hydrogens=explicit_hydrogens, kekulize=kekulize
    )


def _rdkit_mol_to_chem_atomic(
    mol: Chem.Mol, vocab: Vocab, coordinate_std: float = 1.0
) -> ChemAtomicData:
    atoms = list(mol.GetAtoms())
    atom_map = {sym: idx for idx, sym in enumerate(vocab.atom_tokens)}
    charge_map = {tok: idx for idx, tok in enumerate(vocab.charge_tokens)}
    neutral_idx = charge_map.get("0", 0)
    edge_map = {tok: idx for idx, tok in enumerate(vocab.edge_tokens)}

    atom_types = torch.tensor(
        [atom_map[a.GetSymbol()] for a in atoms], dtype=torch.long
    )
    charge_types = torch.tensor(
        [
            charge_map.get(str(a.GetFormalCharge()), neutral_idx)
            for a in atoms
        ],
        dtype=torch.long,
    )
    pos = (
        torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
        / float(coordinate_std)
    )

    rows: list[int] = []
    cols: list[int] = []
    edge_types: list[int] = []
    for bond in mol.GetBonds():
        b_code = BOND_IDX_MAP.get(bond.GetBondType(), 1)
        tok = str(b_code)
        e_idx = edge_map.get(tok, edge_map.get("1", 1))
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rows.extend([i, j])
        cols.extend([j, i])
        edge_types.extend([e_idx, e_idx])
    edge_index = (
        torch.tensor([rows, cols], dtype=torch.long)
        if rows
        else torch.empty((2, 0), dtype=torch.long)
    )
    return make_chem_atomic(
        x=pos,
        a=atom_types,
        c=charge_types,
        e=torch.tensor(edge_types, dtype=torch.long),
        edge_index=edge_index,
    )


class Graph3DToMorphBatchAdapter:
    """Task-side adapter between canonical ``graph3d`` batches and Morph."""

    def __init__(self, vocab: Vocab, coordinate_std: float = 1.0) -> None:
        """Build atomic-number, formal-charge, and bond lookup tables."""
        self.vocab = vocab
        self.coordinate_std = float(coordinate_std)

        max_z = 120
        z_lookup = torch.full((max_z,), -1, dtype=torch.long)
        for idx, sym in enumerate(vocab.atom_tokens):
            z_val = int(_ASE_ATOMIC_NUMBERS[sym])
            z_lookup[z_val] = idx
        self.z_lookup = z_lookup

        self.charge_vals = [int(c) for c in vocab.charge_tokens]
        self.charge_min = min(self.charge_vals)
        self.charge_max = max(self.charge_vals)
        span = self.charge_max - self.charge_min + 1
        charge_lookup = torch.full((span,), 0, dtype=torch.long)
        neutral_idx = (
            vocab.charge_tokens.index("0")
            if "0" in vocab.charge_tokens
            else 0
        )
        charge_lookup.fill_(neutral_idx)
        for idx, val in enumerate(self.charge_vals):
            charge_lookup[val - self.charge_min] = idx
        self.charge_lookup = charge_lookup

        # Canonical graph3d bond classes: 0=none, 1=S, 2=D, 3=T, 4=AROMATIC
        bond_lookup = torch.zeros(5, dtype=torch.long)
        for cls_id in range(1, 5):
            tok = str(cls_id)
            if tok in vocab.edge_tokens:
                bond_lookup[cls_id] = vocab.edge_tokens.index(tok)
            elif cls_id == 4 and "2" in vocab.edge_tokens:
                bond_lookup[cls_id] = vocab.edge_tokens.index("1")
        self.bond_lookup = bond_lookup

        edge_to_canon = torch.zeros(len(vocab.edge_tokens), dtype=torch.long)
        for idx, tok in enumerate(vocab.edge_tokens):
            if tok != "<NO_BOND>" and tok.isdigit():
                edge_to_canon[idx] = int(tok)
        self.edge_to_canonical = edge_to_canon

    def pyg_batch_to_graphs(
        self,
        batch: Any,
        *,
        coordinate_std: float | None = None,
        to_cpu: bool = False,
    ) -> list[ChemAtomicData]:
        """Convert a ``graph3d`` batch dict or PyG ``Batch``/``Data``."""
        outer = batch if isinstance(batch, Mapping) else None
        pyg = (
            outer["graph"]
            if outer is not None and "graph" in outer
            else batch
        )
        if to_cpu and hasattr(pyg, "to"):
            pyg = pyg.to("cpu")

        cstd = (
            self.coordinate_std
            if coordinate_std is None
            else float(coordinate_std)
        )
        pos_raw = pyg.pos.detach().cpu() if to_cpu else pyg.pos
        pos_all = pos_raw.float() / cstd
        dev = pos_all.device
        z_all = pyg.z.to(device=dev, dtype=torch.long)
        fc_all = (
            pyg.fc.to(device=dev, dtype=torch.long)
            if hasattr(pyg, "fc") and pyg.fc is not None
            else torch.zeros_like(z_all)
        )
        batch_vec = (
            pyg.batch.to(device=dev, dtype=torch.long)
            if hasattr(pyg, "batch") and pyg.batch is not None
            else torch.zeros(pos_all.shape[0], dtype=torch.long, device=dev)
        )
        num_graphs = (
            int(pyg.num_graphs)
            if hasattr(pyg, "num_graphs")
            else (int(batch_vec.max().item()) + 1 if batch_vec.numel() else 0)
        )

        z_lookup = self.z_lookup.to(dev)
        atom_all = z_lookup[z_all]
        if bool((atom_all < 0).any()):
            bad_z = sorted(set(z_all[atom_all < 0].detach().cpu().tolist()))
            msg = (
                f"Atomic numbers {bad_z} are absent from Morph atom_vocab "
                f"{self.vocab.atom_tokens}"
            )
            raise ValueError(msg)

        clamped_fc = fc_all.clamp(self.charge_min, self.charge_max)
        charge_all = self.charge_lookup.to(dev)[clamped_fc - self.charge_min]

        bond_index = (
            pyg.bond_index.to(device=dev, dtype=torch.long)
            if hasattr(pyg, "bond_index") and pyg.bond_index is not None
            else torch.empty((2, 0), dtype=torch.long, device=dev)
        )
        bond_type = (
            pyg.bond_type.to(device=dev, dtype=torch.long)
            if hasattr(pyg, "bond_type") and pyg.bond_type is not None
            else torch.empty((0,), dtype=torch.long, device=dev)
        )
        bond_mapped = self.bond_lookup.to(dev)[bond_type.clamp(0, 4)]

        node_counts = torch.bincount(batch_vec, minlength=num_graphs)
        offsets = node_counts.cumsum(0) - node_counts
        bond_graph = (
            batch_vec[bond_index[0]]
            if bond_index.numel() > 0
            else torch.empty((0,), dtype=torch.long, device=dev)
        )

        smiles_list = (
            outer.get("smiles", getattr(pyg, "smiles", None))
            if outer is not None
            else getattr(pyg, "smiles", None)
        )
        logp_attr = (
            outer.get("logp", getattr(pyg, "logp", None))
            if outer is not None
            else getattr(pyg, "logp", None)
        )
        keep_attr = (
            outer.get("keep_mask", getattr(pyg, "keep_mask", None))
            if outer is not None
            else getattr(pyg, "keep_mask", None)
        )
        if isinstance(keep_attr, torch.Tensor):
            keep_attr = keep_attr.detach().to(device=dev)

        graphs: list[ChemAtomicData] = []
        for g_idx in range(num_graphs):
            n_nodes = int(node_counts[g_idx].item())
            start = int(offsets[g_idx].item())
            end = start + n_nodes
            pos_g = pos_all[start:end]
            atom_g = atom_all[start:end]
            chg_g = charge_all[start:end]

            if bond_index.numel() > 0:
                b_sel = bond_graph == g_idx
                b_idx_local = bond_index[:, b_sel] - start
                b_val = bond_mapped[b_sel]
                sym_edges = torch.cat(
                    [b_idx_local, b_idx_local.flip(0)], dim=1
                )
                sym_types = torch.cat([b_val, b_val], dim=0)
                if sym_edges.numel() > 0:
                    perm = (
                        sym_edges[0] * max(n_nodes, 1) + sym_edges[1]
                    ).argsort()
                    sym_edges = sym_edges[:, perm]
                    sym_types = sym_types[perm]
            else:
                sym_edges = torch.empty((2, 0), dtype=torch.long, device=dev)
                sym_types = torch.empty((0,), dtype=torch.long, device=dev)

            smi = (
                smiles_list[g_idx]
                if isinstance(smiles_list, (list, tuple))
                and g_idx < len(smiles_list)
                else None
            )
            graph = make_chem_atomic(
                x=pos_g,
                a=atom_g,
                c=chg_g,
                e=sym_types,
                edge_index=sym_edges,
                smiles=smi,
            )
            if logp_attr is not None:
                if isinstance(logp_attr, torch.Tensor):
                    lp_t = (
                        logp_attr[g_idx]
                        if logp_attr.ndim > 0
                        else logp_attr
                    )
                    lp_tensor = lp_t.detach().to(
                        device=dev, dtype=torch.float32
                    )
                elif isinstance(logp_attr, (list, tuple)):
                    lp_tensor = torch.tensor(
                        float(logp_attr[g_idx]),
                        dtype=torch.float32,
                        device=dev,
                    )
                else:
                    lp_tensor = torch.tensor(
                        float(logp_attr), dtype=torch.float32, device=dev
                    )
                graph.add_system_property("logp", lp_tensor.reshape(1))
            if keep_attr is not None and isinstance(keep_attr, torch.Tensor):
                graph.add_node_property("keep_mask", keep_attr[start:end])
            graphs.append(graph)
        return graphs

    def chembatch_to_platform_outputs(
        self, chem_batch: ChemBatch
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Convert sampled ``ChemBatch`` to padded platform tensors + bonds."""
        graphs = chem_batch.to_data_list()
        bsz = len(graphs)
        n_atom_types = len(self.vocab.atom_tokens)
        dev = chem_batch.device
        max_n = max((g.num_nodes for g in graphs), default=1)
        max_n = max(max_n, 1)

        one_hot = torch.zeros(
            (bsz, max_n, n_atom_types), dtype=torch.float32, device=dev
        )
        charges = torch.zeros((bsz, max_n, 1), dtype=torch.long, device=dev)
        coords = torch.zeros((bsz, max_n, 3), dtype=torch.float32, device=dev)
        node_mask = torch.zeros(
            (bsz, max_n, 1), dtype=torch.float32, device=dev
        )
        bond_types = torch.zeros(
            (bsz, max_n, max_n), dtype=torch.long, device=dev
        )

        charge_vals_t = torch.tensor(
            self.charge_vals, dtype=torch.long, device=dev
        )
        edge_to_canon = self.edge_to_canonical.to(dev)

        for b_idx, graph in enumerate(graphs):
            n = graph.num_nodes
            if n == 0:
                continue
            one_hot[b_idx, :n] = F.one_hot(
                graph.atom_types.long(), num_classes=n_atom_types
            ).float()
            if graph.charge_types is not None:
                charges[b_idx, :n, 0] = charge_vals_t[
                    graph.charge_types.long()
                ]
            coords[b_idx, :n] = graph.positions.float()
            node_mask[b_idx, :n, 0] = 1.0

            if (
                graph.edge_index is not None
                and graph.edge_types is not None
                and graph.edge_index.numel() > 0
            ):
                rows, cols = graph.edge_index
                canon_e = edge_to_canon[graph.edge_types.long()]
                bond_types[b_idx, rows, cols] = canon_e
                bond_types[b_idx, cols, rows] = canon_e
                bond_types[b_idx].fill_diagonal_(0)

        return one_hot, charges, coords, node_mask, bond_types


def _distributions_from_graph3d_stats(
    train_set: Any,
    vocab: Vocab,
    fallback_coordinate_std: float,
) -> tuple[Distributions, dict[int, int]] | None:
    """Derive Morph ``Distributions`` from ``train_set.graph3d_stats``."""
    stats = getattr(train_set, "graph3d_stats", None)
    if stats is None and hasattr(train_set, "dataset"):
        stats = getattr(train_set.dataset, "graph3d_stats", None)
    if stats is None:
        return None

    ds_vocab = getattr(train_set, "atom_vocab", None)
    if ds_vocab is None and hasattr(train_set, "dataset"):
        ds_vocab = getattr(train_set.dataset, "atom_vocab", None)

    atom_counts = torch.zeros(len(vocab.atom_tokens), dtype=torch.float64)
    raw_atom_counts = getattr(
        stats, "atom_type_counts", getattr(stats, "atom_counts", None)
    )
    if raw_atom_counts is not None:
        eff_vocab = (
            ds_vocab
            if ds_vocab is not None
            else (
                vocab.atom_tokens
                if len(raw_atom_counts) == len(vocab.atom_tokens)
                else None
            )
        )
        if eff_vocab is not None:
            for ds_idx, cnt in enumerate(raw_atom_counts):
                if (
                    ds_idx < len(eff_vocab)
                    and eff_vocab[ds_idx] in vocab.atom_tokens
                ):
                    m_idx = vocab.atom_tokens.index(eff_vocab[ds_idx])
                    atom_counts[m_idx] += float(cnt)
    atom_dist = _normalize_simplex(atom_counts.float())

    edge_counts = torch.zeros(len(vocab.edge_tokens), dtype=torch.float64)
    raw_bond_counts = getattr(
        stats, "bond_type_counts", getattr(stats, "bond_counts", None)
    )
    if raw_bond_counts is not None:
        for cls_id, cnt in enumerate(raw_bond_counts):
            tok = "<NO_BOND>" if cls_id == 0 else str(cls_id)
            if tok in vocab.edge_tokens:
                edge_counts[vocab.edge_tokens.index(tok)] += float(cnt)
    edge_dist = _normalize_simplex(edge_counts.float())

    charge_counts = torch.zeros(len(vocab.charge_tokens), dtype=torch.float64)
    raw_charge_counts = getattr(stats, "charge_counts", None)
    if isinstance(raw_charge_counts, Mapping):
        for key_c, per_chg in raw_charge_counts.items():
            if isinstance(per_chg, Mapping):
                for raw_c, cnt in per_chg.items():
                    tok = str(int(raw_c))
                    if tok in vocab.charge_tokens:
                        charge_counts[
                            vocab.charge_tokens.index(tok)
                        ] += float(cnt)
            else:
                tok = str(int(key_c))
                if tok in vocab.charge_tokens:
                    charge_counts[
                        vocab.charge_tokens.index(tok)
                    ] += float(per_chg)
    if float(charge_counts.sum().item()) <= 0.0 and "0" in vocab.charge_tokens:
        charge_counts[vocab.charge_tokens.index("0")] = 1.0
    charge_dist = _normalize_simplex(charge_counts.float())

    n_nodes_hist: dict[int, int] = {}
    raw_n_nodes = getattr(
        stats, "n_atoms_hist", getattr(stats, "n_nodes", None)
    )
    if isinstance(raw_n_nodes, Mapping):
        n_nodes_hist = {
            int(k): int(v) for k, v in raw_n_nodes.items() if int(v) > 0
        }
    if n_nodes_hist:
        max_n = max(n_nodes_hist)
        n_atoms_dist = torch.zeros(max_n + 1, dtype=torch.float32)
        for k, v in n_nodes_hist.items():
            n_atoms_dist[k] = float(v)
        n_atoms_dist = _normalize_simplex(n_atoms_dist)
    else:
        n_atoms_dist = _normalize_simplex(GEOM_N_ATOMS_DIST)

    cstd = _estimate_coordinate_std(train_set, fallback_coordinate_std)

    return (
        Distributions(
            atom_type_distribution=atom_dist,
            edge_type_distribution=edge_dist,
            charge_type_distribution=charge_dist,
            n_atoms_distribution=n_atoms_dist,
            coordinate_std=cstd,
        ),
        n_nodes_hist,
    )


def _estimate_coordinate_std(
    train_set: Any,
    fallback_coordinate_std: float,
    max_samples: int = 256,
) -> float:
    """Estimate centered coordinate standard deviation from ``train_set``."""
    cstd = float(fallback_coordinate_std)
    try:
        n_est = min(len(train_set), max_samples)
        if n_est > 0:
            sq_sum = 0.0
            n_scalars = 0
            for idx in range(n_est):
                item = train_set[idx]
                graph_item = (
                    item["graph"]
                    if isinstance(item, Mapping) and "graph" in item
                    else item
                )
                pos = (
                    graph_item.get("pos")
                    if isinstance(graph_item, Mapping)
                    else getattr(graph_item, "pos", None)
                )
                if isinstance(pos, torch.Tensor) and pos.numel() > 0:
                    pos_cpu = pos.detach().cpu().double()
                    centered = pos_cpu - pos_cpu.mean(dim=0)
                    sq_sum += float(centered.square().sum().item())
                    n_scalars += int(centered.numel())
            if n_scalars > 1:
                cstd = float(np.sqrt(sq_sum / (n_scalars - 1)))
    except Exception:  # noqa: BLE001
        pass
    return cstd


class _ClampedScheduleRate:
    """Deepcopy-safe schedule-rate callable for ``LossAccumulator``."""

    def __init__(
        self, schedule: SmoothstepSchedule, clamp_max: float = 100.0
    ) -> None:
        self.schedule = schedule
        self.clamp_max = float(clamp_max)

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return self.schedule.rate(t).clamp(max=self.clamp_max)


class MorphTask(Task):
    """MolCraft ``Task`` binding Morph DiT to jump-flow training & sampling."""

    atom_type_distribution: torch.Tensor
    edge_type_distribution: torch.Tensor
    charge_type_distribution: torch.Tensor
    n_atoms_distribution: torch.Tensor
    coordinate_std_buf: torch.Tensor
    atom_type_weights: torch.Tensor
    edge_token_weights: torch.Tensor
    charge_token_weights: torch.Tensor

    def __init__(  # noqa: PLR0913
        self,
        *,
        model: MorphDiTBackboneWithHeads,
        vocab: Vocab,
        distributions: Distributions,
        task_type: str = "diffusion_morph",
        conditioning_mode: str = "none",
        representation: str = "molecule",
        insertion_head_mode: str = "unimodal",
        num_integration_steps: int = 100,
        time_strategy: str = "log",
        time_beta_alpha: float = 2.0,
        time_beta_beta: float = 1.0,
        sample_time_strategy: str = "linear",
        move_noise_scale: float = 0.5,
        ins_noise_scale: float = 0.65,
        jitter_scale: float = 0.1,
        renoise_insertions: bool = True,
        exact_schedule_integration: bool = True,
        del_shift: float = 0.8,
        ins_shift: float = 0.8,
        sub_shift: float = 1.5,
        sub_e_shift: float = 1.5,
        optimal_transport: str = "equivariant",
        pre_align_iters: int = 2,
        c_move: float = 1.0,
        c_sub: float = 0.0,
        c_ins: float = 6.125,
        c_del: float = 6.125,
        n_atoms_strategy: str = "uniform",
        uniform_n_atoms_padding: int = 5,
        prior_min_atoms: int | None = None,
        prior_max_atoms: int | None = None,
        max_atoms: int | None = None,
        rotate: bool = True,
        allow_charged: bool = True,
        loss_weights: Mapping[str, float] | None = None,
        use_learnable_loss_weights: bool = False,
        use_time_weights: bool = False,
        type_loss_token_weights: str = "uniform",
        weight_alpha: float = 0.4,
        pretrained_ckpt: str | None = None,
        pretrained_prefer_ema: bool = True,
        freeze_pretrained_backbone: bool = False,
        freeze_output_heads: bool | None = None,
        freeze_keep_positions: bool = False,
        freeze_keep_charges: bool = False,
        exclude_scaffold_from_sub_loss: bool = False,
        exclude_scaffold_from_x_loss: bool = False,
        insertion_assignment: str = "nearest",
        sdf_output_path: str | None = None,
        target_values_path: str | None = None,
        scaffold_sdf_path: str | None = None,
        scaffold_mol_index: int | None = None,
        pocket_atom_tokens: Sequence[str] | None = None,
    ) -> None:
        """Initialize MorphTask, model, schedules, losses, and buffers."""
        super().__init__()
        self.task_type = task_type
        self.conditioning_mode = conditioning_mode.lower()
        self.representation = Representation(representation)
        self.insertion_head_mode = insertion_head_mode
        self.vocab = vocab
        self.atom_vocab = list(vocab.atom_tokens)
        self.pocket_vocab = Vocab(
            atom_tokens=list(pocket_atom_tokens or DEFAULT_POCKET_ATOM_TOKENS),
            edge_tokens=["<NO_BOND>"],
            charge_tokens=["0"],
        )

        # Keep self.model as the exact DiTBackboneWithHeads module so
        # state_dict keys are task.model.<embedding_backbone|backbone|...>.
        self.model = model
        self.model.fm_num_timesteps = int(num_integration_steps)
        self.model.time_strategy = str(time_strategy)
        self.model.renoise_insertions = bool(renoise_insertions)
        self.model.exact_schedule_integration = bool(
            exact_schedule_integration
        )
        self.model.ins_noise_scale = float(ins_noise_scale)
        resolved_max_atoms = (
            int(max_atoms)
            if max_atoms is not None
            else len(distributions.n_atoms_distribution) + 10
        )
        self.model.max_atoms = resolved_max_atoms

        # Register empirical dataset distributions as task-level buffers so
        # checkpoints stay self-contained at inference time without DataModule.
        self.register_buffer(
            "atom_type_distribution",
            distributions.atom_type_distribution.float().clone(),
        )
        self.register_buffer(
            "edge_type_distribution",
            distributions.edge_type_distribution.float().clone(),
        )
        self.register_buffer(
            "charge_type_distribution",
            distributions.charge_type_distribution.float().clone(),
        )
        self.register_buffer(
            "n_atoms_distribution",
            distributions.n_atoms_distribution.float().clone(),
        )
        self.register_buffer(
            "coordinate_std_buf",
            torch.tensor(
                float(distributions.coordinate_std), dtype=torch.float32
            ),
        )

        self.type_loss_token_weights = str(type_loss_token_weights)
        self.weight_alpha = float(weight_alpha)
        proj_empirical = project_distributions_to_representation(
            distributions, vocab, self.representation
        )
        atom_w, edge_w, charge_w = setup_token_weights(
            vocab,
            proj_empirical,
            weight_alpha=self.weight_alpha,
            type_loss_token_weights=self.type_loss_token_weights,
        )
        self.register_buffer("atom_type_weights", atom_w.float())
        self.register_buffer("edge_token_weights", edge_w.float())
        self.register_buffer("charge_token_weights", charge_w.float())

        self.del_schedule = SmoothstepSchedule(shift=float(del_shift))
        self.ins_schedule = SmoothstepSchedule(shift=float(ins_shift))
        self.sub_schedule = SmoothstepSchedule(shift=float(sub_shift))
        self.sub_e_schedule = SmoothstepSchedule(shift=float(sub_e_shift))

        self.move_noise_scale = float(move_noise_scale)
        self.ins_noise_scale = float(ins_noise_scale)
        self.jitter_scale = float(jitter_scale)
        self.optimal_transport = str(optimal_transport)
        self.pre_align_iters = int(pre_align_iters)
        self.c_move = float(c_move)
        self.c_sub = float(c_sub)
        self.c_ins = float(c_ins)
        self.c_del = float(c_del)
        self.insertion_assignment = str(insertion_assignment)
        self.n_atoms_strategy = str(n_atoms_strategy)
        self.uniform_n_atoms_padding = int(uniform_n_atoms_padding)
        self.prior_min_atoms = prior_min_atoms
        self.prior_max_atoms = prior_max_atoms
        self.rotate = bool(rotate)
        self.allow_charged = bool(allow_charged)
        self.sample_time_strategy = str(sample_time_strategy)
        self.time_beta_alpha = float(time_beta_alpha)
        self.time_beta_beta = float(time_beta_beta)

        self.freeze_keep_positions = bool(freeze_keep_positions)
        self.freeze_keep_charges = bool(freeze_keep_charges)

        lw_dict = dict(DEFAULT_LOSS_WEIGHTS)
        if loss_weights is not None:
            for k, v in loss_weights.items():
                lw_dict[str(k)] = float(v)
        self.loss_weight_wrapper = UnifiedWeightedLoss(
            manual_weights=lw_dict,
            component_keys=list(lw_dict.keys()),
            use_learnable=bool(use_learnable_loss_weights),
        )

        if use_time_weights:
            tw_fns = {
                "x": InverseSquaredTimeLossWeighting(clamp_max=100.0),
                "c": _ClampedScheduleRate(self.sub_schedule, clamp_max=100.0),
                "ins": _ClampedScheduleRate(
                    self.ins_schedule, clamp_max=100.0
                ),
                "del": _ClampedScheduleRate(
                    self.del_schedule, clamp_max=100.0
                ),
                "sub": _ClampedScheduleRate(
                    self.sub_schedule, clamp_max=100.0
                ),
            }
        else:
            tw_fns = {
                "x": InverseSquaredTimeLossWeighting(clamp_max=100.0),
                "c": _ClampedScheduleRate(self.sub_schedule, clamp_max=100.0),
            }
        self.loss_accumulator = LossAccumulator(
            self.loss_weight_wrapper, LOSS_GROUPS, tw_fns
        )
        self.flow_loss = MorphFlowLoss(
            representation=self.representation,
            insertion_head_mode=self.insertion_head_mode,
            exclude_scaffold_from_sub_loss=bool(
                exclude_scaffold_from_sub_loss
            ),
            exclude_scaffold_from_x_loss=bool(exclude_scaffold_from_x_loss),
            freeze_keep_charges=bool(freeze_keep_charges),
        )

        self.model.initialize_output_priors(proj_empirical)

        self._loaded_pretrained = bool(pretrained_ckpt)
        if pretrained_ckpt:
            load_pretrained_into_morph_model(
                self.model,
                pretrained_ckpt,
                prefer_ema=bool(pretrained_prefer_ema),
                strict=False,
            )
        if freeze_pretrained_backbone:
            self.model.freeze_pretrained()
        if freeze_output_heads is None:
            freeze_output_heads = freeze_pretrained_backbone
        if freeze_pretrained_backbone or freeze_output_heads:
            self.model.set_output_heads_trainable(not freeze_output_heads)

        # Platform generation seams
        self.prop_dist_model = None
        if self.conditioning_mode in {
            "logp",
            "atom_count",
            "fourier_atom_count",
            "scalar_atom_count",
        }:
            self.condition: list[str] = [self.conditioning_mode]
        else:
            self.condition = []

        self.sdf_output_path = sdf_output_path
        self.target_values_path = target_values_path
        self.scaffold_sdf_path = scaffold_sdf_path
        self.scaffold_mol_index = scaffold_mol_index
        self.last_bond_types: torch.Tensor | None = None
        self.last_sampled_chembatch: ChemBatch | None = None

        # Multi-batch generation cursors and fresh sidecar state (ADVISE 3)
        self._sdf_initialized = False
        self._target_cursor = 0
        self._scaffold_cursor = 0
        self._loaded_target_values: list[float] | None = None
        self._loaded_scaffolds: list[Chem.Mol] | None = None
        if self.sdf_output_path and os.path.exists(self.sdf_output_path):
            try:
                os.remove(self.sdf_output_path)
            except OSError:
                pass

        self.adapter = Graph3DToMorphBatchAdapter(
            vocab=self.vocab,
            coordinate_std=float(distributions.coordinate_std),
        )
        self._sync_runtime_objects()

    @property
    def device(self) -> torch.device:
        """Return device of model parameters."""
        return next(self.model.parameters()).device

    @property
    def n_node_dist(self) -> dict[int, float]:
        """Return ``{n_atoms: weight}`` histogram for ``GenerativeFactory``."""
        return self.node_dist_model.n_node_dist

    @n_node_dist.setter
    def n_node_dist(self, value: Mapping[int, float] | None) -> None:
        """Update ``node_dist_model`` from a ``{n_atoms: count}`` mapping."""
        if isinstance(value, Mapping) and value:
            hist = {
                int(k): max(1, int(round(float(v))))
                for k, v in value.items()
                if float(v) > 0.0 and int(k) >= 1
            }
            if hist:
                self.node_dist_model = TabascoNodeDistribution(
                    {"num_atoms_histogram": hist}
                )

    def preprocess(
        self,
        train_set: Any = None,
        valid_set: Any = None,
        test_set: Any = None,
    ) -> None:
        """Refresh empirical stats and ``coordinate_std_buf`` (seam S15)."""
        del valid_set, test_set
        if self._loaded_pretrained or train_set is None:
            return
        fallback_cstd = float(self.coordinate_std_buf.detach().cpu().item())
        from_stats = _distributions_from_graph3d_stats(
            train_set, self.vocab, fallback_cstd
        )
        if from_stats is not None:
            dist = from_stats[0]
            dev = self.atom_type_distribution.device
            self.atom_type_distribution.copy_(
                dist.atom_type_distribution.to(device=dev)
            )
            self.edge_type_distribution.copy_(
                dist.edge_type_distribution.to(device=dev)
            )
            self.charge_type_distribution.copy_(
                dist.charge_type_distribution.to(device=dev)
            )
            incoming_n = dist.n_atoms_distribution.to(device=dev)
            if incoming_n.shape != self.n_atoms_distribution.shape:
                self.n_atoms_distribution = incoming_n.clone()
            else:
                self.n_atoms_distribution.copy_(incoming_n)
            self.coordinate_std_buf.fill_(float(dist.coordinate_std))

            proj_emp = project_distributions_to_representation(
                dist, self.vocab, self.representation
            )
            atom_w, edge_w, charge_w = setup_token_weights(
                self.vocab,
                proj_emp,
                weight_alpha=float(self.weight_alpha),
                type_loss_token_weights=str(self.type_loss_token_weights),
            )
            self.atom_type_weights.copy_(atom_w.to(device=dev))
            self.edge_token_weights.copy_(edge_w.to(device=dev))
            self.charge_token_weights.copy_(charge_w.to(device=dev))
            self.model.initialize_output_priors(proj_emp)
        else:
            cstd = _estimate_coordinate_std(train_set, fallback_cstd)
            self.coordinate_std_buf.fill_(float(cstd))
        self._sync_runtime_objects()

    def reset_generation_cursors(self) -> None:
        """Reset multi-batch cursors and SDF truncation flag."""
        self._sdf_initialized = False
        self._target_cursor = 0
        self._scaffold_cursor = 0

    def _current_distributions(self) -> Distributions:
        return Distributions(
            atom_type_distribution=self.atom_type_distribution.detach().cpu(),
            edge_type_distribution=self.edge_type_distribution.detach().cpu(),
            charge_type_distribution=(
                self.charge_type_distribution.detach().cpu()
            ),
            n_atoms_distribution=self.n_atoms_distribution.detach().cpu(),
            coordinate_std=float(
                self.coordinate_std_buf.detach().cpu().item()
            ),
        )

    def _sync_runtime_objects(self) -> None:
        emp = self._current_distributions()
        self.distributions = emp
        self.prior_distributions = make_uniform_type_prior(
            emp, self.vocab, self.representation
        )
        self.adapter.coordinate_std = emp.coordinate_std

        hist = {
            idx: max(1, int(round(float(prob) * 100000)))
            for idx, prob in enumerate(emp.n_atoms_distribution.tolist())
            if prob > 0.0 and idx >= 1
        }
        if not hist:
            hist = {16: 1}
        self.node_dist_model = TabascoNodeDistribution(
            {"num_atoms_histogram": hist}
        )

        self.interpolator = Interpolator(
            distributions=self.prior_distributions,
            optimal_transport=self.optimal_transport,
            move_noise_scale=self.move_noise_scale,
            ins_noise_scale=float(self.model.ins_noise_scale),
            ins_schedule=self.ins_schedule,
            del_schedule=self.del_schedule,
            sub_schedule=self.sub_schedule,
            sub_e_schedule=self.sub_e_schedule,
            c_move=self.c_move,
            c_sub=self.c_sub,
            c_ins=self.c_ins,
            c_del=self.c_del,
            pre_align_iters=self.pre_align_iters,
            noise_distributions=project_distributions_to_representation(
                emp, self.vocab, self.representation
            ),
            jitter_scale=self.jitter_scale,
            insertion_assignment=self.insertion_assignment,
        )
        self.integrator = RateIntegrator(
            vocab=self.vocab,
            distributions=self.prior_distributions,
            insertion_head_mode=self.insertion_head_mode,
            num_integration_steps=int(self.model.fm_num_timesteps),
            time_strategy=str(self.model.time_strategy),
            time_beta_alpha=self.time_beta_alpha,
            time_beta_beta=self.time_beta_beta,
            ins_noise_scale=float(self.model.ins_noise_scale),
            renoise_insertions=bool(self.model.renoise_insertions),
            exact_schedule_integration=bool(
                self.model.exact_schedule_integration
            ),
            del_schedule=self.del_schedule,
            ins_schedule=self.ins_schedule,
            sub_schedule=self.sub_schedule,
            sub_e_schedule=self.sub_e_schedule,
            max_atoms=int(self.model.max_atoms),
            device=self.device,
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Support raw upstream Morph checkpoints (model_ema.* -> model.*)
        ema_prefix = prefix + "model_ema."
        model_prefix = prefix + "model."
        if any(k.startswith(ema_prefix) for k in state_dict) and not any(
            k.startswith(model_prefix) for k in state_dict
        ):
            for key in list(state_dict):
                if key.startswith(ema_prefix):
                    clean = key[len(ema_prefix) :].replace("._orig_mod.", ".")
                    state_dict[model_prefix + clean] = state_dict.pop(key)
        for key in list(state_dict):
            if key.startswith(prefix + "model.") and "._orig_mod." in key:
                state_dict[key.replace("._orig_mod.", ".")] = state_dict.pop(
                    key
                )

        # Resize variable-length n_atoms_distribution buffer if needed
        natoms_key = prefix + "n_atoms_distribution"
        if natoms_key in state_dict:
            incoming = state_dict[natoms_key]
            if incoming.shape != self.n_atoms_distribution.shape:
                self.n_atoms_distribution = torch.empty_like(incoming)

        # Fill task-level statistic buffers when loading model-only weights
        task_buffers = (
            "atom_type_distribution",
            "edge_type_distribution",
            "charge_type_distribution",
            "n_atoms_distribution",
            "coordinate_std_buf",
            "atom_type_weights",
            "edge_token_weights",
            "charge_token_weights",
            "loss_weight_wrapper.manual_weights",
        )
        for buf_name in task_buffers:
            full_key = prefix + buf_name
            if full_key not in state_dict:
                parts = buf_name.split(".")
                obj: Any = self
                for part in parts:
                    obj = getattr(obj, part, None)
                if isinstance(obj, torch.Tensor):
                    state_dict[full_key] = obj.clone()

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._sync_runtime_objects()

    def _draw_source_n_atoms(self, target_n: int) -> int | None:
        if (
            self.prior_min_atoms is not None
            and self.prior_max_atoms is not None
        ):
            return int(
                torch.randint(
                    int(self.prior_min_atoms),
                    int(self.prior_max_atoms) + 1,
                    (1,),
                ).item()
            )
        if self.n_atoms_strategy == "uniform":
            n_min, n_max = uniform_n_atoms_range(
                self.prior_distributions, self.uniform_n_atoms_padding
            )
            return int(torch.randint(n_min, n_max + 1, (1,)).item())
        if self.n_atoms_strategy == "approx":
            jitter = int((torch.randn(1) * 2.0).round().item())
            return max(3, target_n + jitter)
        return None

    def _sample_time(self) -> torch.Tensor:
        if self.sample_time_strategy == "log":
            dist = torch.distributions.Beta(
                self.time_beta_alpha, self.time_beta_beta
            )
            t = dist.sample((1,)).squeeze(0)
        else:
            t = torch.rand(())
        return torch.clamp(t, min=0.0, max=1.0 - 1e-8)

    def _extract_scaffold_source(
        self, target: ChemAtomicData
    ) -> tuple[ChemAtomicData, list[tuple[int, int]]]:
        keep = getattr(target, "keep_mask", None)
        kept_indices: list[int] = []
        if (
            isinstance(keep, torch.Tensor)
            and int(keep.bool().sum().item()) > 0
        ):
            kept_indices = sorted(
                keep.bool().nonzero(as_tuple=True)[0].detach().cpu().tolist()
            )
        else:
            mol = target.to_rdkit(self.vocab, sanitize=True)
            if mol is not None:
                try:
                    core = MurckoScaffold.GetScaffoldForMol(
                        Chem.RemoveHs(mol)
                    )
                    if core is not None and core.GetNumAtoms() > 0:
                        match = mol.GetSubstructMatch(core)
                        if match and len(match) < target.num_nodes:
                            kept_indices = sorted(int(i) for i in match)
                except Exception:  # noqa: BLE001
                    kept_indices = []
        if not kept_indices:
            n_keep = max(1, target.num_nodes // 2)
            kept_indices = list(range(n_keep))

        mask = torch.zeros(
            target.num_nodes, dtype=torch.bool, device=target.device
        )
        kept_t = torch.tensor(
            kept_indices, dtype=torch.long, device=target.device
        )
        mask[kept_t] = True
        source = target.filter_nodes(mask)
        pairs = [(i, tgt_idx) for i, tgt_idx in enumerate(kept_indices)]
        return source, pairs

    def forward(
        self, batch: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Build Morph jump-flow bridge from ``graph3d`` batch and get loss."""
        dev = self.device
        cstd = float(self.coordinate_std_buf.item())
        self.interpolator.c_move = self.c_move * cstd * cstd

        cpu_targets = self.adapter.pyg_batch_to_graphs(
            batch,
            coordinate_std=cstd,
            to_cpu=True,
        )

        mols_t_list: list[ChemAtomicData] = []
        mols_1_list: list[ChemAtomicData] = []
        ins_list = []
        times: list[torch.Tensor] = []
        context_names: tuple[str, ...] = ()

        for target in cpu_targets:
            target = project_molecule_to_representation(
                target, self.vocab, self.representation
            )
            t_val = self._sample_time()

            if self.conditioning_mode in {
                "scaffold",
                "scaffold_pocket",
                "diffdec",
            }:
                source, sc_pairs = self._extract_scaffold_source(target)
                mol_t, mol_1, ins_tgt = self.interpolator.interpolate_single(
                    source,
                    target,
                    float(t_val.item()),
                    scaffold_pairs=sc_pairs,
                    existing_noise="jitter",
                )
                keep_mask = torch.zeros(mol_t.num_nodes, dtype=torch.long)
                keep_mask[: len(sc_pairs)] = 1
                mol_t.add_node_property("keep_mask", keep_mask)
            else:
                n_src = self._draw_source_n_atoms(target.num_nodes)
                prior = sample_prior_graph(
                    self.prior_distributions, n_atoms=n_src
                )
                mol_t, mol_1, ins_tgt = self.interpolator.interpolate_single(
                    prior, target, float(t_val.item())
                )

            if self.conditioning_mode in {
                "atom_count",
                "fourier_atom_count",
                "scalar_atom_count",
            }:
                mol_t.add_system_property(
                    "target_n_atoms",
                    torch.tensor([target.num_nodes], dtype=torch.long),
                )
            elif self.conditioning_mode == "logp":
                if "logp" in target:
                    lp = target.logp.float().reshape(1)
                else:
                    rd_mol = target.to_rdkit(self.vocab, sanitize=True)
                    lp_val = (
                        float(Crippen.MolLogP(rd_mol))
                        if rd_mol is not None
                        else 0.0
                    )
                    lp = torch.tensor([lp_val], dtype=torch.float32)
                mol_t.add_system_property("target_logp", lp)

            if self.conditioning_mode in {
                "pocket",
                "scaffold_pocket",
                "diffdec",
            }:
                context_names = ("pocket",)

            if self.rotate and self.training:
                rot = sample_uniform_rotation_matrices(
                    1, device=torch.device("cpu"), dtype=mol_t.positions.dtype
                )[0]
                for item in (mol_t, mol_1):
                    for g in iter_geometry(item):
                        if g.positions.numel() > 0:
                            g.positions = g.positions @ rot
                if ins_tgt.num_nodes > 0:
                    ins_tgt.positions = ins_tgt.positions @ rot

            mols_t_list.append(mol_t)
            mols_1_list.append(mol_1)
            ins_list.append(ins_tgt)
            times.append(t_val)

        mols_t_batch = chembatch_from_graphs(
            mols_t_list, context_names=context_names
        ).to_inplace(dev, non_blocking=False)
        mols_1_batch = chembatch_from_graphs(mols_1_list).to_inplace(
            dev, non_blocking=False
        )
        ins_batch = collate_insertion_targets(
            ins_list, [m.num_nodes for m in mols_t_list]
        ).to_inplace(dev, non_blocking=False)
        t_batch = torch.stack(times).to(dev)

        preds = self.model(
            mols_t_batch,
            t_batch.view(-1, 1),
            max_seqlen=mols_t_batch.max_seqlen,
        )
        loss, log_entries = self.flow_loss.compute(
            model=self.model,
            preds=preds,
            mols_t=mols_t_batch,
            mols_1=mols_1_batch,
            ins_targets=ins_batch,
            t=t_batch,
            atom_type_weights=self.atom_type_weights,
            edge_token_weights=self.edge_token_weights,
            charge_token_weights=self.charge_token_weights,
            loss_accumulator=self.loss_accumulator,
        )
        metrics: dict[str, torch.Tensor | float] = {
            "loss": loss.detach(),
            **log_entries,
        }
        return loss, metrics

    def predict_and_target(
        self,
        batch: Any,
        all_loss: Any = None,
        metric: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached scalar validation loss and zero target."""
        del all_loss, metric
        with torch.no_grad():
            loss, _ = self.forward(batch)
        loss_vec = loss.detach().reshape(1)
        return loss_vec, torch.zeros_like(loss_vec)

    def evaluate(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Aggregate per-batch validation losses into ``val_loss``."""
        del target
        return {"val_loss": pred.mean()}

    def _next_target_scalars(
        self, bs: int, explicit_target: Any = None
    ) -> torch.Tensor:
        if self.target_values_path:
            if self._loaded_target_values is None:
                path = Path(self.target_values_path)
                if path.suffix == ".json":
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    vals = [float(x) for x in raw]
                elif path.suffix == ".npy":
                    vals = np.load(path).reshape(-1).astype(float).tolist()
                elif path.suffix in {".pt", ".pth"}:
                    loaded = torch.load(
                        path, map_location="cpu", weights_only=False
                    )
                    vals = loaded.reshape(-1).float().tolist()
                else:
                    vals = [
                        float(tok)
                        for tok in path.read_text(encoding="utf-8").split()
                    ]
                if not vals:
                    msg = f"No target values found in {path}"
                    raise ValueError(msg)
                self._loaded_target_values = vals

            all_vals = self._loaded_target_values
            if self._target_cursor >= len(all_vals):
                self._target_cursor = 0
            picked = [
                all_vals[(self._target_cursor + k) % len(all_vals)]
                for k in range(bs)
            ]
            self._target_cursor += bs
            return torch.tensor(
                picked, dtype=torch.float32, device=self.device
            )

        if explicit_target is None:
            return torch.zeros(bs, dtype=torch.float32, device=self.device)
        t_val = torch.as_tensor(
            explicit_target, dtype=torch.float32, device=self.device
        ).reshape(-1)
        if t_val.numel() == 1:
            return t_val.expand(bs).clone()
        if t_val.numel() == bs:
            return t_val
        return t_val[:1].expand(bs).clone()

    def _next_scaffold_sources(self, bs: int) -> list[ChemAtomicData]:
        assert self.scaffold_sdf_path is not None
        explicit_h = "H" in self.atom_vocab
        kekulize = "4" not in self.vocab.edge_tokens
        if self._loaded_scaffolds is None:
            supplier = Chem.ForwardSDMolSupplier(
                str(self.scaffold_sdf_path), sanitize=False, removeHs=False
            )
            mols: list[Chem.Mol] = []
            for m in supplier:
                if m is None:
                    continue
                mols.append(
                    _prepare_scaffold_mol(
                        m, explicit_hydrogens=explicit_h, kekulize=kekulize
                    )
                )
            if not mols:
                msg = f"No valid molecules in {self.scaffold_sdf_path}"
                raise ValueError(msg)
            self._loaded_scaffolds = mols

        scaffolds = self._loaded_scaffolds
        cstd = float(self.coordinate_std_buf.item())
        chosen_mols: list[Chem.Mol] = []
        if self.scaffold_mol_index is not None or len(scaffolds) == 1:
            idx = int(self.scaffold_mol_index or 0)
            chosen_mols = [scaffolds[idx]] * bs
        else:
            if self._scaffold_cursor >= len(scaffolds):
                self._scaffold_cursor = 0
            chosen_mols = [
                scaffolds[(self._scaffold_cursor + k) % len(scaffolds)]
                for k in range(bs)
            ]
            self._scaffold_cursor += bs

        sources: list[ChemAtomicData] = []
        for mol in chosen_mols:
            raw_graph = _rdkit_mol_to_chem_atomic(mol, self.vocab, cstd)
            src, _ = evaluation_pair(raw_graph)
            sources.append(src)
        return sources

    def _write_sdf(
        self,
        chem_batch: ChemBatch,
        *,
        sdf_path: str | Path | None = None,
    ) -> list[Chem.Mol]:
        """Write raw 3D+bond SDF keeping 1-to-1 slot indexing (ADVISE 2/3)."""
        implicit_h = "H" not in self.atom_vocab
        graphs = chem_batch.to_data_list()
        rdkit_mols: list[Chem.Mol] = []

        for idx, graph in enumerate(graphs):
            mol = graph.to_rdkit_mol(
                self.vocab.atom_tokens,
                self.vocab.edge_tokens,
                self.vocab.charge_tokens,
                sanitize=False,
                implicit_hydrogens=implicit_h,
            )
            if mol is None or mol.GetNumAtoms() == 0:
                mol = Chem.Mol()
                mol.SetProp("_Name", f"empty_{idx}")
            else:
                for atom in mol.GetAtoms():
                    atom.SetNoImplicit(not implicit_h)
                    atom.UpdatePropertyCache(strict=False)
                mol.SetProp("_Name", f"molecule_{idx:04d}")
            mol.SetProp("implicit_hydrogens", "1" if implicit_h else "0")
            rdkit_mols.append(mol)

        out_target = sdf_path or self.sdf_output_path
        if out_target:
            target_path = Path(out_target)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            buf = io.StringIO()
            writer = Chem.SDWriter(buf)
            writer.SetKekulize(False)
            for mol in rdkit_mols:
                writer.write(mol)
            writer.close()

            use_explicit_path = sdf_path is not None
            mode = (
                "a"
                if (use_explicit_path and target_path.exists())
                or (not use_explicit_path and self._sdf_initialized)
                else "w"
            )
            with target_path.open(mode, encoding="utf-8") as fh:
                fh.write(buf.getvalue())
            if not use_explicit_path:
                self._sdf_initialized = True

        return rdkit_mols

    @torch.no_grad()
    def sample(  # noqa: PLR0913
        self,
        batch_size: int | None = None,
        nodesxsample: torch.Tensor | int | None = None,
        num_steps: int | None = None,
        batch: Mapping[str, Any] | None = None,
        mode: str | None = None,
        n_frames: int = 0,
        atomic_numbers: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample variable-atom 3D molecular graphs via ``RateIntegrator``."""
        del mode, n_frames
        self._sync_runtime_objects()
        if num_steps is not None and int(num_steps) > 0:
            self.integrator.num_integration_steps = int(num_steps)

        if batch is not None and "morph_sources" in batch:
            sources: list[ChemAtomicData] = [
                g.clone() for g in batch["morph_sources"]
            ]
            bs = len(sources)
            ctx_names = tuple(batch.get("context_names", ()))
            translations: list[torch.Tensor] | None = batch.get("translations")
        elif self.scaffold_sdf_path is not None:
            if batch_size is not None:
                bs = int(batch_size)
            elif isinstance(nodesxsample, torch.Tensor):
                bs = int(nodesxsample.numel())
            else:
                bs = 1
            sources = self._next_scaffold_sources(bs)
            ctx_names = ()
            translations = None
        else:
            if batch_size is not None:
                bs = int(batch_size)
            elif isinstance(nodesxsample, torch.Tensor):
                bs = int(nodesxsample.numel())
            elif isinstance(nodesxsample, int):
                bs = 1
            else:
                bs = 1

            sources = []
            for i in range(bs):
                if atomic_numbers is not None:
                    z_row = atomic_numbers[i]
                    z_valid = z_row[z_row > 0]
                    n_init = max(3, int(z_valid.numel()))
                else:
                    n_init = self._draw_source_n_atoms(16)
                prior = sample_prior_graph(
                    self.prior_distributions, n_atoms=n_init
                )
                if atomic_numbers is not None:
                    z_row = atomic_numbers[i]
                    z_valid = z_row[z_row > 0].long()
                    if z_valid.numel() == prior.num_nodes:
                        mapped = self.adapter.z_lookup[z_valid.cpu()]
                        if bool((mapped >= 0).all()):
                            prior.atom_types = mapped
                sources.append(prior)
            ctx_names = ()
            translations = None

        if self.conditioning_mode in {
            "atom_count",
            "fourier_atom_count",
            "scalar_atom_count",
        }:
            if self.target_values_path:
                targets = self._next_target_scalars(bs).round().long()
            elif isinstance(nodesxsample, torch.Tensor):
                targets = nodesxsample.to(self.device).reshape(-1).long()
                if targets.numel() == 1:
                    targets = targets.expand(bs)
            elif isinstance(nodesxsample, int):
                targets = torch.full(
                    (bs,),
                    int(nodesxsample),
                    dtype=torch.long,
                    device=self.device,
                )
            else:
                targets = torch.tensor(
                    [g.num_nodes for g in sources],
                    dtype=torch.long,
                    device=self.device,
                )
            for idx, src in enumerate(sources):
                src.add_system_property(
                    "target_n_atoms", targets[idx : idx + 1].cpu()
                )
        elif self.conditioning_mode == "logp":
            lp_targets = self._next_target_scalars(bs)
            for idx, src in enumerate(sources):
                src.add_system_property(
                    "target_logp", lp_targets[idx : idx + 1].cpu()
                )

        mol_t = chembatch_from_graphs(
            sources, context_names=ctx_names
        ).to_inplace(self.device, non_blocking=False)

        cstd = float(self.coordinate_std_buf.item())
        sampled = run_morph_sampling(
            model=self.model,
            integrator=self.integrator,
            mol_t=mol_t,
            vocab=self.vocab,
            representation=self.representation,
            coordinate_std=cstd,
            freeze_keep_positions=self.freeze_keep_positions,
            freeze_keep_charges=self.freeze_keep_charges,
        )

        if translations is not None:
            trans_t = torch.stack(translations, dim=0).to(
                device=sampled.device, dtype=sampled.positions.dtype
            )
            for g in iter_geometry(sampled):
                if g.positions.numel() > 0:
                    g.positions.add_(trans_t[g.batch])

        sampled_cpu = sampled.to("cpu")
        self.last_sampled_chembatch = sampled_cpu
        if self.sdf_output_path:
            self._write_sdf(sampled_cpu)

        one_hot, charges, coords, node_mask, bond_types = (
            self.adapter.chembatch_to_platform_outputs(sampled)
        )
        self.last_bond_types = bond_types.detach().cpu()
        return one_hot, charges, coords, node_mask

    @torch.no_grad()
    def sample_conditonal(  # noqa: PLR0913
        self,
        nodesxsample: torch.Tensor | int | None = None,
        target_value: Sequence[float] | torch.Tensor | float | None = None,
        mode: str | None = None,
        n_frames: int = 0,
        batch_size: int | None = None,
        atomic_numbers: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Conditional sampling entry point for ``GenerativeFactory``."""
        del mode, n_frames
        self._sync_runtime_objects()

        if batch_size is not None:
            bs = int(batch_size)
        elif isinstance(nodesxsample, torch.Tensor):
            bs = int(nodesxsample.numel())
        else:
            bs = 1

        sources = [
            sample_prior_graph(
                self.prior_distributions,
                n_atoms=self._draw_source_n_atoms(16),
            )
            for _ in range(bs)
        ]
        scalars = self._next_target_scalars(bs, explicit_target=target_value)
        if self.conditioning_mode in {
            "atom_count",
            "fourier_atom_count",
            "scalar_atom_count",
        }:
            counts = scalars.round().long().cpu()
            for i, src in enumerate(sources):
                src.add_system_property("target_n_atoms", counts[i : i + 1])
        else:
            lp_cpu = scalars.float().cpu()
            for i, src in enumerate(sources):
                src.add_system_property("target_logp", lp_cpu[i : i + 1])

        return self.sample(
            batch_size=bs,
            nodesxsample=nodesxsample,
            batch={"morph_sources": sources, "context_names": ()},
            atomic_numbers=atomic_numbers,
        )

    sample_conditional = sample_conditonal


class ModelTaskFactory:
    """Hydra factory for ``MorphTask`` (`tasks/diffusion_morph.yaml`)."""

    generation_time_keys = (
        "sdf_output_path",
        "target_values_path",
        "scaffold_sdf_path",
        "scaffold_mol_index",
        "prior_min_atoms",
        "prior_max_atoms",
    )

    def __init__(  # noqa: PLR0913
        self,
        task_type: str = "diffusion_morph",
        conditioning_mode: str = "none",
        representation: str = "molecule",
        insertion_head_mode: str = "unimodal",
        atom_vocab: Sequence[str] | None = None,
        edge_tokens: Sequence[str] | None = None,
        charge_tokens: Sequence[str] | None = None,
        atom_type_distribution: Sequence[float] | None = None,
        edge_type_distribution: Sequence[float] | None = None,
        charge_type_distribution: Sequence[float] | None = None,
        n_atoms_distribution: Sequence[float] | None = None,
        coordinate_std: float = GEOM_COORDINATE_STD,
        d_model: int = 512,
        out_node_nf: int = 256,
        out_edge_nf: int = 256,
        num_layers: int = 8,
        nhead: int = 16,
        mlp_ratio: float = 4.0,
        edge_pair_dim: int = 256,
        pair_bias_hidden_dim: int = 32,
        qk_norm: bool = True,
        atom_embed_dim: int = 64,
        atom_out_dim: int = 128,
        edge_embed_dim: int = 64,
        edge_out_dim: int = 128,
        time_embed_dim: int = 128,
        count_embed_dim: int = 64,
        count_out_dim: int = 128,
        count_min_period: float = 128.0,
        count_max_period: float = 1024.0,
        count_max_count: float = 96.0,
        num_rbf: int = 128,
        rbf_dmax: float = 3.5,
        rbf_out_dim: int = 64,
        head_adapter_dim: int = 256,
        head_independent_adapters: bool = True,
        head_output_init_std: float = 1e-3,
        incident_bond_embedding: bool = False,
        lora_enabled: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        lora_freeze_base: bool = True,
        ctx_dim: int = 128,
        cross_attn_mlp_ratio: float | None = None,
        use_cross_attn: bool = True,
        use_distance_bias: bool = True,
        dist_bias_init_gamma: float = 1.0,
        pocket_atom_tokens: Sequence[str] | None = None,
        pocket_num_charges: int = 1,
        pocket_attn_layers: int = 2,
        scaffold_attn_layers: int = 4,
        num_integration_steps: int = 100,
        time_strategy: str = "log",
        time_beta_alpha: float = 2.0,
        time_beta_beta: float = 1.0,
        sample_time_strategy: str = "linear",
        move_noise_scale: float = 0.5,
        ins_noise_scale: float = 0.65,
        jitter_scale: float = 0.1,
        renoise_insertions: bool = True,
        exact_schedule_integration: bool = True,
        del_shift: float = 0.8,
        ins_shift: float = 0.8,
        sub_shift: float = 1.5,
        sub_e_shift: float = 1.5,
        optimal_transport: str = "equivariant",
        pre_align_iters: int = 2,
        c_move: float = 1.0,
        c_sub: float = 0.0,
        c_ins: float = 6.125,
        c_del: float = 6.125,
        n_atoms_strategy: str = "uniform",
        uniform_n_atoms_padding: int = 5,
        prior_min_atoms: int | None = None,
        prior_max_atoms: int | None = None,
        max_atoms: int | None = None,
        rotate: bool = True,
        allow_charged: bool = True,
        loss_weights: Mapping[str, float] | None = None,
        use_learnable_loss_weights: bool = False,
        use_time_weights: bool = False,
        type_loss_token_weights: str = "uniform",
        weight_alpha: float = 0.4,
        pretrained_ckpt: str | None = None,
        pretrained_prefer_ema: bool = True,
        freeze_pretrained_backbone: bool = False,
        freeze_output_heads: bool | None = None,
        freeze_keep_positions: bool = False,
        freeze_keep_charges: bool = False,
        exclude_scaffold_from_sub_loss: bool = False,
        exclude_scaffold_from_x_loss: bool = False,
        insertion_assignment: str = "nearest",
        sdf_output_path: str | None = None,
        target_values_path: str | None = None,
        scaffold_sdf_path: str | None = None,
        scaffold_mol_index: int | None = None,
        train_set: torch.utils.data.Dataset | None = None,
        **kwargs: Any,
    ) -> None:
        """Store configuration and optional injected ``train_set``."""
        self.task_type = task_type
        self.conditioning_mode = conditioning_mode
        self.representation = representation
        self.insertion_head_mode = insertion_head_mode
        self.vocab = Vocab(
            atom_tokens=list(atom_vocab or GEOM_ATOM_VOCAB),
            edge_tokens=list(edge_tokens or GEOM_EDGE_TOKENS),
            charge_tokens=[
                str(c) for c in (charge_tokens or GEOM_CHARGE_TOKENS)
            ],
        )

        n_a = len(self.vocab.atom_tokens)
        n_e = len(self.vocab.edge_tokens)
        n_c = len(self.vocab.charge_tokens)
        default_a = (
            GEOM_ATOM_DIST
            if atom_type_distribution is None and n_a == len(GEOM_ATOM_DIST)
            else (atom_type_distribution or [1.0 / n_a] * n_a)
        )
        default_e = (
            GEOM_EDGE_DIST
            if edge_type_distribution is None and n_e == len(GEOM_EDGE_DIST)
            else (edge_type_distribution or [1.0 / n_e] * n_e)
        )
        default_c = (
            GEOM_CHARGE_DIST
            if (
                charge_type_distribution is None
                and n_c == len(GEOM_CHARGE_DIST)
            )
            else (charge_type_distribution or [1.0 / n_c] * n_c)
        )
        default_n = n_atoms_distribution or GEOM_N_ATOMS_DIST

        self.distributions = Distributions(
            atom_type_distribution=_normalize_simplex(default_a),
            edge_type_distribution=_normalize_simplex(default_e),
            charge_type_distribution=_normalize_simplex(default_c),
            n_atoms_distribution=_normalize_simplex(default_n),
            coordinate_std=float(coordinate_std),
        )
        if train_set is not None:
            from_stats = _distributions_from_graph3d_stats(
                train_set, self.vocab, float(coordinate_std)
            )
            if from_stats is not None:
                self.distributions = from_stats[0]

        resolved_pocket_tokens = list(
            pocket_atom_tokens or DEFAULT_POCKET_ATOM_TOKENS
        )
        self.pocket_atom_tokens = resolved_pocket_tokens
        self.model_kwargs: dict[str, Any] = {
            "conditioning_mode": conditioning_mode,
            "n_atom_types": n_a,
            "n_edge_types": n_e,
            "n_charge_types": n_c,
            "d_model": d_model,
            "out_node_nf": out_node_nf,
            "out_edge_nf": out_edge_nf,
            "num_layers": num_layers,
            "nhead": nhead,
            "mlp_ratio": mlp_ratio,
            "edge_pair_dim": edge_pair_dim,
            "pair_bias_hidden_dim": pair_bias_hidden_dim,
            "qk_norm": qk_norm,
            "atom_embed_dim": atom_embed_dim,
            "atom_out_dim": atom_out_dim,
            "edge_embed_dim": edge_embed_dim,
            "edge_out_dim": edge_out_dim,
            "time_embed_dim": time_embed_dim,
            "count_embed_dim": count_embed_dim,
            "count_out_dim": count_out_dim,
            "count_min_period": count_min_period,
            "count_max_period": count_max_period,
            "count_max_count": count_max_count,
            "num_rbf": num_rbf,
            "rbf_dmax": rbf_dmax,
            "rbf_out_dim": rbf_out_dim,
            "head_adapter_dim": head_adapter_dim,
            "head_independent_adapters": head_independent_adapters,
            "head_output_init_std": head_output_init_std,
            "incident_bond_embedding": incident_bond_embedding,
            "lora_enabled": lora_enabled,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "lora_freeze_base": lora_freeze_base,
            "ctx_dim": ctx_dim,
            "cross_attn_mlp_ratio": cross_attn_mlp_ratio,
            "use_cross_attn": use_cross_attn,
            "use_distance_bias": use_distance_bias,
            "dist_bias_init_gamma": dist_bias_init_gamma,
            "pocket_num_atom_types": len(resolved_pocket_tokens),
            "pocket_num_charges": int(pocket_num_charges),
            "pocket_attn_layers": pocket_attn_layers,
            "scaffold_attn_layers": scaffold_attn_layers,
        }
        self.task_kwargs: dict[str, Any] = {
            "task_type": task_type,
            "conditioning_mode": conditioning_mode,
            "representation": representation,
            "insertion_head_mode": insertion_head_mode,
            "num_integration_steps": num_integration_steps,
            "time_strategy": time_strategy,
            "time_beta_alpha": time_beta_alpha,
            "time_beta_beta": time_beta_beta,
            "sample_time_strategy": sample_time_strategy,
            "move_noise_scale": move_noise_scale,
            "ins_noise_scale": ins_noise_scale,
            "jitter_scale": jitter_scale,
            "renoise_insertions": renoise_insertions,
            "exact_schedule_integration": exact_schedule_integration,
            "del_shift": del_shift,
            "ins_shift": ins_shift,
            "sub_shift": sub_shift,
            "sub_e_shift": sub_e_shift,
            "optimal_transport": optimal_transport,
            "pre_align_iters": pre_align_iters,
            "c_move": c_move,
            "c_sub": c_sub,
            "c_ins": c_ins,
            "c_del": c_del,
            "n_atoms_strategy": n_atoms_strategy,
            "uniform_n_atoms_padding": uniform_n_atoms_padding,
            "prior_min_atoms": prior_min_atoms,
            "prior_max_atoms": prior_max_atoms,
            "max_atoms": max_atoms,
            "rotate": rotate,
            "allow_charged": allow_charged,
            "loss_weights": loss_weights,
            "use_learnable_loss_weights": use_learnable_loss_weights,
            "use_time_weights": use_time_weights,
            "type_loss_token_weights": type_loss_token_weights,
            "weight_alpha": weight_alpha,
            "pretrained_ckpt": pretrained_ckpt,
            "pretrained_prefer_ema": pretrained_prefer_ema,
            "freeze_pretrained_backbone": freeze_pretrained_backbone,
            "freeze_output_heads": freeze_output_heads,
            "freeze_keep_positions": freeze_keep_positions,
            "freeze_keep_charges": freeze_keep_charges,
            "exclude_scaffold_from_sub_loss": exclude_scaffold_from_sub_loss,
            "exclude_scaffold_from_x_loss": exclude_scaffold_from_x_loss,
            "insertion_assignment": insertion_assignment,
            "sdf_output_path": sdf_output_path,
            "target_values_path": target_values_path,
            "scaffold_sdf_path": scaffold_sdf_path,
            "scaffold_mol_index": scaffold_mol_index,
            "pocket_atom_tokens": resolved_pocket_tokens,
        }
        # Keep standard generative_eval callback attributes read by train.py
        self.extra_kwargs = dict(kwargs)

    def build(self) -> MorphTask:
        """Build ``MorphDiTBackboneWithHeads`` and wrap in ``MorphTask``."""
        model = build_morph_backbone_with_heads(**self.model_kwargs)
        task = MorphTask(
            model=model,
            vocab=self.vocab,
            distributions=self.distributions,
            **self.task_kwargs,
        )
        for key, val in self.extra_kwargs.items():
            if not hasattr(task, key):
                setattr(task, key, val)
        self.task = task
        return task


class MorphPocketGenerator(PocketGenerator):
    """Pocket-conditioned and joint scaffold+pocket (DiffDec) generator."""

    tag = "morph"
    seed_numpy = True
    db_required_msg = None

    def __init__(  # noqa: PLR0913
        self,
        task: MorphTask,
        pocket_db: str | None = None,
        pocket_index: int = 0,
        pocket_pdb: str | None = None,
        scaffold_sdf: str | None = None,
        scaffold_mol_index: int = 0,
        ligand_sdf: str | None = None,
        panel_manifest: str | None = None,
        max_pocket_atoms: int | None = 512,
        write_sdf: bool = True,
        write_smiles: bool = True,
        num_generate: int = 20,
        batch_size: int = 4,
        num_steps: int | None = None,
        mol_size: list[int] | None = None,
        output_path: str = "generated_pocket",
        seed: int = 42,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Morph pocket generator via shared ``PocketGenerator``."""
        self.pocket_pdb = pocket_pdb
        self.scaffold_sdf = scaffold_sdf
        self.scaffold_mol_index = int(scaffold_mol_index)
        self.ligand_sdf = ligand_sdf
        self.panel_manifest = panel_manifest
        self.max_pocket_atoms = max_pocket_atoms
        self.write_sdf = bool(write_sdf)
        self.write_smiles = bool(write_smiles)
        self._panel_cursor = 0

        if not any((pocket_pdb, pocket_db, panel_manifest)):
            msg = (
                "MorphPocketGenerator requires one of pocket_pdb, pocket_db, "
                "or panel_manifest."
            )
            raise ValueError(msg)

        if panel_manifest is not None:
            manifest_entries = json.loads(
                Path(panel_manifest).read_text(encoding="utf-8")
            )
            total_slots = sum(
                int(entry.get("num_samples", 1)) for entry in manifest_entries
            )
            if total_slots > 0:
                num_generate = total_slots

        super().__init__(
            task=task,
            pocket_db=pocket_db,
            pocket_index=pocket_index,
            num_generate=num_generate,
            batch_size=batch_size,
            num_steps=num_steps,
            mol_size=mol_size,
            output_path=output_path,
            seed=seed,
            device=device,
            **kwargs,
        )

    def _build_single_entry(
        self,
        *,
        pocket_pdb: str | Path,
        scaffold_sdf: str | Path | None = None,
        scaffold_mol_index: int = 0,
        ligand_sdf: str | Path | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        cstd = float(self.task.coordinate_std_buf.item())
        raw_pocket = parse_pocket_pdb(pocket_pdb)
        poc_pos = torch.from_numpy(raw_pocket["pos"]).float()
        explicit_h = "H" in self.task.atom_vocab

        scaffold_graph: ChemAtomicData | None = None
        if scaffold_sdf is not None:
            sc_mol = _read_scaffold_mol(
                scaffold_sdf,
                mol_index=scaffold_mol_index,
                explicit_hydrogens=explicit_h,
            )
            center = torch.tensor(
                sc_mol.GetConformer().GetPositions(), dtype=torch.float32
            ).mean(dim=0)
            sc_raw = _rdkit_mol_to_chem_atomic(sc_mol, self.task.vocab, 1.0)
            sc_raw.positions = (sc_raw.positions - center) / cstd
            scaffold_graph, _ = evaluation_pair(sc_raw)
        elif ligand_sdf is not None:
            lig_mol = _read_scaffold_mol(
                ligand_sdf, mol_index=0, explicit_hydrogens=explicit_h
            )
            center = torch.tensor(
                lig_mol.GetConformer().GetPositions(), dtype=torch.float32
            ).mean(dim=0)
        else:
            center = poc_pos.mean(dim=0)

        rel_poc = poc_pos - center
        keep = torch.arange(rel_poc.shape[0])
        if (
            self.max_pocket_atoms is not None
            and rel_poc.shape[0] > self.max_pocket_atoms
        ):
            keep = (
                torch.argsort(rel_poc.square().sum(dim=1), stable=True)[
                    : self.max_pocket_atoms
                ]
                .sort()
                .values
            )
        p_vocab = self.task.pocket_vocab
        elem_map = {e: idx for idx, e in enumerate(p_vocab.atom_tokens)}
        elems = [raw_pocket["elem"][i] for i in keep.tolist()]
        a_poc = torch.tensor(
            [elem_map.get(e, elem_map.get("C", 0)) for e in elems],
            dtype=torch.long,
        )
        c_poc = torch.full(
            (keep.numel(),),
            p_vocab.charge_tokens.index("0"),
            dtype=torch.long,
        )
        pocket_graph = make_chem_atomic(
            x=rel_poc[keep] / cstd,
            a=a_poc,
            c=c_poc,
            e=torch.empty(0, dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        )
        return {
            "name": name or Path(pocket_pdb).stem,
            "pocket_graph": pocket_graph,
            "scaffold_graph": scaffold_graph,
            "center": center,
        }

    def _build_db_entry(self) -> dict[str, Any]:
        import ase.db  # noqa: PLC0415

        assert self.pocket_db is not None
        cstd = float(self.task.coordinate_std_buf.item())
        with ase.db.connect(self.pocket_db) as db:
            row = db.get(id=int(self.pocket_index) + 1)
            data = row.data
            if "poc_pos" in data:
                poc_pos = torch.as_tensor(
                    data["poc_pos"], dtype=torch.float32
                )
                elems = list(data["poc_elem"])
            else:
                atoms = row.toatoms()
                mask = atoms.numbers > 1
                poc_pos = torch.tensor(
                    atoms.positions[mask], dtype=torch.float32
                )
                elems = [
                    sym
                    for sym, m in zip(
                        atoms.get_chemical_symbols(), mask, strict=True
                    )
                    if m
                ]
        center = poc_pos.mean(dim=0)
        rel_poc = poc_pos - center
        keep = torch.arange(rel_poc.shape[0])
        if (
            self.max_pocket_atoms is not None
            and rel_poc.shape[0] > self.max_pocket_atoms
        ):
            keep = (
                torch.argsort(rel_poc.square().sum(dim=1), stable=True)[
                    : self.max_pocket_atoms
                ]
                .sort()
                .values
            )
        p_vocab = self.task.pocket_vocab
        elem_map = {e: idx for idx, e in enumerate(p_vocab.atom_tokens)}
        a_poc = torch.tensor(
            [
                elem_map.get(elems[i], elem_map.get("C", 0))
                for i in keep.tolist()
            ],
            dtype=torch.long,
        )
        c_poc = torch.full(
            (keep.numel(),),
            p_vocab.charge_tokens.index("0"),
            dtype=torch.long,
        )
        pocket_graph = make_chem_atomic(
            x=rel_poc[keep] / cstd,
            a=a_poc,
            c=c_poc,
            e=torch.empty(0, dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        )
        return {
            "name": f"db_{self.pocket_index}",
            "pocket_graph": pocket_graph,
            "scaffold_graph": None,
            "center": center,
        }

    def _pocket(self) -> dict[str, Any]:
        """Load single pocket or panel manifest entries."""
        self._panel_cursor = 0
        sdf_file = Path(self.output_path) / "molecules.sdf"
        smi_file = Path(self.output_path) / "generated.smi"
        for p in (sdf_file, smi_file):
            if p.exists():
                p.unlink()

        if self.panel_manifest is not None:
            raw_entries = json.loads(
                Path(self.panel_manifest).read_text(encoding="utf-8")
            )
            slots: list[dict[str, Any]] = []
            for entry in raw_entries:
                built = self._build_single_entry(
                    pocket_pdb=entry["pocket_pdb"],
                    scaffold_sdf=entry.get("scaffold_sdf"),
                    scaffold_mol_index=int(
                        entry.get("scaffold_mol_index", 0)
                    ),
                    ligand_sdf=entry.get("ligand_sdf"),
                    name=entry.get("name"),
                )
                for _ in range(int(entry.get("num_samples", 1))):
                    slots.append(built)
            return {
                "mode": "panel",
                "name": f"panel({len(raw_entries)} pockets)",
                "slots": slots,
            }

        if self.pocket_pdb is not None:
            single = self._build_single_entry(
                pocket_pdb=self.pocket_pdb,
                scaffold_sdf=self.scaffold_sdf,
                scaffold_mol_index=self.scaffold_mol_index,
                ligand_sdf=self.ligand_sdf,
            )
            return {"mode": "single", **single}

        single_db = self._build_db_entry()
        return {"mode": "single", **single_db}

    def _repeat(self, item: dict[str, Any], n: int) -> dict[str, Any]:
        """Build ``n`` prior/scaffold sources with attached pocket contexts."""
        sizes = self._sizes(n)
        chosen_entries: list[dict[str, Any]] = []
        if item["mode"] == "panel":
            slots = item["slots"]
            for k in range(n):
                chosen_entries.append(
                    slots[(self._panel_cursor + k) % len(slots)]
                )
            self._panel_cursor += n
        else:
            chosen_entries = [item] * n

        sources: list[ChemAtomicData] = []
        translations: list[torch.Tensor] = []
        for idx, entry in enumerate(chosen_entries):
            if entry["scaffold_graph"] is not None:
                src = entry["scaffold_graph"].clone()
            else:
                n_atoms = (
                    int(sizes[idx].item())
                    if sizes is not None
                    else self.task._draw_source_n_atoms(24)  # noqa: SLF001
                )
                src = sample_prior_graph(
                    self.task.prior_distributions, n_atoms=n_atoms
                )
            src.contexts["pocket"] = entry["pocket_graph"].clone()
            sources.append(src)
            translations.append(entry["center"].clone())

        return {
            "morph_sources": sources,
            "context_names": ("pocket",),
            "translations": translations,
        }

    def _after_batch(
        self, item: dict[str, Any], written: int, n: int
    ) -> None:
        """Append 3D ``molecules.sdf`` and ``generated.smi`` sidecars."""
        del item, written, n
        sampled = self.task.last_sampled_chembatch
        if sampled is None:
            return

        out_dir = Path(self.output_path)
        mols = self.task._write_sdf(  # noqa: SLF001
            sampled,
            sdf_path=out_dir / "molecules.sdf" if self.write_sdf else None,
        )
        if self.write_smiles:
            smi_path = out_dir / "generated.smi"
            with smi_path.open("a", encoding="utf-8") as fh:
                for mol in mols:
                    smi = ""
                    if mol.GetNumAtoms() > 0:
                        try:
                            mc = Chem.Mol(mol)
                            Chem.SanitizeMol(mc)
                            smi = Chem.MolToSmiles(Chem.RemoveHs(mc))
                        except Exception:  # noqa: BLE001
                            smi = ""
                    fh.write(f"{smi}\n")
