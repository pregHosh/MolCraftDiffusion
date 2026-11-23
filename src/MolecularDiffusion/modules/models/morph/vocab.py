"""Vocabulary, graph containers, and batching utilities for Morph."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from enum import Enum
from functools import cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import NumRadicalElectrons
from torch_geometric.utils import sort_edge_index, to_dense_adj

from MolecularDiffusion.utils.molgraph_utils import remove_mean_pyG

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

RDLogger.DisableLog("rdApp.*")

IDX_BOND_MAP: dict[int, Any] = {
    0: "NO_BOND",
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}
BOND_IDX_MAP: dict[Any, int] = {
    bond: idx for idx, bond in IDX_BOND_MAP.items() if idx > 0
}


class Representation(str, Enum):
    """Chemical channels exposed to the Morph model."""

    POINTCLOUD = "pointcloud"
    CHARGED_POINTCLOUD = "charged_pointcloud"
    GEOMETRIC_GRAPH = "geometric_graph"
    MOLECULE = "molecule"

    @property
    def requires_charges(self) -> bool:
        """Return whether formal-charge prediction/supervision are active."""
        return self in {
            Representation.CHARGED_POINTCLOUD,
            Representation.MOLECULE,
        }

    @property
    def requires_topology(self) -> bool:
        """Return whether runtime edges represent chemical bonds."""
        return self in {
            Representation.GEOMETRIC_GRAPH,
            Representation.MOLECULE,
        }


@dataclass
class Vocab:
    """Ordered atom, bond, and charge tokens used by integer labels."""

    atom_tokens: list[str]
    edge_tokens: list[str]
    charge_tokens: list[str]


@dataclass
class Distributions:
    """Empirical token frequencies, size priors, and coordinate statistics."""

    atom_type_distribution: torch.Tensor
    edge_type_distribution: torch.Tensor
    charge_type_distribution: torch.Tensor
    n_atoms_distribution: torch.Tensor
    coordinate_std: float
    pairwise_distance_histogram: torch.Tensor | None = None
    radius_of_gyration_histogram: torch.Tensor | None = None


def neutral_charge_index(vocab: Vocab) -> int:
    """Return index of neutral ``'0'`` charge token, falling back to 0."""
    try:
        return vocab.charge_tokens.index("0")
    except (ValueError, AttributeError):
        return 0


def compute_token_weights(
    token_list: list[str],
    distribution: torch.Tensor,
    special_token_names: list[str],
    weight_alpha: float = 0.4,
    type_loss_token_weights: str = "uniform",
) -> torch.Tensor:
    """Compute token class weights with special-token handling."""
    if len(distribution) != len(token_list):
        msg = (
            f"Distribution length ({len(distribution)}) must match "
            f"token_list length ({len(token_list)})"
        )
        raise ValueError(msg)

    if type_loss_token_weights == "uniform":
        return torch.ones_like(distribution)

    special_indices = {
        token_list.index(name)
        for name in special_token_names
        if name in token_list
    }
    weights = (1.0 / (distribution + 1e-8)) ** weight_alpha
    regular_indices = sorted(set(range(len(token_list))) - special_indices)
    if not regular_indices:
        return torch.ones_like(weights)

    regular_weights = weights[regular_indices]
    mean_reg = regular_weights.mean()
    final_weights = weights.clone()
    if mean_reg > 0:
        final_weights[regular_indices] = regular_weights / mean_reg
        for idx in special_indices:
            final_weights[idx] = weights[idx] / mean_reg
    return final_weights


def setup_token_weights(
    vocab: Vocab,
    distributions: Distributions,
    weight_alpha: float = 0.4,
    type_loss_token_weights: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute atom, edge, and charge token weights from distributions."""
    atom_w = compute_token_weights(
        vocab.atom_tokens,
        distributions.atom_type_distribution,
        special_token_names=[],
        weight_alpha=weight_alpha,
        type_loss_token_weights=type_loss_token_weights,
    )
    edge_w = compute_token_weights(
        vocab.edge_tokens,
        distributions.edge_type_distribution,
        special_token_names=["<NO_BOND>"],
        weight_alpha=weight_alpha,
        type_loss_token_weights=type_loss_token_weights,
    )
    charge_w = compute_token_weights(
        vocab.charge_tokens,
        distributions.charge_type_distribution,
        special_token_names=[],
        weight_alpha=weight_alpha,
        type_loss_token_weights=type_loss_token_weights,
    )
    return atom_w, edge_w, charge_w


def uniform_n_atoms_range(
    distributions: Distributions, padding: int = 5
) -> tuple[int, int]:
    """Return uniform source-count bounds around the empirical support."""
    padding = int(padding)
    if padding < 0:
        msg = f"uniform n-atoms padding must be non-negative, got {padding}"
        raise ValueError(msg)
    support = (distributions.n_atoms_distribution > 0).nonzero(as_tuple=True)[
        0
    ]
    if support.numel() == 0:
        return 3, max(3, int(distributions.n_atoms_distribution.numel()) - 1)
    return (
        max(int(support[0].item()) - padding, 3),
        int(support[-1].item()) + padding,
    )


def project_distributions_to_representation(
    distributions: Distributions,
    vocab: Vocab,
    mode: Representation,
) -> Distributions:
    """Project canonical or uniform distributions onto the active mode."""
    new = replace(distributions)
    dev = distributions.atom_type_distribution.device
    dt = distributions.atom_type_distribution.dtype
    if not mode.requires_topology:
        new.edge_type_distribution = F.one_hot(
            torch.tensor(0, device=dev), len(vocab.edge_tokens)
        ).to(dtype=dt)
    if not mode.requires_charges:
        new.charge_type_distribution = F.one_hot(
            torch.tensor(neutral_charge_index(vocab), device=dev),
            len(vocab.charge_tokens),
        ).to(dtype=dt)
    return new


def make_uniform_type_prior(
    distributions: Distributions,
    vocab: Vocab,
    mode: Representation,
) -> Distributions:
    """Build the representation-aware uniform categorical flow source."""
    prior = replace(
        distributions,
        atom_type_distribution=torch.full_like(
            distributions.atom_type_distribution,
            1.0 / distributions.atom_type_distribution.numel(),
        ),
        edge_type_distribution=torch.full_like(
            distributions.edge_type_distribution,
            1.0 / distributions.edge_type_distribution.numel(),
        ),
        charge_type_distribution=torch.full_like(
            distributions.charge_type_distribution,
            1.0 / distributions.charge_type_distribution.numel(),
        ),
    )
    return project_distributions_to_representation(prior, vocab, mode)


def unsorted_segment_sum(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Sum ``data`` rows into ``num_segments`` buckets."""
    result = data.new_zeros((num_segments, data.size(1)))
    result.index_add_(0, segment_ids, data)
    return result


def unsorted_segment_mean_and_count(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-segment means and unclamped row counts."""
    result = data.new_zeros((num_segments, data.size(1)))
    result.index_add_(0, segment_ids, data)
    count = torch.bincount(segment_ids, minlength=num_segments)
    return result / count.clamp(min=1).unsqueeze(1), count


def unsorted_segment_mean(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Return per-segment mean of ``data`` rows; empty segments yield 0."""
    return unsorted_segment_mean_and_count(data, segment_ids, num_segments)[0]


def build_fully_connected_edge_index(
    n: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Build directed complete edge_index of shape ``(2, N*(N-1))``."""
    if n <= 1:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    rng = torch.arange(n, device=device)
    src, dst = torch.meshgrid(rng, rng, indexing="ij")
    mask = src != dst
    return torch.stack([src[mask], dst[mask]], dim=0)


@cache
def _complete_graph_layout(
    num_nodes: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_index = build_fully_connected_edge_index(num_nodes, device=device)
    triu_rows, triu_cols = torch.triu_indices(
        num_nodes, num_nodes, offset=1, device=device
    )
    row, col = edge_index
    i, j = torch.minimum(row, col), torch.maximum(row, col)
    full_to_triu = (i * (2 * num_nodes - i - 1)) // 2 + (j - i - 1)
    return edge_index, triu_rows, triu_cols, full_to_triu


def complete_graph_layout(
    num_nodes: int, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached complete edges, upper-triangle indices, and mapping."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    return _complete_graph_layout(num_nodes, dev)


def batched_full_to_triu(
    edge_index: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    batch: torch.Tensor,
    node_counts: torch.Tensor,
) -> torch.Tensor:
    """Map complete directed edges to their batched upper triangles."""
    rows, cols = edge_index
    graph = batch[rows]
    node_starts = node_counts.cumsum(0) - node_counts
    local_rows = rows - node_starts[graph]
    local_cols = cols - node_starts[graph]
    lower = torch.minimum(local_rows, local_cols)
    upper = torch.maximum(local_rows, local_cols)
    widths = node_counts[graph]

    triu_counts = node_counts * (node_counts - 1) // 2
    triu_starts = triu_counts.cumsum(0) - triu_counts
    within_graph = lower * (2 * widths - lower - 1) // 2 + upper - lower - 1
    return triu_starts[graph] + within_graph


def batched_triu_edge_layout(
    edge_index: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    batch: torch.Tensor,
    node_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one representative edge per pair and the full-to-triu mapping."""
    full_to_triu = batched_full_to_triu(edge_index, batch, node_counts)
    num_edges = edge_index[0].numel()
    triu_edge_positions = full_to_triu.new_full((num_edges // 2,), num_edges)
    triu_edge_positions.scatter_reduce_(
        0,
        full_to_triu,
        torch.arange(num_edges, device=edge_index[0].device),
        reduce="amin",
        include_self=True,
    )
    return triu_edge_positions, full_to_triu


class EdgeAligner:
    """Stateless helper for upper-triangle and symmetric edge alignment."""

    def symmetrize_edges(
        self,
        edge_index_triu: torch.Tensor,
        attrs: list[torch.Tensor],
        num_nodes: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Mirror upper-triangular edges into lexically sorted full edges."""
        row, col = edge_index_triu
        mask = row < col
        mirror_index = torch.stack([col[mask], row[mask]], dim=0)
        full_edge_index = torch.cat([edge_index_triu, mirror_index], dim=1)
        if num_nodes is None:
            num_nodes = int(full_edge_index.max().item()) + 1
        perm = (full_edge_index[0] * num_nodes + full_edge_index[1]).argsort()
        full_sorted = full_edge_index[:, perm]
        attrs_sorted = []
        for attr in attrs:
            full_attr = torch.cat([attr, attr[mask]], dim=0)
            attrs_sorted.append(full_attr[perm])
        return full_sorted, tuple(attrs_sorted)

    def get_canonical_upper_triangle_with_index(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        include_diag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return lexically sorted upper-triangle ``(edge_index, attr)``."""
        edge_index, edge_attr = sort_edge_index(edge_index, edge_attr)
        row, col = edge_index
        mask = row <= col if include_diag else row < col
        return edge_index[:, mask], edge_attr[mask]


EDGE_ALIGNER = EdgeAligner()


def sanitize_mol_correctly(
    mol: Chem.Mol, *, implicit_hydrogens: bool | None = False
) -> Chem.Mol | None:
    """Sanitize molecule in place while respecting explicit/implicit H."""
    for atom in mol.GetAtoms():
        if implicit_hydrogens is not None:
            atom.SetNoImplicit(not implicit_hydrogens)
        if atom.HasProp("_MolFileHCount"):
            atom.ClearProp("_MolFileHCount")

    flags = Chem.SanitizeFlags.SANITIZE_ALL
    if all(atom.GetNoImplicit() for atom in mol.GetAtoms()):
        flags &= ~Chem.SanitizeFlags.SANITIZE_ADJUSTHS

    err = Chem.SanitizeMol(mol, sanitizeOps=flags, catchErrors=True)
    if err:
        return None
    return mol


def mol_is_valid(
    mol: Chem.Mol | None,
    allow_radical: bool = False,
    allow_charged: bool = True,
) -> bool:
    """Check RDKit chemical validity without mutating the input molecule."""
    if mol is None or mol.GetNumAtoms() == 0:
        return False
    sanitized = sanitize_mol_correctly(Chem.Mol(mol), implicit_hydrogens=None)
    return not (
        sanitized is None
        or len(Chem.GetMolFrags(sanitized)) > 1
        or (not allow_radical and NumRadicalElectrons(sanitized) != 0)
        or (not allow_charged and Chem.GetFormalCharge(sanitized) != 0)
    )


def tensors_to_rdkit_mol(
    atom_types: list[str],
    coords: np.ndarray,
    charge_types: list[int],
    edge_types: list[Any],
    edge_index: list[tuple[int, int]] | list[list[int]],
    sanitize: bool = True,
    implicit_hydrogens: bool = False,
) -> Chem.Mol | None:
    """Construct an RDKit molecule with 3D coordinates, charges, and bonds."""
    edit_mol = Chem.EditableMol(Chem.Mol())
    for idx, atomic in enumerate(atom_types):
        atom = Chem.Atom(atomic)
        atom.SetFormalCharge(int(charge_types[idx]))
        atom.SetNoImplicit(not implicit_hydrogens)
        edit_mol.AddAtom(atom)

    mol = edit_mol.GetMol()
    conf = Chem.Conformer(len(atom_types))
    conf.SetPositions(np.ascontiguousarray(coords, dtype=np.float64))
    mol.AddConformer(conf, assignId=True)

    edit_mol = Chem.EditableMol(mol)
    for (start, end), bond_type in zip(edge_index, edge_types, strict=True):
        edit_mol.AddBond(int(start), int(end), bond_type)

    try:
        mol = edit_mol.GetMol()
        for atom in mol.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
    except Exception:  # noqa: BLE001
        return None

    if sanitize:
        return sanitize_mol_correctly(
            mol, implicit_hydrogens=implicit_hydrogens
        )
    return mol


def rdkit_to_token_payload(
    mol: Chem.Mol, vocab: Vocab, sanitize: bool = False
) -> dict[str, torch.Tensor]:
    """Convert an RDKit molecule with a 3D conformer to Morph token tensors."""
    if sanitize:
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
    if mol.GetNumConformers() == 0:
        msg = "from_rdkit requires a molecule with a 3D conformer"
        raise ValueError(msg)

    atoms = list(mol.GetAtoms())
    atom_types = torch.tensor(
        [vocab.atom_tokens.index(a.GetSymbol()) for a in atoms],
        dtype=torch.long,
    )
    charge_types = torch.tensor(
        [vocab.charge_tokens.index(str(a.GetFormalCharge())) for a in atoms],
        dtype=torch.long,
    )
    positions = torch.tensor(
        mol.GetConformer().GetPositions(), dtype=torch.float32
    )

    rows: list[int] = []
    cols: list[int] = []
    edge_types: list[int] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_type = vocab.edge_tokens.index(
            str(BOND_IDX_MAP[bond.GetBondType()])
        )
        rows.extend([i, j])
        cols.extend([j, i])
        edge_types.extend([edge_type, edge_type])
    neighbor_list = (
        torch.tensor([rows, cols], dtype=torch.long).t().contiguous()
        if rows
        else torch.empty((0, 2), dtype=torch.long)
    )
    return {
        "positions": positions,
        "atom_types": atom_types,
        "charge_types": charge_types,
        "edge_types": torch.tensor(edge_types, dtype=torch.long),
        "neighbor_list": neighbor_list,
    }


def iter_geometry(graph: Any) -> Iterator[Any]:
    """Yield a graph/batch and its recursive context graphs."""
    yield graph
    for context in getattr(graph, "contexts", {}).values():
        yield from iter_geometry(context)


def _remap_neighbor_list(
    mask: torch.Tensor,
    neighbor_list: torch.Tensor | None,
    num_nodes: int,
    node_index_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if neighbor_list is None or neighbor_list.numel() == 0:
        return neighbor_list, None, node_index_map
    device = neighbor_list.device
    if node_index_map is None:
        keep = mask.nonzero(as_tuple=True)[0]
        node_index_map = torch.full(
            (num_nodes,), -1, dtype=torch.long, device=device
        )
        node_index_map[keep] = torch.arange(keep.numel(), device=device)
    remapped = node_index_map[neighbor_list]
    edge_keep = (remapped[:, 0] >= 0) & (remapped[:, 1] >= 0)
    return remapped[edge_keep], edge_keep, node_index_map


_NODE_CONDITION_KEYS = ("keep_mask", "fragment_mask", "linker_mask", "anchors")
_SYSTEM_CONDITION_KEYS = (
    "y",
    "qed",
    "logp",
    "target_logp",
    "target_n_atoms",
)


class ChemAtomicData:
    """Single-molecule token-index geometric graph container."""

    __slots__ = (
        "_edge_extra_keys",
        "_node_extra_keys",
        "_system_extra_keys",
        "atom_types",
        "charge_types",
        "contexts",
        "edge_types",
        "extra",
        "is_auxiliary",
        "neighbor_list",
        "positions",
        "smiles",
    )

    _CORE_SLOTS = frozenset(__slots__)
    _NODE_CORE_FIELDS = (
        "positions",
        "atom_types",
        "charge_types",
        "is_auxiliary",
    )

    def __init__(
        self,
        positions: torch.Tensor,
        atom_types: torch.Tensor,
        charge_types: torch.Tensor | None = None,
        edge_types: torch.Tensor | None = None,
        neighbor_list: torch.Tensor | None = None,
        is_auxiliary: torch.Tensor | None = None,
        *,
        extra: dict[str, Any] | None = None,
        node_extra_keys: Iterable[str] = (),
        edge_extra_keys: Iterable[str] = (),
        system_extra_keys: Iterable[str] = (),
        smiles: str | None = None,
        contexts: dict[str, ChemAtomicData] | None = None,
    ) -> None:
        """Initialize single-graph Morph atomic data."""
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "atom_types", atom_types)
        object.__setattr__(self, "charge_types", charge_types)
        object.__setattr__(self, "edge_types", edge_types)
        object.__setattr__(self, "neighbor_list", neighbor_list)
        object.__setattr__(self, "is_auxiliary", is_auxiliary)
        object.__setattr__(
            self, "extra", dict(extra) if extra is not None else {}
        )
        object.__setattr__(self, "smiles", smiles)
        object.__setattr__(self, "_node_extra_keys", set(node_extra_keys))
        object.__setattr__(self, "_edge_extra_keys", set(edge_extra_keys))
        object.__setattr__(self, "_system_extra_keys", set(system_extra_keys))
        object.__setattr__(self, "contexts", dict(contexts or {}))

    def __setattr__(self, name: str, value: Any) -> None:
        """Set core slot, short alias, or extra attribute."""
        aliases = {
            "x": "positions",
            "a": "atom_types",
            "c": "charge_types",
            "e": "edge_types",
        }
        if name == "edge_index":
            object.__setattr__(
                self,
                "neighbor_list",
                None if value is None else value.t().contiguous().long(),
            )
        elif (slot := aliases.get(name)) is not None:
            object.__setattr__(self, slot, value)
        elif name in self._CORE_SLOTS:
            object.__setattr__(self, name, value)
        else:
            self.extra[name] = value

    def __getattr__(self, name: str) -> Any:
        """Look up dynamic attributes in ``extra``."""
        if name.startswith("__") or name == "extra":
            raise AttributeError(name)
        try:
            return self.extra[name]
        except (KeyError, AttributeError):
            raise AttributeError(name) from None

    def __contains__(self, key: str) -> bool:
        """Return whether ``key`` is populated on this graph."""
        if key in self._CORE_SLOTS:
            return getattr(self, key, None) is not None
        return key in self.extra

    def __getitem__(self, key: str) -> Any:
        """Attribute-style key lookup."""
        return getattr(self, key)

    @property
    def num_nodes(self) -> int:
        """Return number of nodes in the graph."""
        return int(self.positions.shape[0])

    @property
    def num_edges(self) -> int:
        """Return number of directed edges in the graph."""
        return (
            0
            if self.neighbor_list is None
            else int(self.neighbor_list.shape[0])
        )

    @property
    def device(self) -> torch.device:
        """Return device of ``positions``."""
        return self.positions.device

    @property
    def x(self) -> torch.Tensor:
        """Alias for ``positions``."""
        return self.positions

    @property
    def a(self) -> torch.Tensor:
        """Alias for ``atom_types``."""
        return self.atom_types

    @property
    def c(self) -> torch.Tensor | None:
        """Alias for ``charge_types``."""
        return self.charge_types

    @property
    def e(self) -> torch.Tensor | None:
        """Alias for ``edge_types``."""
        return self.edge_types

    @property
    def edge_index(self) -> torch.Tensor | None:
        """Return PyG-shaped ``(2, E)`` connectivity."""
        return None if self.neighbor_list is None else self.neighbor_list.t()

    @property
    def node_extra_keys(self) -> frozenset[str]:
        """Registered node-level extra keys."""
        return frozenset(self._node_extra_keys)

    @property
    def edge_extra_keys(self) -> frozenset[str]:
        """Registered edge-level extra keys."""
        return frozenset(self._edge_extra_keys)

    @property
    def system_extra_keys(self) -> frozenset[str]:
        """Registered graph-level extra keys."""
        return frozenset(self._system_extra_keys)

    def add_node_property(
        self, key: str, value: Any, node_dim: int = 0
    ) -> None:
        """Register a node-level tensor property."""
        del node_dim
        self.extra[key] = value
        self._node_extra_keys.add(key)
        self._edge_extra_keys.discard(key)
        self._system_extra_keys.discard(key)

    def add_edge_property(self, key: str, value: Any) -> None:
        """Register an edge-level tensor property."""
        self.extra[key] = value
        self._edge_extra_keys.add(key)
        self._node_extra_keys.discard(key)
        self._system_extra_keys.discard(key)

    def add_system_property(self, key: str, value: Any) -> None:
        """Register a graph-level tensor property."""
        self.extra[key] = value
        self._system_extra_keys.add(key)
        self._node_extra_keys.discard(key)
        self._edge_extra_keys.discard(key)

    def get_edge_types_triu(
        self, no_bond_idx: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return upper-triangular edge types and ``(2, E_triu)`` indices."""
        if self.edge_index is None or self.edge_index.numel() == 0:
            triu = torch.triu_indices(
                self.num_nodes, self.num_nodes, offset=1, device=self.device
            )
            types = torch.full(
                (triu.shape[1],),
                no_bond_idx,
                dtype=torch.long,
                device=self.device,
            )
            return types, triu
        dense = to_dense_adj(
            self.edge_index,
            edge_attr=self.edge_types,
            max_num_nodes=self.num_nodes,
        ).squeeze(0)
        if no_bond_idx != 0:
            present = (
                to_dense_adj(self.edge_index, max_num_nodes=self.num_nodes)
                .squeeze(0)
                .bool()
            )
            dense = dense.masked_fill(~present, no_bond_idx)
        edge_index_triu = torch.triu_indices(
            self.num_nodes, self.num_nodes, offset=1, device=self.device
        )
        return dense[edge_index_triu[0], edge_index_triu[1]], edge_index_triu

    def to_rdkit_mol(
        self,
        atom_tokens: list[str] | tuple[str, ...],
        edge_tokens: list[str] | tuple[str, ...],
        charge_tokens: list[str] | tuple[str, ...],
        sanitize: bool = True,
        *,
        implicit_hydrogens: bool | None = None,
    ) -> Chem.Mol | None:
        """Convert this graph to an RDKit molecule."""
        if self.num_nodes == 0:
            return None
        atom_toks = tuple(atom_tokens)
        edge_toks = tuple(edge_tokens)
        charge_toks = tuple(charge_tokens)

        atom_indices = self.atom_types.detach().cpu().numpy()
        positions = self.positions.detach().cpu().numpy()
        if self.charge_types is not None:
            charge_indices = self.charge_types.detach().cpu().numpy()
            charges = [int(charge_toks[int(idx)]) for idx in charge_indices]
        else:
            charges = [0] * self.num_nodes
        atom_names = [atom_toks[int(idx)] for idx in atom_indices]

        bond_types: list[Any] = []
        bond_indices: list[list[int]] = []
        if self.num_nodes > 1 and "<NO_BOND>" in edge_toks:
            edge_types_triu, edge_index_triu = self.get_edge_types_triu(
                no_bond_idx=edge_toks.index("<NO_BOND>")
            )
            indices = (
                edge_types_triu.detach()
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            is_bond = np.array([tok != "<NO_BOND>" for tok in edge_toks])[
                indices
            ]
            bond_indices = (
                edge_index_triu.detach().cpu().numpy()[:, is_bond].T.tolist()
            )
            bond_types = [
                IDX_BOND_MAP[int(edge_toks[idx])] for idx in indices[is_bond]
            ]

        return tensors_to_rdkit_mol(
            atom_names,
            positions,
            charges,
            bond_types,
            bond_indices,
            sanitize=sanitize,
            implicit_hydrogens=(
                "H" not in atom_toks
                if implicit_hydrogens is None
                else implicit_hydrogens
            ),
        )

    def to_rdkit(self, vocab: Vocab, sanitize: bool = True) -> Chem.Mol | None:
        """Convert this graph to RDKit using ``vocab``."""
        return self.to_rdkit_mol(
            vocab.atom_tokens,
            vocab.edge_tokens,
            vocab.charge_tokens,
            sanitize=sanitize,
        )

    @classmethod
    def from_rdkit(
        cls, mol: Chem.Mol, vocab: Vocab, sanitize: bool = False
    ) -> ChemAtomicData:
        """Construct a graph from an RDKit molecule."""
        return cls(**rdkit_to_token_payload(mol, vocab, sanitize))

    def filter_nodes(
        self, mask: torch.Tensor, node_index_map: torch.Tensor | None = None
    ) -> ChemAtomicData:
        """Return a graph containing only nodes selected by ``mask``."""
        mask = mask.to(torch.bool).view(-1)
        neighbor_list, edge_keep, _ = _remap_neighbor_list(
            mask, self.neighbor_list, self.num_nodes, node_index_map
        )
        extra = dict(self.extra)
        for key in self._node_extra_keys:
            val = extra.get(key)
            if isinstance(val, torch.Tensor):
                extra[key] = val[mask]
        if edge_keep is not None:
            for key in self._edge_extra_keys:
                val = extra.get(key)
                if isinstance(val, torch.Tensor):
                    extra[key] = val[edge_keep]

        return type(self)(
            positions=self.positions[mask],
            atom_types=self.atom_types[mask],
            charge_types=(
                None if self.charge_types is None else self.charge_types[mask]
            ),
            edge_types=(
                self.edge_types
                if self.edge_types is None or edge_keep is None
                else self.edge_types[edge_keep]
            ),
            neighbor_list=neighbor_list,
            is_auxiliary=(
                None if self.is_auxiliary is None else self.is_auxiliary[mask]
            ),
            extra=extra,
            node_extra_keys=self._node_extra_keys,
            edge_extra_keys=self._edge_extra_keys,
            system_extra_keys=self._system_extra_keys,
            smiles=self.smiles,
            contexts=self.contexts,
        )

    def clone(self) -> ChemAtomicData:
        """Deep-clone tensors and context graphs."""

        def _copy(value: Any) -> Any:
            return value.clone() if isinstance(value, torch.Tensor) else value

        return type(self)(
            positions=_copy(self.positions),
            atom_types=_copy(self.atom_types),
            charge_types=_copy(self.charge_types),
            edge_types=_copy(self.edge_types),
            neighbor_list=_copy(self.neighbor_list),
            is_auxiliary=_copy(self.is_auxiliary),
            extra={k: _copy(v) for k, v in self.extra.items()},
            node_extra_keys=self._node_extra_keys,
            edge_extra_keys=self._edge_extra_keys,
            system_extra_keys=self._system_extra_keys,
            smiles=self.smiles,
            contexts={k: v.clone() for k, v in self.contexts.items()},
        )


def make_chem_atomic(
    x: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor | None = None,
    e: torch.Tensor | None = None,
    edge_index: torch.Tensor | None = None,
    **conditions: Any,
) -> ChemAtomicData:
    """Build a ``ChemAtomicData`` graph from short-form tensor arguments."""
    graph = ChemAtomicData(
        positions=x,
        atom_types=a.long(),
        charge_types=None if c is None else c.long(),
        edge_types=None if e is None else e.long(),
        neighbor_list=(
            None if edge_index is None else edge_index.t().contiguous().long()
        ),
    )
    for key, value in conditions.items():
        if value is None:
            continue
        if key in _NODE_CONDITION_KEYS:
            graph.add_node_property(key, value)
        elif key in _SYSTEM_CONDITION_KEYS:
            graph.add_system_property(key, value)
        else:
            setattr(graph, key, value)
    return graph


def project_molecule_to_representation(
    mol: ChemAtomicData, vocab: Vocab, mode: Representation
) -> ChemAtomicData:
    """Project canonical ``ChemAtomicData`` onto the run's representation."""
    n = mol.positions.shape[0]
    device = mol.positions.device
    if not mode.requires_topology:
        edge_index = build_fully_connected_edge_index(n, device=device)
        mol.neighbor_list = edge_index.t().contiguous()
        mol.edge_types = torch.zeros(
            mol.neighbor_list.shape[0], dtype=torch.long, device=device
        )
    if not mode.requires_charges:
        mol.charge_types = torch.full(
            (n,), neutral_charge_index(vocab), dtype=torch.long, device=device
        )
    return mol


def evaluation_pair(
    source: ChemAtomicData, target: ChemAtomicData | None = None
) -> tuple[ChemAtomicData, ChemAtomicData | None]:
    """Complete a scaffold source graph and mark every input atom retained."""
    keep_mask = torch.ones(
        source.num_nodes, dtype=torch.long, device=source.device
    )
    n_nodes = source.num_nodes
    edge_index = build_fully_connected_edge_index(
        n_nodes, device=source.device
    )
    edge_dtype = source.e.dtype if source.e is not None else torch.long
    dense = torch.zeros(
        (n_nodes, n_nodes), dtype=edge_dtype, device=source.device
    )
    if (
        source.edge_index is not None
        and source.e is not None
        and source.edge_index.numel() > 0
    ):
        dense[source.edge_index[0], source.edge_index[1]] = source.e
    out = source.clone()
    out.edge_index = edge_index.long()
    out.edge_types = dense[edge_index[0], edge_index[1]].long()
    out.add_node_property("keep_mask", keep_mask)
    return out, target


class ChemBatch:
    """A batch of Morph graphs stored as graph-contiguous flat tensors."""

    _ALIASES = {
        "x": "positions",
        "a": "atom_types",
        "c": "charge_types",
        "e": "edge_types",
    }
    _INTERNAL_ATTRS = frozenset(
        {
            "_data",
            "_keys",
            "_batch_idx",
            "_node_counts",
            "_edge_counts",
            "_num_graphs",
            "_max_seqlen_cache",
            "contexts",
        }
    )

    def __init__(
        self,
        *,
        data: dict[str, torch.Tensor],
        keys: dict[str, set[str]],
        batch_idx: torch.Tensor,
        node_counts: torch.Tensor,
        edge_counts: torch.Tensor,
        num_graphs: int,
        max_seqlen: int | None = None,
        contexts: dict[str, ChemBatch] | None = None,
    ) -> None:
        """Initialize a flat-tensor molecular batch."""
        object.__setattr__(self, "_data", data)
        object.__setattr__(
            self, "_keys", {lvl: set(keys.get(lvl, ())) for lvl in keys}
        )
        for level in ("node", "edge", "system"):
            self._keys.setdefault(level, set())
        object.__setattr__(self, "_batch_idx", batch_idx.long())
        object.__setattr__(self, "_node_counts", node_counts.long())
        object.__setattr__(self, "_edge_counts", edge_counts.long())
        object.__setattr__(self, "_num_graphs", int(num_graphs))
        object.__setattr__(self, "_max_seqlen_cache", max_seqlen)
        object.__setattr__(self, "contexts", dict(contexts or {}))

    def __getattr__(self, name: str) -> Any:
        """Look up dynamic keys in ``_data``."""
        data = self.__dict__.get("_data")
        if data is not None and name in data:
            return data[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Set internal field, alias, or tensor entry in ``_data``."""
        if name == "edge_index":
            self._data["edge_index"] = value.long().contiguous()
        elif name == "neighbor_list":
            self._data["edge_index"] = value.t().long().contiguous()
        elif name == "batch":
            object.__setattr__(self, "_batch_idx", value.long())
        elif (key := self._ALIASES.get(name)) is not None:
            self._data[key] = value
        elif name in self.__dict__.get("_data", {}):
            self._data[name] = value
        else:
            object.__setattr__(self, name, value)

    def __contains__(self, key: str) -> bool:
        """Return whether ``key`` is stored in ``_data``."""
        if key == "neighbor_list":
            key = "edge_index"
        return key in self._data

    def __getitem__(self, key: str) -> Any:
        """Indexing lookup into ``_data``."""
        if key == "neighbor_list":
            return self.neighbor_list
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Indexing assignment into ``_data``."""
        if key == "neighbor_list":
            self.neighbor_list = value
        else:
            self._data[key] = value

    def __len__(self) -> int:
        """Return number of graphs in the batch."""
        return self.num_graphs

    @property
    def keys(self) -> dict[str, set[str]]:
        """Return registered key sets by level."""
        return self._keys

    @property
    def device(self) -> torch.device:
        """Return device of ``positions``."""
        return self.positions.device

    @property
    def x(self) -> torch.Tensor:
        """Alias for ``positions``."""
        return self.positions

    @property
    def a(self) -> torch.Tensor:
        """Alias for ``atom_types``."""
        return self.atom_types

    @property
    def c(self) -> torch.Tensor | None:
        """Alias for ``charge_types``."""
        return self._data.get("charge_types")

    @property
    def e(self) -> torch.Tensor | None:
        """Alias for ``edge_types``."""
        return self._data.get("edge_types")

    @property
    def edge_index(self) -> torch.Tensor:
        """Return ``(2, E)`` directed connectivity."""
        return self._data["edge_index"]

    @property
    def neighbor_list(self) -> torch.Tensor:
        """Return ``(E, 2)`` neighbor list."""
        return self.edge_index.t()

    @property
    def batch(self) -> torch.Tensor:
        """Return ``(N,)`` graph assignment indices."""
        return self._batch_idx

    @property
    def batch_idx(self) -> torch.Tensor:
        """Return ``(N,)`` graph assignment indices."""
        return self._batch_idx

    @property
    def batch_size(self) -> int:
        """Return number of graphs in the batch."""
        return self._num_graphs

    @property
    def num_graphs(self) -> int:
        """Return number of graphs in the batch."""
        return self._num_graphs

    @property
    def num_nodes(self) -> int:
        """Return total number of nodes across all graphs."""
        return int(self.positions.shape[0])

    @property
    def num_edges(self) -> int:
        """Return total number of directed edges across all graphs."""
        return int(self.edge_index.shape[1])

    @property
    def num_nodes_per_graph(self) -> torch.Tensor:
        """Return ``(B,)`` node counts per graph."""
        return self._node_counts

    @property
    def num_edges_per_graph(self) -> torch.Tensor:
        """Return ``(B,)`` directed edge counts per graph."""
        return self._edge_counts

    @property
    def max_seqlen(self) -> int:
        """Return maximum node count across graphs in this batch."""
        cached = self._max_seqlen_cache
        if cached is None:
            cached = (
                int(self._node_counts.max().item())
                if self._node_counts.numel() > 0
                else 0
            )
            object.__setattr__(self, "_max_seqlen_cache", cached)
        return cached

    def unpack(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return ``(x, a, c, e, edge_index, batch)``."""
        return self.x, self.a, self.c, self.e, self.edge_index, self.batch

    def remove_com(self, x_mean: torch.Tensor | None = None) -> torch.Tensor:
        """Remove per-graph center of mass from this batch and its contexts."""
        return batch_remove_com(self, x_mean)

    def _extra_attrs(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in self._INTERNAL_ATTRS
        }

    def clone(self) -> ChemBatch:
        """Deep-clone all tensors and contexts."""
        out = type(self)(
            data={k: v.clone() for k, v in self._data.items()},
            keys={lvl: set(names) for lvl, names in self._keys.items()},
            batch_idx=self._batch_idx.clone(),
            node_counts=self._node_counts.clone(),
            edge_counts=self._edge_counts.clone(),
            num_graphs=self._num_graphs,
            max_seqlen=self._max_seqlen_cache,
            contexts={k: v.clone() for k, v in self.contexts.items()},
        )
        for key, val in self._extra_attrs().items():
            object.__setattr__(
                out, key, val.clone() if hasattr(val, "clone") else val
            )
        return out

    @staticmethod
    def _move_tensor(
        value: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype | None,
        non_blocking: bool,
    ) -> torch.Tensor:
        target_dtype = (
            dtype if dtype is not None and value.is_floating_point() else None
        )
        return value.to(
            device=device, dtype=target_dtype, non_blocking=non_blocking
        )

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> ChemBatch:
        """Return a moved copy of this batch."""
        return self.clone().to_inplace(
            device, dtype=dtype, non_blocking=non_blocking
        )

    def to_inplace(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
        non_blocking: bool = True,
    ) -> ChemBatch:
        """Move tensors in place to ``device``."""
        dev = torch.device(device)
        for key, val in self._data.items():
            self._data[key] = self._move_tensor(val, dev, dtype, non_blocking)
        object.__setattr__(
            self,
            "_batch_idx",
            self._batch_idx.to(device=dev, non_blocking=non_blocking),
        )
        object.__setattr__(
            self,
            "_node_counts",
            self._node_counts.to(device=dev, non_blocking=non_blocking),
        )
        object.__setattr__(
            self,
            "_edge_counts",
            self._edge_counts.to(device=dev, non_blocking=non_blocking),
        )
        for key, val in self._extra_attrs().items():
            if isinstance(val, ChemBatch):
                val.to_inplace(dev, dtype=dtype, non_blocking=non_blocking)
            elif isinstance(val, torch.Tensor):
                object.__setattr__(
                    self,
                    key,
                    self._move_tensor(val, dev, dtype, non_blocking),
                )
        for context in self.contexts.values():
            context.to_inplace(dev, dtype=dtype, non_blocking=non_blocking)
        return self

    def to_data_list(self) -> list[ChemAtomicData]:
        """Split this batch into per-graph ``ChemAtomicData`` instances."""
        node_counts = self._node_counts.tolist()
        edge_counts = self._edge_counts.tolist()
        node_offsets = [0]
        edge_offsets = [0]
        for cnt in node_counts:
            node_offsets.append(node_offsets[-1] + cnt)
        for cnt in edge_counts:
            edge_offsets.append(edge_offsets[-1] + cnt)

        graphs: list[ChemAtomicData] = []
        smiles = getattr(self, "smiles", None)
        contexts = {k: v.to_data_list() for k, v in self.contexts.items()}
        core_node = {"positions", "atom_types", "charge_types", "is_auxiliary"}
        core_edge = {"edge_index", "edge_types"}
        for g_idx in range(self.num_graphs):
            n_slice = slice(node_offsets[g_idx], node_offsets[g_idx + 1])
            e_slice = slice(edge_offsets[g_idx], edge_offsets[g_idx + 1])
            edge_idx = self.edge_index[:, e_slice] - node_offsets[g_idx]

            extra: dict[str, Any] = {}
            for key in self._keys["node"] - core_node:
                extra[key] = self._data[key][n_slice]
            for key in self._keys["edge"] - core_edge:
                extra[key] = self._data[key][e_slice]
            for key in self._keys["system"]:
                extra[key] = self._data[key][g_idx : g_idx + 1]

            graphs.append(
                ChemAtomicData(
                    positions=self.positions[n_slice],
                    atom_types=self.atom_types[n_slice],
                    charge_types=(
                        None
                        if "charge_types" not in self
                        else self.charge_types[n_slice]
                    ),
                    edge_types=(
                        None
                        if "edge_types" not in self
                        else self.edge_types[e_slice]
                    ),
                    neighbor_list=edge_idx.t().contiguous(),
                    is_auxiliary=(
                        None
                        if "is_auxiliary" not in self
                        else self.is_auxiliary[n_slice]
                    ),
                    extra=extra,
                    node_extra_keys=self._keys["node"] - core_node,
                    edge_extra_keys=self._keys["edge"] - core_edge,
                    system_extra_keys=self._keys["system"],
                    smiles=(
                        smiles[g_idx]
                        if isinstance(smiles, (list, tuple))
                        else smiles
                    ),
                    contexts={k: vals[g_idx] for k, vals in contexts.items()},
                )
            )
        return graphs

    @classmethod
    def from_data_list(cls, graphs: Iterable[ChemAtomicData]) -> ChemBatch:
        """Collate an iterable of ``ChemAtomicData`` into a ``ChemBatch``."""
        return chembatch_from_graphs(list(graphs), attach_smiles=True)


def batch_unpack(batch: ChemBatch) -> tuple[Any, ...]:
    """Return ``(x, a, c, e, edge_index, batch_idx)`` from ``batch``."""
    return batch.unpack()


def batch_remove_com(
    batch: ChemBatch, x_mean: torch.Tensor | None = None
) -> torch.Tensor:
    """Remove per-graph coordinate mean, including co-framed contexts."""
    positions = batch.positions
    if x_mean is None:
        if (
            not batch.contexts
            and batch.num_nodes > 0
            and int(batch.batch.max().item()) + 1 == batch.num_graphs
        ):
            centered = remove_mean_pyG(positions.float(), batch.batch).to(
                dtype=positions.dtype
            )
            x_mean = unsorted_segment_sum(
                positions, batch.batch, batch.num_graphs
            ) / batch.num_nodes_per_graph.clamp(min=1).unsqueeze(1)
            batch.positions = centered
            return x_mean
        x_mean = unsorted_segment_sum(positions, batch.batch, batch.num_graphs)
        x_mean = x_mean / batch.num_nodes_per_graph.clamp(min=1).unsqueeze(1)
    for graph in iter_geometry(batch):
        if graph.positions.numel() > 0:
            graph.positions = graph.positions - x_mean[graph.batch]
    return x_mean


def batch_translate(batch: ChemBatch, translation: torch.Tensor) -> None:
    """Translate a batch and its geometric contexts by one vector per graph."""
    if translation.shape != (batch.num_graphs, batch.positions.shape[-1]):
        msg = (
            "translation must have shape "
            f"({batch.num_graphs}, {batch.positions.shape[-1]})"
        )
        raise ValueError(msg)
    for graph in iter_geometry(batch):
        if graph.positions.numel() > 0:
            graph.positions.add_(translation[graph.batch])


def _chem_batch_from_level_data(
    *,
    node_data: dict[str, torch.Tensor],
    edge_data: dict[str, torch.Tensor],
    system_data: dict[str, torch.Tensor],
    edge_index: torch.Tensor,
    node_counts: torch.Tensor,
    edge_counts: torch.Tensor,
    batch_idx: torch.Tensor,
    num_graphs: int,
) -> ChemBatch:
    data = {
        **node_data,
        **edge_data,
        **system_data,
        "edge_index": edge_index,
    }
    return ChemBatch(
        data=data,
        keys={
            "node": set(node_data),
            "edge": set(edge_data) | {"edge_index"},
            "system": set(system_data),
        },
        batch_idx=batch_idx,
        node_counts=node_counts,
        edge_counts=edge_counts,
        num_graphs=num_graphs,
    )


def filter_nodes(
    data: ChemAtomicData | ChemBatch, mask: torch.Tensor
) -> ChemAtomicData | ChemBatch:
    """Keep selected nodes, drop dangling edges, and preserve graph IDs."""
    if isinstance(data, ChemAtomicData):
        return data.filter_nodes(mask)

    mask = mask.to(torch.bool).view(-1)
    batch_idx = data.batch
    keep = mask.nonzero(as_tuple=True)[0]
    mapping = torch.full(
        (mask.numel(),), -1, dtype=torch.long, device=data.device
    )
    mapping[keep] = torch.arange(keep.numel(), device=data.device)

    edge_index = data.edge_index
    if edge_index.numel() > 0:
        remapped = mapping[edge_index]
        edge_keep = torch.where((remapped[0] >= 0) & (remapped[1] >= 0))[0]
        new_edge_index = remapped[:, edge_keep]
        edge_graph = batch_idx[edge_index[0, edge_keep]]
    else:
        edge_keep = torch.empty(0, dtype=torch.long, device=data.device)
        new_edge_index = edge_index
        edge_graph = torch.empty(0, dtype=torch.long, device=data.device)

    new_batch_idx = batch_idx[keep]
    node_counts = torch.bincount(new_batch_idx, minlength=data.num_graphs)
    edge_counts = torch.bincount(edge_graph, minlength=data.num_graphs)
    node_data = {key: data[key][keep] for key in data.keys["node"]}
    edge_data = {
        key: data[key][edge_keep]
        for key in data.keys["edge"]
        if key != "edge_index"
    }
    system_data = {key: data[key] for key in data.keys["system"]}
    result = _chem_batch_from_level_data(
        node_data=node_data,
        edge_data=edge_data,
        system_data=system_data,
        edge_index=new_edge_index,
        node_counts=node_counts,
        edge_counts=edge_counts,
        batch_idx=new_batch_idx,
        num_graphs=data.num_graphs,
    )
    result.contexts.update(data.contexts)
    return result


def batch_from_flat(
    positions: torch.Tensor,
    atom_types: torch.Tensor,
    charge_types: torch.Tensor | None,
    edge_types: torch.Tensor | None,
    edge_index: torch.Tensor | None,
    batch_idx: torch.Tensor,
    *,
    num_graphs: int | None = None,
    node_extras: dict[str, torch.Tensor] | None = None,
    edge_extras: dict[str, torch.Tensor] | None = None,
    system_extras: dict[str, torch.Tensor] | None = None,
    _already_sorted: bool = False,
    _node_counts: torch.Tensor | None = None,
    _edge_counts: torch.Tensor | None = None,
) -> ChemBatch:
    """Build a graph-contiguous ``ChemBatch`` from flat tensors."""
    batch_idx = batch_idx.long()
    if num_graphs is None:
        num_graphs = (
            int(batch_idx.max().item()) + 1 if batch_idx.numel() else 0
        )
    node_extras = node_extras or {}
    edge_extras = edge_extras or {}
    system_extras = system_extras or {}
    device = positions.device

    if _already_sorted:
        sorted_batch = batch_idx
        node_data = {"positions": positions, "atom_types": atom_types}
        if charge_types is not None:
            node_data["charge_types"] = charge_types
        node_data.update(node_extras)
        inverse = None
    else:
        order = torch.argsort(batch_idx, stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=device)
        sorted_batch = batch_idx[order]
        node_data = {
            "positions": positions[order],
            "atom_types": atom_types[order],
        }
        if charge_types is not None:
            node_data["charge_types"] = charge_types[order]
        node_data.update({k: v[order] for k, v in node_extras.items()})

    node_counts = (
        _node_counts
        if _node_counts is not None
        else torch.bincount(sorted_batch, minlength=num_graphs)
    )

    if edge_index is None:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    else:
        edge_index = edge_index.long()
    edge_data: dict[str, torch.Tensor] = {}
    edge_counts = (
        _edge_counts
        if _edge_counts is not None
        else torch.zeros(num_graphs, dtype=torch.long, device=device)
    )
    if edge_index.numel() > 0:
        edge_graph = batch_idx[edge_index[0]]
        if _already_sorted:
            if edge_types is not None:
                edge_data["edge_types"] = edge_types
            edge_data.update(edge_extras)
        else:
            assert inverse is not None
            edge_order = torch.argsort(edge_graph, stable=True)
            edge_index = inverse[edge_index][:, edge_order].contiguous()
            if edge_types is not None:
                edge_data["edge_types"] = edge_types[edge_order]
            edge_data.update(
                {k: v[edge_order] for k, v in edge_extras.items()}
            )
        if _edge_counts is None:
            edge_counts = torch.bincount(edge_graph, minlength=num_graphs)
    elif edge_types is not None:
        edge_data["edge_types"] = edge_types

    return _chem_batch_from_level_data(
        node_data=node_data,
        edge_data=edge_data,
        system_data=dict(system_extras),
        edge_index=edge_index,
        node_counts=node_counts,
        edge_counts=edge_counts,
        batch_idx=sorted_batch,
        num_graphs=num_graphs,
    )


def _common_extra_keys(graphs: list[ChemAtomicData], attr: str) -> set[str]:
    if not graphs:
        return set()
    common = set(getattr(graphs[0], attr))
    for graph in graphs[1:]:
        common.intersection_update(getattr(graph, attr))
    return common


def chembatch_from_graphs(
    graphs: list[ChemAtomicData],
    *,
    node_extra_keys: tuple[str, ...] = (),
    edge_extra_keys: tuple[str, ...] = (),
    system_extra_keys: tuple[str, ...] = (),
    attach_smiles: bool = False,
    context_names: tuple[str, ...] = (),
) -> ChemBatch:
    """Collate a list of ``ChemAtomicData`` graphs and their contexts."""
    graphs = list(graphs)
    if not graphs:
        msg = "cannot batch an empty graph list"
        raise ValueError(msg)
    node_keys = set(node_extra_keys) | _common_extra_keys(
        graphs, "node_extra_keys"
    )
    edge_keys = set(edge_extra_keys) | _common_extra_keys(
        graphs, "edge_extra_keys"
    )
    system_keys = set(system_extra_keys) | _common_extra_keys(
        graphs, "system_extra_keys"
    )

    def _gather(keys: set[str]) -> dict[str, torch.Tensor]:
        gathered: dict[str, torch.Tensor] = {}
        for key in keys:
            vals = [g.extra.get(key) for g in graphs]
            if all(isinstance(v, torch.Tensor) for v in vals):
                gathered[key] = torch.cat(vals)  # type: ignore[arg-type]
        return gathered

    positions = torch.cat([g.positions for g in graphs])
    atom_types = torch.cat([g.atom_types for g in graphs])
    charge_types = (
        torch.cat([g.charge_types for g in graphs])  # type: ignore[misc]
        if all(g.charge_types is not None for g in graphs)
        else None
    )
    edge_types = (
        torch.cat([g.edge_types for g in graphs])  # type: ignore[misc]
        if all(g.edge_types is not None for g in graphs)
        else None
    )
    node_extras = _gather(node_keys)
    if all(g.is_auxiliary is not None for g in graphs):
        node_extras["is_auxiliary"] = torch.cat(
            [g.is_auxiliary for g in graphs]  # type: ignore[misc]
        )

    device = positions.device
    edge_parts: list[torch.Tensor] = []
    batch_parts: list[torch.Tensor] = []
    offset = 0
    for g_idx, graph in enumerate(graphs):
        if graph.edge_index is not None and graph.edge_index.numel() > 0:
            edge_parts.append(graph.edge_index + offset)
        batch_parts.append(
            torch.full(
                (graph.num_nodes,), g_idx, dtype=torch.long, device=device
            )
        )
        offset += graph.num_nodes
    edge_index = (
        torch.cat(edge_parts, dim=1)
        if edge_parts
        else torch.empty((2, 0), dtype=torch.long, device=device)
    )
    batch = batch_from_flat(
        positions,
        atom_types,
        charge_types,
        edge_types,
        edge_index,
        torch.cat(batch_parts),
        num_graphs=len(graphs),
        node_extras=node_extras,
        edge_extras=_gather(edge_keys),
        system_extras=_gather(system_keys),
        _already_sorted=True,
    )
    object.__setattr__(
        batch, "_max_seqlen_cache", max(g.num_nodes for g in graphs)
    )

    all_ctx_names = sorted(
        set(context_names) | {k for g in graphs for k in g.contexts}
    )
    for name in all_ctx_names:
        proto = next(
            (g.contexts[name] for g in graphs if name in g.contexts),
            graphs[0],
        )
        empty = ChemAtomicData(
            positions=proto.positions[:0],
            atom_types=proto.atom_types[:0],
            charge_types=None if proto.c is None else proto.c[:0],
            edge_types=None if proto.e is None else proto.e[:0],
            neighbor_list=(
                None
                if proto.neighbor_list is None
                else proto.neighbor_list[:0]
            ),
            is_auxiliary=(
                None if proto.is_auxiliary is None else proto.is_auxiliary[:0]
            ),
            extra={
                k: (
                    torch.zeros_like(proto.extra[k])
                    if k in proto.system_extra_keys
                    else proto.extra[k][:0]
                )
                for k in (
                    proto.node_extra_keys
                    | proto.edge_extra_keys
                    | proto.system_extra_keys
                )
                if isinstance(proto.extra.get(k), torch.Tensor)
            },
            node_extra_keys=proto.node_extra_keys,
            edge_extra_keys=proto.edge_extra_keys,
            system_extra_keys=proto.system_extra_keys,
        )
        batch.contexts[name] = chembatch_from_graphs(
            [g.contexts.get(name, empty) for g in graphs],
            attach_smiles=attach_smiles,
        )
    if attach_smiles:
        smiles = [g.smiles for g in graphs]
        if any(s is not None for s in smiles):
            batch.smiles = smiles
    return batch


@dataclass
class InsertedAtoms:
    """Flat features of freshly inserted atoms."""

    x: torch.Tensor
    a: torch.Tensor
    c: torch.Tensor
    batch: torch.Tensor | None = None

    def __getitem__(self, idx: Any) -> InsertedAtoms:
        """Select matching position, atom, charge, and batch entries."""
        return InsertedAtoms(
            self.x[idx],
            self.a[idx],
            self.c[idx],
            None if self.batch is None else self.batch[idx],
        )


class _TensorRecord:
    """Shared tensor device/clone operations for nested insertion records."""

    def clone(self) -> Any:
        """Clone every tensor field recursively."""
        return replace(  # type: ignore[type-var]
            self,
            **{
                f.name: getattr(self, f.name).clone()
                for f in fields(self)  # type: ignore[arg-type]
            },
        )

    def to_inplace(
        self, device: torch.device | str, non_blocking: bool = True
    ) -> Any:
        """Move all tensors to ``device`` in place."""
        for f in fields(self):  # type: ignore[arg-type]
            val = getattr(self, f.name)
            if isinstance(val, _TensorRecord):
                val.to_inplace(device, non_blocking=non_blocking)
            else:
                setattr(
                    self, f.name, val.to(device, non_blocking=non_blocking)
                )
        return self


@dataclass
class BondsToExisting(_TensorRecord):
    """Target or predicted bonds connecting inserted to existing atoms."""

    spawn_idx: torch.Tensor
    existing_idx: torch.Tensor
    inserted_idx: torch.Tensor
    bond_type: torch.Tensor

    def endpoint_pairs(self) -> torch.Tensor:
        """Return ``(2, M)`` stacked ``(existing_idx, inserted_idx)`` pairs."""
        return torch.stack([self.existing_idx, self.inserted_idx], dim=0)


@dataclass
class BondsBetweenInserted(_TensorRecord):
    """Target or predicted bonds between pairs of newly inserted atoms."""

    spawn_src_idx: torch.Tensor
    spawn_dst_idx: torch.Tensor
    src_idx: torch.Tensor
    dst_idx: torch.Tensor
    bond_type: torch.Tensor

    def pair_indices(self) -> torch.Tensor:
        """Return ``(2, M)`` stacked ``(src_idx, dst_idx)`` pairs."""
        return torch.stack([self.src_idx, self.dst_idx], dim=0)


@dataclass
class InsertionTargets(_TensorRecord):
    """Supervision record for pending insertions in one graph or a batch."""

    positions: torch.Tensor
    atom_types: torch.Tensor
    charge_types: torch.Tensor
    spawn_node_idx: torch.Tensor
    bonds_to_existing: BondsToExisting
    bonds_between_inserted: BondsBetweenInserted
    nearest_node_idx: torch.Tensor
    nearest_ins_idx: torch.Tensor

    @property
    def num_nodes(self) -> int:
        """Return number of future-inserted atoms."""
        return int(self.positions.shape[0])

    @staticmethod
    def empty(
        positions: torch.Tensor,
        atom_types: torch.Tensor,
        charge_types: torch.Tensor,
        device: torch.device,
    ) -> InsertionTargets:
        """Create an empty insertion target with zero supervised bonds."""
        empty_idx = torch.empty((0,), device=device, dtype=torch.long)
        return InsertionTargets(
            positions=positions,
            atom_types=atom_types,
            charge_types=charge_types,
            spawn_node_idx=empty_idx,
            bonds_to_existing=BondsToExisting(
                empty_idx, empty_idx, empty_idx, empty_idx
            ),
            bonds_between_inserted=BondsBetweenInserted(
                empty_idx, empty_idx, empty_idx, empty_idx, empty_idx
            ),
            nearest_node_idx=empty_idx,
            nearest_ins_idx=empty_idx,
        )


def collate_insertion_targets(
    targets: list[InsertionTargets], current_node_counts: list[int]
) -> InsertionTargets:
    """Concatenate per-graph ``InsertionTargets`` with offset index spaces."""
    if not targets or len(targets) != len(current_node_counts):
        msg = "Expected one insertion target per current graph"
        raise ValueError(msg)
    node_offsets = list(accumulate(current_node_counts, initial=0))[:-1]
    ins_offsets = list(accumulate((t.num_nodes for t in targets), initial=0))[
        :-1
    ]

    def _cat(
        records: list[Any], name: str, offsets: list[int] | None = None
    ) -> torch.Tensor:
        vals = [getattr(r, name) for r in records]
        if offsets is not None:
            vals = [v + off for v, off in zip(vals, offsets, strict=True)]
        return torch.cat(vals)

    existing = [t.bonds_to_existing for t in targets]
    inserted = [t.bonds_between_inserted for t in targets]
    return InsertionTargets(
        positions=_cat(targets, "positions"),
        atom_types=_cat(targets, "atom_types"),
        charge_types=_cat(targets, "charge_types"),
        spawn_node_idx=_cat(targets, "spawn_node_idx", node_offsets),
        nearest_node_idx=_cat(targets, "nearest_node_idx", node_offsets),
        nearest_ins_idx=_cat(targets, "nearest_ins_idx", ins_offsets),
        bonds_to_existing=BondsToExisting(
            spawn_idx=_cat(existing, "spawn_idx", node_offsets),
            existing_idx=_cat(existing, "existing_idx", node_offsets),
            inserted_idx=_cat(existing, "inserted_idx", ins_offsets),
            bond_type=_cat(existing, "bond_type"),
        ),
        bonds_between_inserted=BondsBetweenInserted(
            spawn_src_idx=_cat(inserted, "spawn_src_idx", node_offsets),
            spawn_dst_idx=_cat(inserted, "spawn_dst_idx", node_offsets),
            src_idx=_cat(inserted, "src_idx", ins_offsets),
            dst_idx=_cat(inserted, "dst_idx", ins_offsets),
            bond_type=_cat(inserted, "bond_type"),
        ),
    )


def insertion_pair_indices(
    ins_batch: torch.Tensor,
    spawn_orig_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build intra-graph upper-triangular inserted-atom pairs."""
    if ins_batch.numel() == 0:
        empty = ins_batch.new_zeros(0, dtype=torch.long)
        return empty, empty.clone(), empty.clone(), empty.clone()

    counts = torch.bincount(ins_batch)
    max_count = int(counts.max().item())
    if max_count < 2:
        empty = ins_batch.new_zeros(0, dtype=torch.long)
        return empty, empty.clone(), empty.clone(), empty.clone()

    local_src, local_dst = torch.triu_indices(
        max_count, max_count, offset=1, device=ins_batch.device
    )
    graph_idx, pair_idx = torch.where(
        local_dst.unsqueeze(0) < counts.unsqueeze(1)
    )
    offsets = counts.cumsum(0) - counts
    src = offsets[graph_idx] + local_src[pair_idx]
    dst = offsets[graph_idx] + local_dst[pair_idx]
    return src, dst, spawn_orig_indices[src], spawn_orig_indices[dst]


def sample_edge_types(edge_dist: torch.Tensor, num_edges: int) -> torch.Tensor:
    """Draw ``num_edges`` edge-type token indices iid from ``edge_dist``."""
    return torch.multinomial(edge_dist, num_edges, replacement=True)


def count_new_atom_edges(mol_batch: ChemBatch, atoms_batch: ChemBatch) -> int:
    """Return total new upper-triangle edges created by ``join_with_atoms``."""
    mol_n = mol_batch.num_nodes_per_graph.to(torch.long)
    atom_n = atoms_batch.num_nodes_per_graph.to(torch.long)
    return int((mol_n * atom_n + atom_n * (atom_n - 1) // 2).sum().item())


def join_with_atoms(
    mol_batch: ChemBatch,
    atoms_batch: ChemBatch,
    new_edge_types: torch.Tensor,
) -> ChemBatch:
    """Join molecules with newly inserted atoms using sampled edge types."""
    device = mol_batch["positions"].device
    num_existing = mol_batch.num_nodes
    num_graphs = mol_batch.num_graphs
    mol_batch_idx = mol_batch.batch_idx.long()
    atoms_batch_idx = atoms_batch.batch_idx.long()

    positions = torch.cat([mol_batch["positions"], atoms_batch["positions"]])
    atom_types = torch.cat(
        [mol_batch["atom_types"], atoms_batch["atom_types"]]
    )
    charge_types = (
        torch.cat([mol_batch["charge_types"], atoms_batch["charge_types"]])
        if "charge_types" in mol_batch and "charge_types" in atoms_batch
        else None
    )
    new_batch = torch.cat([mol_batch_idx, atoms_batch_idx])

    if mol_batch.edge_index.numel() > 0:
        existing_edge_index = mol_batch.edge_index
        existing_e = mol_batch["edge_types"]
    else:
        existing_edge_index = torch.empty(
            (2, 0), dtype=torch.long, device=device
        )
        existing_e = torch.empty((0,), dtype=torch.long, device=device)

    triu_list: list[torch.Tensor] = []
    e_list: list[torch.Tensor] = []
    start = 0
    for g in range(num_graphs):
        mol_g = torch.where(mol_batch_idx == g)[0]
        atom_g = torch.where(atoms_batch_idx == g)[0] + num_existing
        num_mol = int(mol_g.numel())
        num_atom = int(atom_g.numel())
        count = num_mol * num_atom + num_atom * (num_atom - 1) // 2
        if count == 0:
            continue
        blocks: list[torch.Tensor] = []
        if num_mol > 0 and num_atom > 0:
            blocks.append(torch.cartesian_prod(mol_g, atom_g).t())
        if num_atom > 1:
            atom_atom = torch.cartesian_prod(atom_g, atom_g).t()
            atom_atom = atom_atom[:, atom_atom[0] < atom_atom[1]]
            if atom_atom.shape[1] > 0:
                blocks.append(atom_atom)
        triu_list.append(torch.cat(blocks, dim=1))
        e_list.append(new_edge_types[start : start + count].to(device).long())
        start += count

    if triu_list:
        new_triu = torch.cat(triu_list, dim=1)
        new_e_triu = torch.cat(e_list, dim=0)
        new_edge_index, (new_e,) = EDGE_ALIGNER.symmetrize_edges(
            new_triu, [new_e_triu], num_nodes=positions.shape[0]
        )
        combined_edge_index = torch.cat(
            [existing_edge_index, new_edge_index], dim=1
        )
        combined_e = torch.cat([existing_e, new_e], dim=0)
    else:
        combined_edge_index, combined_e = existing_edge_index, existing_e

    node_extras: dict[str, torch.Tensor] = {}
    if "keep_mask" in mol_batch:
        keep_mask = mol_batch["keep_mask"]
        node_extras["keep_mask"] = torch.cat(
            [
                keep_mask,
                torch.zeros(
                    atoms_batch.num_nodes,
                    dtype=keep_mask.dtype,
                    device=device,
                ),
            ]
        )
    system_extras = {k: mol_batch[k] for k in mol_batch.keys["system"]}
    return batch_from_flat(
        positions,
        atom_types,
        charge_types,
        combined_e,
        combined_edge_index,
        new_batch,
        num_graphs=num_graphs,
        _node_counts=(
            mol_batch.num_nodes_per_graph + atoms_batch.num_nodes_per_graph
        ),
        node_extras=node_extras,
        system_extras=system_extras,
    )


def join_with_predicted_edges(
    mol_batch: ChemBatch,
    new_atoms_batch: ChemBatch,
    e_ins: torch.Tensor | None,
    spawn_node_idx: torch.Tensor,
    target_node_idx: torch.Tensor,
    *,
    e_ins_to_ins: torch.Tensor | None = None,
    ins_to_ins_src_idx: torch.Tensor | None = None,
    ins_to_ins_dst_idx: torch.Tensor | None = None,
    sample_fallback_edge_types: Callable[[int], torch.Tensor] | None = None,
) -> ChemBatch:
    """Join molecules with newly inserted atoms using model-predicted edges."""
    device = mol_batch["positions"].device
    num_existing = mol_batch.num_nodes
    new_atoms_batch_idx = new_atoms_batch.batch_idx

    positions = torch.cat(
        [mol_batch["positions"], new_atoms_batch["positions"]]
    )
    atom_types = torch.cat(
        [mol_batch["atom_types"], new_atoms_batch["atom_types"]]
    )
    charge_types = (
        torch.cat([mol_batch["charge_types"], new_atoms_batch["charge_types"]])
        if "charge_types" in mol_batch and "charge_types" in new_atoms_batch
        else None
    )
    new_batch = torch.cat([mol_batch.batch_idx, new_atoms_batch_idx])

    if mol_batch.edge_index.numel() > 0:
        existing_edge_index = mol_batch.edge_index
        existing_e = mol_batch["edge_types"]
    else:
        existing_edge_index = torch.empty(
            (2, 0), dtype=torch.long, device=device
        )
        existing_e = torch.empty((0,), dtype=torch.long, device=device)

    triu_list: list[torch.Tensor] = []
    e_list: list[torch.Tensor] = []

    if e_ins is not None and e_ins.numel() > 0:
        global_new_atom_idx = spawn_node_idx + num_existing
        triu_list.append(
            torch.stack([target_node_idx, global_new_atom_idx], dim=0)
        )
        e_list.append(e_ins.to(device=device, dtype=torch.long))

    use_predicted_ii = (
        e_ins_to_ins is not None
        and e_ins_to_ins.numel() > 0
        and ins_to_ins_src_idx is not None
        and ins_to_ins_dst_idx is not None
    )
    if use_predicted_ii:
        assert ins_to_ins_src_idx is not None
        assert ins_to_ins_dst_idx is not None
        assert e_ins_to_ins is not None
        triu_list.append(
            torch.stack(
                [
                    ins_to_ins_src_idx + num_existing,
                    ins_to_ins_dst_idx + num_existing,
                ],
                dim=0,
            )
        )
        e_list.append(e_ins_to_ins.to(device=device, dtype=torch.long))
    else:
        local_idx = torch.arange(new_atoms_batch.num_nodes, device=device)
        src, dst, _, _ = insertion_pair_indices(new_atoms_batch_idx, local_idx)
        if src.numel() > 0:
            if sample_fallback_edge_types is None:
                msg = "sample_fallback_edge_types is required for ii fallback"
                raise ValueError(msg)
            triu_list.append(
                torch.stack([src + num_existing, dst + num_existing], dim=0)
            )
            e_list.append(
                sample_fallback_edge_types(src.numel()).to(
                    device=device, dtype=torch.long
                )
            )

    if triu_list:
        new_triu = torch.cat(triu_list, dim=1)
        new_e_triu = torch.cat(e_list, dim=0)
        new_edge_index, (new_e,) = EDGE_ALIGNER.symmetrize_edges(
            new_triu, [new_e_triu], num_nodes=positions.shape[0]
        )
        combined_edge_index = torch.cat(
            [existing_edge_index, new_edge_index], dim=1
        )
        combined_e = torch.cat([existing_e, new_e], dim=0)
    else:
        combined_edge_index, combined_e = existing_edge_index, existing_e

    node_extras: dict[str, torch.Tensor] = {}
    if "keep_mask" in mol_batch:
        keep_mask = mol_batch["keep_mask"]
        node_extras["keep_mask"] = torch.cat(
            [
                keep_mask,
                torch.zeros(
                    new_atoms_batch.num_nodes,
                    dtype=keep_mask.dtype,
                    device=device,
                ),
            ]
        )
    system_extras = {k: mol_batch[k] for k in mol_batch.keys["system"]}
    return batch_from_flat(
        positions,
        atom_types,
        charge_types,
        combined_e,
        combined_edge_index,
        new_batch,
        num_graphs=mol_batch.num_graphs,
        _node_counts=(
            mol_batch.num_nodes_per_graph + new_atoms_batch.num_nodes_per_graph
        ),
        node_extras=node_extras,
        system_extras=system_extras,
    )
