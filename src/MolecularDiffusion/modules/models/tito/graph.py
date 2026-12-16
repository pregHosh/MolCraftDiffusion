"""Typed edges and spatial features of the TITO velocity network.

Ported from ``tito/models/graph.py`` and ``tito/models/utils.py`` (upstream
commit 75f0f91, MIT, see ``LICENSE``). Upstream passes a PyG ``Data`` through
``nn.Sequential`` and mutates it; here the same stages pass a plain
``dict[str, Tensor]`` (:data:`State`) and return a new one, so no stage edits
a tensor another stage still holds.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch_geometric.utils import coalesce

State = dict[str, torch.Tensor]

#: Platform bond class (0 none, 1 single, 2 double, 3 triple, 4 aromatic) to
#: the RDKit ``BondType`` integer upstream uses as edge type (0 = through
#: space). The edge embedding has 13 rows, so rows 4-11 are never read.
BOND_CLASS_TO_RDKIT = (0, 1, 2, 3, 12)


class Condition(NamedTuple):
    """The start frame and the fixed inputs of one batch of molecules.

    Attributes:
        x: ``(N, 3)`` start-frame coordinates, in scaled units.
        node_type: ``(N,)`` atomic numbers.
        batch: ``(N,)`` graph index of each node; graphs are contiguous.
        bond_index: ``(2, E)`` bonds in both directions.
        bond_type: ``(E,)`` RDKit bond type of each directed bond.
        lag: ``(B,)`` time lag of each graph, in ps.
    """

    x: torch.Tensor
    node_type: torch.Tensor
    batch: torch.Tensor
    bond_index: torch.Tensor
    bond_type: torch.Tensor
    lag: torch.Tensor


def bond_edges(
    bond_index: torch.Tensor, bond_class: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stored bonds to both directions, typed with RDKit codes.

    Args:
        bond_index: ``(2, E)`` upper-triangular bonds (the graph3d storage).
        bond_class: ``(E,)`` platform bond class of each bond (1-4).

    Returns:
        ``(2, 2E)`` directed bonds and their ``(2E,)`` RDKit bond types.
        Upstream lists every bond in both directions with one type
        (``tito/utils/utils.py:569-573``).
    """
    lookup = bond_class.new_tensor(BOND_CLASS_TO_RDKIT)
    typed = lookup[bond_class]
    return (
        torch.cat([bond_index, bond_index.flip(0)], dim=1),
        torch.cat([typed, typed]),
    )


def fully_connected_edges(batch: torch.Tensor) -> torch.Tensor:
    """All ordered node pairs ``i != j`` inside each graph.

    Source-major within each graph, the order upstream's ``meshgrid`` loop
    gives (``graph.py:61-82``). ``batch`` must list each graph's nodes
    contiguously, as a PyG ``Batch`` does.

    Args:
        batch: ``(N,)`` graph index of each node.

    Returns:
        ``(2, E)`` source and destination node of every directed pair.
    """
    n_nodes = batch.numel()
    counts = torch.bincount(batch)
    first = torch.cumsum(counts, 0) - counts
    size = counts[batch]
    # Node i is the source of ``size[i]`` pairs; its destinations are the
    # whole graph, counted from the graph's first node.
    src = torch.repeat_interleave(
        torch.arange(n_nodes, device=batch.device), size
    )
    block = torch.cumsum(size, 0) - size
    local = torch.arange(src.numel(), device=batch.device) - (
        torch.repeat_interleave(block, size)
    )
    dst = first[batch[src]] + local
    keep = src != dst
    return torch.stack([src[keep], dst[keep]])


def typed_edges(
    batch: torch.Tensor,
    bond_index: torch.Tensor,
    bond_type: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fully connected edges, typed by the bond between the pair (if any).

    Upstream concatenates through-space edges (type 0) with the bond edges
    and coalesces with ``reduce="max"`` (``velocity.py:137-156``), so a bonded
    pair carries its bond type and every other pair type 0.

    Args:
        batch: ``(N,)`` graph index of each node.
        bond_index: ``(2, E)`` directed bonds (both directions present).
        bond_type: ``(E,)`` RDKit bond type of each directed bond.

    Returns:
        Sorted ``(2, E')`` edge index and its ``(E',)`` types.
    """
    through_space = fully_connected_edges(batch)
    edge_index = torch.cat([through_space, bond_index], dim=1)
    edge_type = torch.cat(
        [bond_type.new_zeros(through_space.shape[1]), bond_type]
    )
    return coalesce(
        edge_index, edge_type, num_nodes=batch.numel(), reduce="max"
    )


class AddSpatialFeatures(nn.Module):
    """Edge length and direction from the coordinates in ``x``.

    The direction is ``r / (1 + |r|)``, not a unit vector
    (``graph.py:239-241``): the released weights depend on it.
    """

    def forward(self, state: State) -> State:
        """Add ``edge_dist`` (E,) and ``edge_dir`` (E, 3)."""
        src, dst = state["edge_index"]
        r = state["x"][src] - state["x"][dst]
        dist = r.norm(dim=-1)
        return {
            **state,
            "edge_dist": dist,
            "edge_dir": r / (1 + dist.unsqueeze(-1)),
        }
