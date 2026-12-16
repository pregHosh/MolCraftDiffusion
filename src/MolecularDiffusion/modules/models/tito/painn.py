"""PaiNN-style layers of the TITO velocity network.

Ported from ``tito/models/painn.py`` (upstream commit 75f0f91, MIT, see
``LICENSE``). Attribute names follow upstream (``phi``, ``w``, ``u``, ``v``,
``V``, ``mlp``, ``linear``, ``layers``) so the released state dict maps by
prefix. Dead branches are not ported: ``skip``, ``n_reduced_features`` (both
off in the released checkpoints), the mean-aggregating ``Message`` class and
the ``Reducer``.

Details the weights depend on and that differ from textbook PaiNN: edge
directions are ``r / (1 + |r|)`` (:mod:`.graph`); the cross product uses the
vector features of the *destination* node; messages are summed, not
averaged; node and edge scalars are both updated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from MolecularDiffusion.modules.models.tito.embedding import (
    MLP,
    PositionalEncoder,
)

if TYPE_CHECKING:
    from MolecularDiffusion.modules.models.tito.graph import State


def _sum_to_nodes(
    values: torch.Tensor, index: torch.Tensor, n_nodes: int
) -> torch.Tensor:
    """Sum the rows of ``values`` that share a destination node."""
    out = values.new_zeros((n_nodes, *values.shape[1:]))
    return out.index_add_(0, index, values)


class EquivariantLinear(nn.Module):
    """A bias-free linear map over the channel axis of ``(N, C, 3)`` vectors.

    Args:
        n_features_in: input channels.
        n_features_out: output channels.
    """

    def __init__(  # noqa: D107
        self, n_features_in: int, n_features_out: int
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features_in, n_features_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix channels, leaving the three spatial components alone."""
        return self.linear(x.swapaxes(-1, -2)).swapaxes(-1, -2)


class SE3Message(nn.Module):
    """Edge messages to scalar and vector node features, and edge scalars.

    Args:
        n_features: channels of every feature.
        length_scale: ``max_length`` of the edge-length encoder.
    """

    def __init__(  # noqa: D107
        self, n_features: int = 64, length_scale: float = 10.0
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.positional_encoder = PositionalEncoder(n_features, length_scale)
        self.phi = MLP(2 * n_features, n_features, 5 * n_features)
        self.w = MLP(n_features, n_features, 5 * n_features)

    def forward(self, state: State) -> State:
        """Send messages along every edge and sum them at the destination."""
        src, dst = state["edge_index"]
        n_nodes = state["node_type"].shape[0]
        eq = state["equivariant_node_features"]
        edge_dir = state["edge_dir"].unsqueeze(1)

        in_features = torch.cat(
            [
                state["invariant_node_features"][src],
                state["invariant_edge_features"],
            ],
            dim=-1,
        )
        encoding = self.positional_encoder(state["edge_dist"])
        mixed = self.phi(in_features) * self.w(encoding)
        gates, scale_edge_dir, ds, de, cross_product_gates = torch.split(
            mixed, self.n_features, dim=-1
        )

        gated_features = gates.unsqueeze(-1) * eq[src]
        scaled_edge_dir = scale_edge_dir.unsqueeze(-1) * edge_dir
        cross = torch.linalg.cross(edge_dir, eq[dst], dim=-1)
        dv = (
            scaled_edge_dir
            + gated_features
            + cross_product_gates.unsqueeze(-1) * cross
        )

        return {
            **state,
            "equivariant_node_features": eq + _sum_to_nodes(dv, dst, n_nodes),
            "invariant_node_features": state["invariant_node_features"]
            + _sum_to_nodes(ds, dst, n_nodes),
            "invariant_edge_features": state["invariant_edge_features"] + de,
        }


class Update(nn.Module):
    """Node update from the norms of the vector features and the scalars.

    Args:
        n_features: channels of every feature.
    """

    def __init__(self, n_features: int = 64) -> None:  # noqa: D107
        super().__init__()
        self.u = EquivariantLinear(n_features, n_features)
        self.v = EquivariantLinear(n_features, n_features)
        self.n_features = n_features
        self.mlp = MLP(2 * n_features, n_features, 3 * n_features)

    def forward(self, state: State) -> State:
        """Add a gated vector update and a scalar update to every node."""
        v = state["equivariant_node_features"]
        s = state["invariant_node_features"]

        vv_norm = self.v(v).norm(dim=-1)
        gates, scale_squared_norm, add_invariant = torch.split(
            self.mlp(torch.cat([vv_norm, s], dim=-1)), self.n_features, dim=-1
        )
        ds = vv_norm**2 * scale_squared_norm + add_invariant
        return {
            **state,
            "equivariant_node_features": v + self.u(v) * gates.unsqueeze(-1),
            "invariant_node_features": s + ds,
        }


class Readout(nn.Module):
    """Project the features to ``n_features_out`` gated vector channels.

    Args:
        n_features: input channels.
        n_features_out: output channels.
    """

    def __init__(  # noqa: D107
        self, n_features: int = 64, n_features_out: int = 1
    ) -> None:
        super().__init__()
        self.mlp = MLP(n_features, n_features, 2 * n_features_out)
        self.V = EquivariantLinear(n_features, n_features_out)
        self.n_features_out = n_features_out

    def forward(self, state: State) -> State:
        """Replace both feature sets by their ``n_features_out`` readout."""
        scalars, gates = torch.split(
            self.mlp(state["invariant_node_features"]),
            self.n_features_out,
            dim=-1,
        )
        vectors = self.V(state["equivariant_node_features"])
        return {
            **state,
            "invariant_node_features": scalars,
            "equivariant_node_features": vectors * gates.unsqueeze(-1),
        }


class Painn(nn.Module):
    """``n_layers`` of message and update, then a readout.

    Args:
        n_features: channels of every feature.
        n_features_out: channels of the readout (default ``n_features``).
        n_layers: number of message-update pairs.
        length_scale: ``max_length`` of the edge-length encoder.
    """

    def __init__(  # noqa: D107
        self,
        n_features: int = 128,
        n_features_out: int | None = None,
        n_layers: int = 5,
        length_scale: float = 10.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(n_layers):
            layers.append(SE3Message(n_features, length_scale))
            layers.append(Update(n_features))
        layers.append(Readout(n_features, n_features_out or n_features))
        self.layers = nn.Sequential(*layers)

    def forward(self, state: State) -> State:
        """Run every layer in order."""
        return self.layers(state)
