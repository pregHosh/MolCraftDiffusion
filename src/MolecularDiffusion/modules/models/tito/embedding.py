"""Scalar encodings and feature embeddings of the TITO velocity network.

Ported from ``tito/models/embedding.py`` (upstream commit 75f0f91, MIT, see
``LICENSE``). Upstream's ``device_tracker`` parameters (one scalar per
encoder, read only for ``.device``) are not ported; they carry no weights.
The sinusoidal encoder is upstream's own: ``cos`` and ``sin`` of
``x / max_length * k * pi`` for ``k = 1 .. dim / 2``, interleaved. Other
platform embeddings use other frequencies and cannot load these weights.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from MolecularDiffusion.modules.models.tito.graph import State

#: Rows of the node embedding: indexed by atomic number (``embedding.py:111``).
N_NODE_TYPES = 167
#: Rows of the edge embedding: indexed by RDKit bond type (``:106``).
N_EDGE_TYPES = 13


class MLP(nn.Module):
    """Linear, LayerNorm, SiLU, twice, then a linear output layer.

    Args:
        f_in: input width.
        f_hidden: width of both hidden layers.
        f_out: output width.
    """

    def __init__(  # noqa: D107
        self, f_in: int, f_hidden: int, f_out: int
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(f_in, f_hidden),
            nn.LayerNorm(f_hidden),
            nn.SiLU(),
            nn.Linear(f_hidden, f_hidden),
            nn.LayerNorm(f_hidden),
            nn.SiLU(),
            nn.Linear(f_hidden, f_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network over the last dimension."""
        return self.mlp(x)


class PositionalEncoder(nn.Module):
    """Sinusoidal encoding of a scalar per row.

    Args:
        dim: encoding width (even).
        max_length: the value that maps to the lowest frequency's half
            period (``x / max_length * pi``).
    """

    def __init__(self, dim: int, max_length: float) -> None:  # noqa: D107
        super().__init__()
        if dim % 2:
            msg = "dim must be even for the cos/sin encoding"
            raise ValueError(msg)
        self.dim = dim
        self.max_length = max_length
        self.max_rank = dim // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(M,)`` scalars as ``(M, dim)``: cos1, sin1, cos2, ..."""
        ranks = torch.arange(
            1, self.max_rank + 1, device=x.device, dtype=x.dtype
        )
        angle = x.unsqueeze(-1) / self.max_length * ranks * math.pi
        return torch.stack((angle.cos(), angle.sin()), dim=-1).flatten(-2)


class _InvariantFeatures(nn.Module):
    """Embed one entry of the state and append it to the invariant features."""

    embedding: nn.Module

    def __init__(self, feature_name: str, feature_type: str = "node") -> None:
        super().__init__()
        self.feature_name = feature_name
        self.feature_type = feature_type

    def forward(self, state: State) -> State:
        """Concatenate the embedding onto ``invariant_<type>_features``."""
        embedded = self.embedding(state[self.feature_name])
        name = f"invariant_{self.feature_type}_features"
        if name in state:
            embedded = torch.cat([state[name], embedded], dim=-1)
        return {**state, name: embedded}


class NodeEmbedding(_InvariantFeatures):
    """Learned embedding of the atomic number of each node."""

    def __init__(self, n_features: int) -> None:  # noqa: D107
        super().__init__("node_type", "node")
        self.embedding = nn.Embedding(N_NODE_TYPES, n_features)


class EdgeEmbedding(_InvariantFeatures):
    """Learned embedding of the bond type of each edge."""

    def __init__(self, n_features: int) -> None:  # noqa: D107
        super().__init__("edge_type", "edge")
        self.embedding = nn.Embedding(N_EDGE_TYPES, n_features)


class PositionalEmbedding(_InvariantFeatures):
    """Sinusoidal encoding of a per-node scalar (ODE time or lag).

    Args:
        feature_name: state key of the ``(N,)`` scalar.
        n_features: encoding width.
        length: ``max_length`` of the encoder.
    """

    def __init__(  # noqa: D107
        self, feature_name: str, n_features: int, length: float
    ) -> None:
        super().__init__(feature_name, "node")
        self.embedding = PositionalEncoder(n_features, length)


class CombineInvariantFeatures(nn.Module):
    """MLP over the concatenated invariant node features.

    Args:
        n_features_in: width of the concatenation.
        n_features_out: output width.
    """

    def __init__(  # noqa: D107
        self, n_features_in: int, n_features_out: int
    ) -> None:
        super().__init__()
        self.mlp = MLP(n_features_in, n_features_out, n_features_out)

    def forward(self, state: State) -> State:
        """Replace ``invariant_node_features`` by their MLP."""
        return {
            **state,
            "invariant_node_features": self.mlp(
                state["invariant_node_features"]
            ),
        }


class AddEquivariantFeatures(nn.Module):
    """Zero vector features ``(N, n_features, 3)`` for every node.

    Args:
        n_features: number of vector channels.
    """

    def __init__(self, n_features: int) -> None:  # noqa: D107
        super().__init__()
        self.n_features = n_features

    def forward(self, state: State) -> State:
        """Add ``equivariant_node_features`` as zeros like the coordinates."""
        n_nodes = state["node_type"].shape[0]
        return {
            **state,
            "equivariant_node_features": state["x"].new_zeros(
                n_nodes, self.n_features, 3
            ),
        }
