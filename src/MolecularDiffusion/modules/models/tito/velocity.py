"""The TITO velocity network.

Ported from ``tito/models/velocity.py`` (``PainnCondVelocity``, upstream
commit 75f0f91, MIT, see ``LICENSE``). Only the configuration the released
checkpoints use is ported: a fully connected graph (no radius cutoff), no
virtual node, no reduced features and no temperature input.

Two stacks share one edge list. ``embed`` reads the start frame and leaves
scalar node and edge features; ``score`` takes them, adds the ODE time and
the lag, starts from fresh random vector features and predicts the
correction to the noisy frame. Both stacks keep upstream's ``nn.Sequential``
indices, so the state-dict keys match upstream's.
"""

from __future__ import annotations

import torch
from torch import nn

from MolecularDiffusion.modules.models.tito.embedding import (
    AddEquivariantFeatures,
    CombineInvariantFeatures,
    EdgeEmbedding,
    NodeEmbedding,
    PositionalEmbedding,
)
from MolecularDiffusion.modules.models.tito.graph import (
    AddSpatialFeatures,
    Condition,
    typed_edges,
)
from MolecularDiffusion.modules.models.tito.painn import Painn
from MolecularDiffusion.utils.chem.molgraph_utils import remove_mean_pyG


class PainnCondVelocity(nn.Module):
    """Velocity of a noisy future frame, given the start frame and the lag.

    Args:
        n_features: channels of every feature.
        embedding_layers: message-update pairs reading the start frame.
        model_layers: message-update pairs predicting the velocity.
        max_lag: lag in ps that maps to the lag encoder's lowest frequency
            (the largest lag the weights were trained on).
        length_scale: edge-length scale of the start-frame stack. The
            velocity stack keeps :class:`Painn`'s own default, 10.0, as
            upstream does (``velocity.py:55-61`` never passes it on).
    """

    def __init__(  # noqa: D107
        self,
        n_features: int = 64,
        embedding_layers: int = 2,
        model_layers: int = 5,
        max_lag: float = 100.0,
        length_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(
            AddSpatialFeatures(),
            NodeEmbedding(n_features),
            EdgeEmbedding(n_features),
            AddEquivariantFeatures(n_features),
            Painn(
                n_features=n_features,
                n_layers=embedding_layers,
                length_scale=length_scale,
            ),
        )
        # Index 2 is upstream's optional temperature encoder (off in both
        # checkpoints); the placeholder keeps every later index.
        self.score = nn.Sequential(
            AddSpatialFeatures(),
            PositionalEmbedding("t_diff", n_features, 1),
            nn.Identity(),
            PositionalEmbedding("lag", n_features, max_lag),
            CombineInvariantFeatures(3 * n_features, n_features),
            Painn(
                n_features=n_features, n_features_out=1, n_layers=model_layers
            ),
        )

    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        cond: Condition,
        vec_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the velocity of ``x_t`` at ODE time ``t``.

        Args:
            t: ``(B,)`` ODE time of each graph, in ``[0, 1]``.
            x_t: ``(N, 3)`` noisy future frame, in scaled units.
            cond: start frame, atoms, bonds and lag.
            vec_noise: ``(N, n_features, 3)`` initial vector features of the
                velocity stack. ``None`` draws them from a standard normal on
                every call, as upstream does (``velocity.py:115``); pass a
                tensor to make the call deterministic.

        Returns:
            ``(N, 3)`` velocity, centred per graph.
        """
        edge_index, edge_type = typed_edges(
            cond.batch, cond.bond_index, cond.bond_type
        )
        shared = {
            "node_type": cond.node_type,
            "batch": cond.batch,
            "edge_index": edge_index,
            "edge_type": edge_type,
        }
        embedded = self.embed({"x": cond.x, **shared})
        if vec_noise is None:
            vec_noise = torch.randn_like(embedded["equivariant_node_features"])
        out = self.score(
            {
                "x": x_t,
                **shared,
                "t_diff": t[cond.batch],
                "lag": cond.lag[cond.batch],
                "invariant_node_features": embedded["invariant_node_features"],
                "invariant_edge_features": embedded["invariant_edge_features"],
                "equivariant_node_features": vec_noise,
            }
        )
        dx = x_t + out["equivariant_node_features"].squeeze(1)
        return remove_mean_pyG(dx, cond.batch)
