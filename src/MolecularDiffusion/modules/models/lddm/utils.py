"""Small tensor helpers for the LDDM port (``lddm/utils.py``,
``lddm/model/utils.py``, b561661d).

Scatter reductions come from ``torch_scatter`` like every other pocket model
in-tree. ``batch_to_list*`` live in ``data/integrations/lddm_data_utils.py``
(the dataset layer cannot import this package).
"""

from __future__ import annotations

import torch
from torch import nn


def create_scatter_output_tensor(
    like: torch.Tensor, dim_size: int, dim: int = 0, fill_value: float = 0
) -> torch.Tensor:
    """Full tensor shaped like ``like`` with ``dim`` resized to ``dim_size``."""
    dims = [dim_size] + [s for i, s in enumerate(like.size()) if i != dim]
    return torch.full(
        dims, fill_value=fill_value, dtype=like.dtype, device=like.device
    )


def bvm(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Batched vector-matrix product ``(b, n_in) x (b, n_in, n_out)``."""
    return torch.bmm(v.unsqueeze(1), m).squeeze(1)


def num_nodes_to_batch_mask(
    n_samples: int, num_nodes: torch.Tensor | int, device: torch.device
) -> torch.Tensor:
    """``(sum(num_nodes),)`` sample index of every node."""
    if isinstance(num_nodes, torch.Tensor):
        num_nodes = num_nodes.to(device)
    sample_inds = torch.arange(n_samples, device=device)
    return torch.repeat_interleave(sample_inds, num_nodes)


def edge_lookup(
    keys_sorted: torch.Tensor, query: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Position of each ``query`` key in the sorted ``keys_sorted``.

    Replaces upstream's dense ``(N, N, F)`` scratch tensors (``out[i, j] =
    feat`` followed by a gather) with an exact ``searchsorted`` lookup: the
    values assigned and read are identical, but memory is O(E) instead of
    O(N^2 F). Returns ``(position, found)``; ``position`` is clamped where
    ``found`` is false.
    """
    if keys_sorted.numel() == 0:
        zeros = torch.zeros_like(query)
        return zeros, torch.zeros_like(query, dtype=torch.bool)
    pos = torch.searchsorted(keys_sorted, query).clamp(
        max=keys_sorted.numel() - 1
    )
    return pos, keys_sorted[pos] == query


def cycle_counts(adj: torch.Tensor) -> torch.Tensor:
    """3-, 4-, 5-cycle counts per node (DiGress, with LDDM's x5 variant)."""
    assert (adj.diag() == 0).all()
    assert (adj == adj.T).all()

    a = adj.float()
    d = a.sum(dim=-1)
    a2 = a @ a
    a3 = a2 @ a
    a4 = a3 @ a
    a5 = a4 @ a

    x3 = a3.diag() / 2
    x4 = (a4.diag() - d * (d - 1) - a @ d) / 2
    t = adj * a2
    x5 = (a5.diag() - 2 * t @ d - 4 * d * x3 - 2 * a @ x3 + 10 * x3) / 2
    return torch.stack([x3, x4, x5], dim=-1)


def rbf_expand(
    d: torch.Tensor, d_min: float, d_max: float, d_count: int | None
) -> torch.Tensor:
    """RBF expansion; ``d_count=None`` keeps the raw distance as one column."""
    if d_count is None:
        return d.view(d.size(0), 1)
    mu = torch.linspace(d_min, d_max, d_count, device=d.device).view(1, -1)
    sigma = (d_max - d_min) / d_count
    return torch.exp(-(((d.unsqueeze(-1) - mu) / sigma) ** 2))


class RBFEmbedding(nn.Module):
    """Gaussian RBF expansion of a distance along a new last axis."""

    def __init__(
        self, d_min: float = 0.0, d_max: float = 20.0, d_count: int = 16
    ) -> None:
        super().__init__()
        self.d_min = d_min
        self.d_max = d_max
        self.d_count = d_count
        self.d_sigma = (d_max - d_min) / d_count

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return rbf_expand(d, self.d_min, self.d_max, self.d_count)
