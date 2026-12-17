"""Interleaved rotary position embedding used by the MDGen network.

Adapted from https://github.com/pytorch/torchtune (BSD-3-Clause); rotates
channel ``2j`` with ``2j + 1`` by the angle ``pos / base^(2j / dim)``. The
released MDGen weights use fair-esm's half-split layout, and the converter
permutes their q/k channels into this one (see ``model.py``).
"""

import torch
from torch import nn


class RotaryPositionalEmbeddings(nn.Module):
    """Rotary Positional Embeddings (RoPE), https://arxiv.org/abs/2104.09864.

    Embeddings for every position up to ``max_seq_len`` are cached at init.
    Adapted from https://github.com/pytorch/torchtune via Zatom.

    Args:
        dim: Embedding dimension, usually ``embed_dim // num_heads``.
        max_seq_len: Maximum expected sequence length.
        base: Base of the geometric progression used for the rotation angles.
    """

    def __init__(
        self, dim: int, max_seq_len: int = 2048, base: int = 10_000
    ) -> None:
        """Cache the rotation angles for ``max_seq_len`` positions."""
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.rope_init()

    def rope_init(self):
        """Build the inverse-frequency vector and the cos/sin cache."""
        theta = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2)[: (self.dim // 2)].float()
                / self.dim
            )
        )
        self.register_buffer("theta", theta, persistent=False)
        self.build_rope_cache(self.max_seq_len)

    def build_rope_cache(self, max_seq_len: int = 2048):
        """Cache ``cos``/``sin`` for every position below ``max_seq_len``.

        Args:
            max_seq_len: Number of positions to precompute.
        """
        seq_idx = torch.arange(
            max_seq_len, dtype=self.theta.dtype, device=self.theta.device
        )
        idx_theta = torch.einsum("i, j -> ij", seq_idx, self.theta).float()
        cache = torch.stack(
            [torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1
        )
        self.register_buffer("cache", cache, persistent=False)

    def forward(
        self, x: torch.Tensor, *, input_pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply RoPE to ``x``.

        Args:
            x: (B, seq, heads, head_dim) tensor.
            input_pos: Optional (B, seq) position ids; default ``arange(seq)``.

        Returns:
            Tensor of the same shape as ``x`` with rotations applied.
        """
        seq_len = x.size(1)
        rope_cache = (
            self.cache[input_pos]
            if input_pos is not None
            else self.cache[:seq_len]
        )

        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
        rope_cache = rope_cache.view(
            -1, xshaped.size(1), 1, xshaped.size(3), 2
        )

        x_out = torch.stack(
            [
                xshaped[..., 0] * rope_cache[..., 0]
                - xshaped[..., 1] * rope_cache[..., 1],
                xshaped[..., 1] * rope_cache[..., 0]
                + xshaped[..., 0] * rope_cache[..., 1],
            ],
            -1,
        )
        return x_out.flatten(3).type_as(x)

    def out_dim(self) -> int:
        """Return the embedding dimension produced by this encoder."""
        return self.dim
