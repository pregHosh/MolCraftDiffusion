"""Multi-head attention with a bias key and rotary positions.

Ported from MDGen ``mdgen/model/mha.py`` and the ``AttentionWithRoPE``
wrapper of ``mdgen/model/latent_model.py`` (Meta Platforms, MIT; notice in
``LICENSE``). Only the path MDGen runs is kept: self-attention, learned bias
key and value appended after the projections, a key padding mask, rotary
positions and no incremental decoding.

Rotary layout
-------------
Upstream rotates with the fair-esm module, which pairs channel ``j`` with
channel ``j + head_dim / 2`` (half-split). The platform's
:class:`~MolecularDiffusion.modules.models.mdgen.rope.RotaryPositionalEmbeddings`
pairs channel ``2j`` with ``2j + 1`` (interleaved) with the same angles
``pos / 10000^(2j / head_dim)``. The two are the same operator in a
different channel order, and attention logits do not depend on a channel
order shared by queries and keys, so released weights run here after one
permutation of the query/key projections and the bias key,
:func:`rope_channel_permutation`. The permutation is applied once, by the
weight converter, never inside the network; a model trained here is not
permuted. ``tests/test_mdgen_ladder.py`` pins the equivalence (a golden
vector, and ``torch.equal`` against a ``rotate_half`` reference for random
queries and keys including the appended bias key).

The queries are scaled by ``head_dim ** -0.5`` before the rotation, as
upstream; rotation is linear so this equals scaling afterwards up to float
rounding. Upstream multiplies with ``bmm`` and a float32 softmax; here
:func:`torch.nn.functional.scaled_dot_product_attention` does the same sum,
so the two differ by rounding only.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

from MolecularDiffusion.modules.models.mdgen.rope import (
    RotaryPositionalEmbeddings,
)

ROPE_BASE = 10_000
ROPE_MAX_SEQ_LEN = 2048


def rope_inv_freq(head_dim: int) -> torch.Tensor:
    """Rotary inverse frequencies of fair-esm, ``1 / 10000^(2j / head_dim)``.

    The converter asserts every ``rot_emb.inv_freq`` buffer of a released
    checkpoint against this vector before dropping it.

    Args:
        head_dim: Channels per head.

    Returns:
        ``(head_dim / 2,)`` float32 frequencies.
    """
    return 1.0 / (
        ROPE_BASE ** (torch.arange(0, head_dim, 2).float() / head_dim)
    )


def rope_channel_permutation(num_heads: int, head_dim: int) -> torch.Tensor:
    """Index that maps a half-split head layout to the interleaved one.

    Within each head, new channel ``2j`` is old channel ``j`` and new channel
    ``2j + 1`` is old channel ``j + head_dim / 2``. Apply it as
    ``q_proj.weight[idx]``, ``q_proj.bias[idx]``, ``k_proj.weight[idx]``,
    ``k_proj.bias[idx]`` and ``bias_k[..., idx]`` of every attention module
    of a checkpoint trained with the half-split convention.

    Args:
        num_heads: Number of heads.
        head_dim: Channels per head (even).

    Returns:
        ``(num_heads * head_dim,)`` long index.
    """
    half = head_dim // 2
    per_head = torch.empty(head_dim, dtype=torch.long)
    per_head[0::2] = torch.arange(half)
    per_head[1::2] = torch.arange(half) + half
    offsets = torch.arange(num_heads).unsqueeze(1) * head_dim
    return (offsets + per_head.unsqueeze(0)).reshape(-1)


class MultiheadAttention(nn.Module):
    """Self-attention over the second axis with a bias key and rotary RoPE.

    The tensors are batch-first ``(B, S, C)``; upstream is sequence-first and
    its callers transpose, which is dropped here.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        use_rotary_embeddings: bool = True,
        max_seq_len: int = ROPE_MAX_SEQ_LEN,
    ) -> None:
        """Build the projections.

        Args:
            embed_dim: Model width; divisible by ``num_heads``.
            num_heads: Number of heads.
            dropout: Dropout on the attention weights.
            use_rotary_embeddings: Rotate queries and keys by position.
            max_seq_len: Longest sequence the rotary cache covers (the bias
                key counts as one position).

        Raises:
            ValueError: If ``embed_dim`` is not divisible by ``num_heads``.
        """
        super().__init__()
        if embed_dim % num_heads:
            msg = "embed_dim must be divisible by num_heads"
            raise ValueError(msg)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.max_seq_len = max_seq_len
        self.scaling = self.head_dim**-0.5

        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.bias_k = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.bias_v = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.reset_parameters()

        self.rot_emb: RotaryPositionalEmbeddings | None = None
        if use_rotary_embeddings:
            self.rot_emb = RotaryPositionalEmbeddings(
                dim=self.head_dim, max_seq_len=max_seq_len, base=ROPE_BASE
            )

    def reset_parameters(self) -> None:
        """Initialise as upstream (the model then re-initialises linears)."""
        gain = 1 / 2**0.5
        for proj in (self.k_proj, self.v_proj, self.q_proj):
            nn.init.xavier_uniform_(proj.weight, gain=gain)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 0.0)
        nn.init.xavier_normal_(self.bias_k)
        nn.init.xavier_normal_(self.bias_v)

    def forward(
        self, x: torch.Tensor, key_keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend over the sequence axis.

        Args:
            x: ``(B, S, C)`` inputs.
            key_keep: ``(B, S)`` 1 for positions that may be attended to,
                0 for padding. The bias key is never masked.

        Returns:
            ``(B, S, C)`` outputs.

        Raises:
            ValueError: If the sequence (plus the bias key) is longer than
                the rotary cache.
        """
        bsz, seq, _ = x.shape
        if self.rot_emb is not None and seq + 1 > self.max_seq_len:
            msg = (
                f"sequence of {seq} positions needs a rotary cache of "
                f"{seq + 1}, got max_seq_len={self.max_seq_len}"
            )
            raise ValueError(msg)
        q = self.q_proj(x) * self.scaling
        k = torch.cat([self.k_proj(x), self.bias_k.expand(bsz, -1, -1)], dim=1)
        v = torch.cat([self.v_proj(x), self.bias_v.expand(bsz, -1, -1)], dim=1)
        q = q.reshape(bsz, seq, self.num_heads, self.head_dim)
        k = k.reshape(bsz, seq + 1, self.num_heads, self.head_dim)
        v = v.reshape(bsz, seq + 1, self.num_heads, self.head_dim)
        if self.rot_emb is not None:
            q, k = self.rot_emb(q), self.rot_emb(k)
        mask = None
        if key_keep is not None:
            keep = key_keep.to(torch.bool)
            keep = torch.cat([keep, keep.new_ones(bsz, 1)], dim=1)
            mask = keep[:, None, None, :]
        out = functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=1.0,
        )
        return self.out_proj(out.transpose(1, 2).reshape(bsz, seq, -1))


class AttentionWithRoPE(nn.Module):
    """:class:`MultiheadAttention` under the attribute name ``attn``.

    Kept so state-dict keys read ``mha_l.attn.q_proj.weight`` as upstream.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        use_rotary_embeddings: bool = True,
    ) -> None:
        """Build the wrapped attention.

        Args:
            embed_dim: Model width.
            num_heads: Number of heads.
            dropout: Dropout on the attention weights.
            use_rotary_embeddings: Rotate queries and keys by position.
        """
        super().__init__()
        self.attn = MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            use_rotary_embeddings=use_rotary_embeddings,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Self-attend.

        Args:
            x: ``(B, S, C)`` inputs.
            mask: ``(B, S)`` 1 for real positions, 0 for padding.

        Returns:
            ``(B, S, C)`` outputs.
        """
        return self.attn(x, key_keep=mask)
