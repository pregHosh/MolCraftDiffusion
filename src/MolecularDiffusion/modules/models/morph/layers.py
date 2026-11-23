"""Embedding, RBF, and packed/dense attention layers for Morph DiT."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import to_dense_batch


class Embedding(nn.Module):
    """Categorical embedding with Linear -> LayerNorm -> GELU -> Dropout."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        out_dim: int | None = 128,
        dropout: float = 0.0,
    ) -> None:
        """Initialize token lookup and feature projection block."""
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        self.emb = nn.Embedding(int(num_embeddings), int(embedding_dim))
        self.projection = nn.Sequential(
            nn.Linear(int(embedding_dim), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.emb.weight)
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project categorical token indices."""
        stochastic = self.training and any(
            isinstance(layer, nn.Dropout) and layer.p > 0
            for layer in self.projection
        )
        if (
            stochastic
            or self.emb.num_embeddings > 64
            or x.dtype not in (torch.int32, torch.int64)
        ):
            return self.projection(self.emb(x))
        table = self.projection(self.emb.weight)
        if not torch.is_grad_enabled():
            if (
                torch.is_autocast_enabled(table.device.type)
                and table.dtype != torch.float64
            ):
                table = table.to(torch.get_autocast_dtype(table.device.type))
            return F.embedding(x, table)
        selector = F.one_hot(x.long(), num_classes=self.emb.num_embeddings)
        return selector.to(table.dtype) @ table


class SinusoidalEncoding(nn.Module):
    """Sinusoidal encoding ``[sin(x * w), cos(x * w)]``."""

    freqs: torch.Tensor

    def __init__(self, embedding_dim: int, max_period: float = 5000.0) -> None:
        """Initialize fixed geometric progression of frequencies."""
        super().__init__()
        if embedding_dim % 2 != 0:
            msg = f"Embedding dimension {embedding_dim} must be even."
            raise ValueError(msg)
        self.embedding_dim = int(embedding_dim)
        half_dim = self.embedding_dim // 2
        exponent = -math.log(float(max_period)) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32
        )
        exponent = exponent / max(half_dim - 1, 1)
        self.register_buffer("freqs", torch.exp(exponent))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 1)`` scalars into ``(B, embedding_dim)``."""
        args = x.float() * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ExtrapolatableCountEmbedding(nn.Module):
    """Low-frequency Fourier basis plus normalized linear scalar count."""

    freqs: torch.Tensor

    def __init__(
        self,
        embedding_dim: int,
        out_dim: int | None = 128,
        min_period: float = 128.0,
        max_period: float = 1024.0,
        max_count: float = 96.0,
    ) -> None:
        """Initialize count embedding over ``[min_period, max_period]``."""
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        if embedding_dim % 2 != 0:
            msg = f"embedding_dim {embedding_dim} must be even."
            raise ValueError(msg)
        self.embedding_dim = int(embedding_dim)
        self.out_dim = int(out_dim)
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.max_count = float(max_count)

        half_dim = self.embedding_dim // 2
        if half_dim == 1:
            periods = torch.tensor([self.min_period], dtype=torch.float32)
        else:
            periods = torch.exp(
                torch.linspace(
                    math.log(self.min_period),
                    math.log(self.max_period),
                    half_dim,
                )
            )
        self.register_buffer("freqs", 2.0 * math.pi / periods)
        self.projection = nn.Sequential(
            nn.Linear(self.embedding_dim + 1, self.out_dim),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        """Embed graph atom counts or signed count deltas."""
        if counts.ndim == 1:
            counts = counts.unsqueeze(-1)
        x = counts.float()
        args = x * self.freqs.unsqueeze(0)
        fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        scalar = x / self.max_count
        return self.projection(torch.cat([fourier, scalar], dim=-1))


class TimeEmbedding(nn.Module):
    """Continuous time embedding scaling ``t in [0, 1]`` by 1000."""

    def __init__(
        self, embedding_dim: int, out_dim: int | None = 128
    ) -> None:
        """Initialize sinusoidal time encoder and two-layer SiLU MLP."""
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        self.encoder = SinusoidalEncoding(
            int(embedding_dim), max_period=5000.0
        )
        self.mlp = nn.Sequential(
            nn.Linear(int(embedding_dim), int(embedding_dim)),
            nn.SiLU(),
            nn.Linear(int(embedding_dim), int(out_dim)),
        )

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        """Embed ``(B,)`` or ``(B, 1)`` times into ``(B, out_dim)``."""
        if times.ndim == 1:
            times = times.unsqueeze(-1)
        return self.mlp(self.encoder(times * 1000.0))


class RBFEncoding(nn.Module):
    """Gaussian radial basis function encoding over ``[0, rbf_dmax]``."""

    rbf_centers: torch.Tensor
    rbf_sigma: torch.Tensor

    def __init__(
        self,
        num_rbf: int = 128,
        rbf_dmax: float = 3.5,
        trainable: bool = False,
    ) -> None:
        """Initialize RBF centers and widths."""
        super().__init__()
        self.num_rbf = int(num_rbf)
        self.rbf_dmax = float(rbf_dmax)
        initial_centers = torch.linspace(0.0, self.rbf_dmax, self.num_rbf)
        initial_sigma = (self.rbf_dmax / self.num_rbf) * torch.ones(
            self.num_rbf
        )
        if trainable:
            self.rbf_centers = nn.Parameter(initial_centers)
            self.rbf_sigma = nn.Parameter(initial_sigma)
        else:
            self.register_buffer("rbf_centers", initial_centers)
            self.register_buffer("rbf_sigma", initial_sigma)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate RBF basis functions for ``distances``."""
        if distances.ndim > 1:
            distances = distances.squeeze(-1)
        sigmas = torch.abs(self.rbf_sigma) + 1e-5
        gamma = 1.0 / (sigmas**2)
        return torch.exp(
            -gamma * (distances.unsqueeze(-1) - self.rbf_centers) ** 2
        )


class RBFEmbedding(nn.Module):
    """RBF distance encoding followed by a learnable LayerNorm/GELU MLP."""

    def __init__(
        self,
        num_rbf: int = 128,
        rbf_dmax: float = 3.5,
        out_dim: int | None = 64,
        dropout: float = 0.0,
        trainable: bool = False,
    ) -> None:
        """Initialize RBF basis and projection block."""
        super().__init__()
        if out_dim is None:
            out_dim = num_rbf
        self.out_dim = int(out_dim)
        self.rbf_encoding = RBFEncoding(
            num_rbf=int(num_rbf),
            rbf_dmax=float(rbf_dmax),
            trainable=bool(trainable),
        )
        self.projection = nn.Sequential(
            nn.Linear(int(num_rbf), self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Project pairwise distances to ``(N, out_dim)``."""
        return self.projection(self.rbf_encoding(distances))


def compute_local_index(
    batch_idx: torch.Tensor,
    batch_size: int,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return intra-graph position of each packed node."""
    if lengths is None:
        lengths = torch.bincount(batch_idx, minlength=batch_size)
    offsets = torch.cumsum(lengths, 0) - lengths
    return (
        torch.arange(batch_idx.shape[0], device=batch_idx.device)
        - offsets[batch_idx]
    )


def compute_dense_index(
    batch_idx: torch.Tensor,
    batch_size: int,
    max_seqlen: int,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return flat-node to dense-slot map ``b * max_seqlen + local_pos``."""
    return batch_idx * max_seqlen + compute_local_index(
        batch_idx, batch_size, lengths
    )


def pad_dense(
    x: torch.Tensor,
    dense_slot: torch.Tensor,
    batch_size: int,
    max_seqlen: int,
) -> torch.Tensor:
    """Scatter packed tensor ``x`` into ``(batch_size, max_seqlen, *rest)``."""
    flat = x.new_zeros((batch_size * max_seqlen, *x.shape[1:]))
    flat[dense_slot] = x
    return flat.view(batch_size, max_seqlen, *x.shape[1:])


def unpad_dense(
    x_dense: torch.Tensor, dense_slot: torch.Tensor
) -> torch.Tensor:
    """Gather dense ``(B, max_seqlen, *rest)`` to packed ``(N, *rest)``."""
    return x_dense.reshape(-1, *x_dense.shape[2:])[dense_slot]


def packed_self_attention(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    batch_idx: torch.Tensor,
    *,
    pair_bias: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    dense_slot: torch.Tensor | None = None,
    q_norm: nn.Module | None = None,
    k_norm: nn.Module | None = None,
) -> torch.Tensor:
    """Run variable-length self-attention via PyTorch SDPA with QK norms."""
    if q_norm is not None and k_norm is not None:
        q_raw, k_raw, v_raw = qkv.unbind(dim=1)
        qkv = torch.stack(
            (
                q_norm(q_raw).to(q_raw.dtype),
                k_norm(k_raw).to(k_raw.dtype),
                v_raw,
            ),
            dim=1,
        )

    batch_size = cu_seqlens.numel() - 1
    if max_seqlen == 0 or qkv.shape[0] == 0:
        return qkv.new_zeros((0, qkv.shape[2], qkv.shape[3]))

    if dense_slot is not None:
        qkv_padded = pad_dense(qkv, dense_slot, batch_size, max_seqlen)
        if atom_mask is None:
            flat_mask = torch.zeros(
                batch_size * max_seqlen, dtype=torch.bool, device=qkv.device
            )
            flat_mask[dense_slot] = True
            atom_mask = flat_mask.view(batch_size, max_seqlen)
        inferred_mask = None
    else:
        qkv_padded, inferred_mask = to_dense_batch(
            qkv, batch_idx, max_num_nodes=max_seqlen
        )
        if atom_mask is None:
            atom_mask = inferred_mask

    q, k, v = qkv_padded.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    assert atom_mask is not None
    if pair_bias is not None:
        safe_bias = pair_bias.masked_fill((~atom_mask)[:, None, :, None], 0.0)
        attn_mask: torch.Tensor = safe_bias.to(dtype=q.dtype)
    else:
        attn_mask = atom_mask[:, None, None, :]

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    out = out.transpose(1, 2)
    if dense_slot is not None:
        return unpad_dense(out, dense_slot)
    assert inferred_mask is not None
    return out[inferred_mask]


class BiasedSelfAttentionBlock(nn.Module):
    """Pre-norm dense self-attention + FFN with additive per-head pair bias."""

    def __init__(
        self, dim: int, nhead: int, mlp_ratio: float, dropout: float
    ) -> None:
        """Initialize context self-attention block."""
        super().__init__()
        if dim % nhead != 0:
            msg = f"ctx_dim ({dim}) must be divisible by nhead ({nhead})"
            raise ValueError(msg)
        self.nhead = int(nhead)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attn_bias: torch.Tensor
    ) -> torch.Tensor:
        """Mix dense context tokens using ``attn_bias``."""
        bsz, k_len, dim = x.shape
        if k_len == 0:
            return x
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, k_len, 3, self.nhead, dim // self.nhead)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias.to(dtype=q.dtype)
        )
        o = o.transpose(1, 2).reshape(bsz, k_len, dim)
        x = x + self.drop(self.proj(o))
        return x + self.drop(self.ffn(self.norm2(x)))


class PairBias(nn.Module):
    """Per-head additive attention bias from distance, edge, and atom-pair."""

    def __init__(
        self,
        rbf_embedding: nn.Module,
        rbf_out_dim: int,
        edge_nf: int,
        num_heads: int,
        hidden_dim: int,
        num_atom_types: int | None = 10,
    ) -> None:
        """Initialize geometric and chemical attention pair bias."""
        super().__init__()
        if num_atom_types is not None and num_atom_types <= 0:
            msg = "num_atom_types must be positive when provided"
            raise ValueError(msg)
        self.num_heads = int(num_heads)
        self.num_atom_types = (
            None if num_atom_types is None else int(num_atom_types)
        )
        self.rbf_embedding = rbf_embedding
        self.dist_to_hidden = nn.Linear(
            int(rbf_out_dim), int(hidden_dim), bias=True
        )
        self.edge_to_hidden = nn.Linear(
            int(edge_nf), int(hidden_dim), bias=False
        )
        self.atom_pair_embedding: nn.Embedding | None = None
        if self.num_atom_types is not None:
            num_pairs = self.num_atom_types * (self.num_atom_types + 1) // 2
            self.atom_pair_embedding = nn.Embedding(num_pairs, int(hidden_dim))
            nn.init.zeros_(self.atom_pair_embedding.weight)
        self.act = nn.GELU(approximate="tanh")
        self.down_proj = nn.Linear(
            int(hidden_dim), self.num_heads, bias=False
        )

    def _project_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(hidden))

    def _atom_pair_indices(
        self, atom_types_i: torch.Tensor, atom_types_j: torch.Tensor
    ) -> torch.Tensor:
        assert self.num_atom_types is not None
        lower = torch.minimum(atom_types_i, atom_types_j)
        upper = torch.maximum(atom_types_i, atom_types_j)
        return (
            lower * self.num_atom_types
            - lower * (lower - 1) // 2
            + upper
            - lower
        )

    def _edge_hidden(
        self,
        e_embed: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
        atom_types: torch.Tensor | None,
    ) -> torch.Tensor:
        edge_hidden = self.edge_to_hidden(e_embed)
        if self.atom_pair_embedding is not None:
            if atom_types is None:
                msg = "atom_types required when atom-pair PairBias is active"
                raise ValueError(msg)
            pair_idx = self._atom_pair_indices(
                atom_types[rows], atom_types[cols]
            )
            edge_hidden = edge_hidden + self.atom_pair_embedding(pair_idx)
        return edge_hidden

    def forward(
        self,
        x: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        e_embed: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
        max_seqlen: int,
        atom_types: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        dense_slot: torch.Tensor | None = None,
        triu_edge_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(bias, atom_mask, edge_distance_embed)``."""
        if lengths is None:
            lengths = torch.bincount(batch, minlength=batch_size)
        if dense_slot is None:
            dense_slot = compute_dense_index(
                batch, batch_size, max_seqlen, lengths
            )
        local = dense_slot - batch * max_seqlen

        full_rows, full_cols = edge_index
        if triu_edge_positions is None:
            rows, cols = full_rows, full_cols
            selected_e_embed = e_embed
        else:
            rows = full_rows[triu_edge_positions]
            cols = full_cols[triu_edge_positions]
            selected_e_embed = e_embed[triu_edge_positions]

        edge_distances = (x[rows] - x[cols]).norm(dim=-1)
        distance_embed = self.rbf_embedding(
            torch.cat((edge_distances, x.new_zeros(1)))
        )
        edge_distance_embed = distance_embed[:-1]
        diagonal_distance_embed = distance_embed[-1:]

        edge_hidden = self.dist_to_hidden(edge_distance_embed)
        edge_hidden = edge_hidden + self._edge_hidden(
            selected_e_embed, rows, cols, atom_types
        ).to(dtype=edge_hidden.dtype)
        edge_bias = self._project_hidden(edge_hidden)
        diagonal_bias = self._project_hidden(
            self.dist_to_hidden(diagonal_distance_embed)
        )

        bias = edge_bias.new_full(
            (batch_size, self.num_heads, max_seqlen, max_seqlen), -torch.inf
        )
        if batch.numel() > 0:
            bias[batch, :, local, local] = diagonal_bias
        if rows.numel() > 0:
            bias[batch[rows], :, local[rows], local[cols]] = edge_bias
            if triu_edge_positions is not None:
                bias[batch[cols], :, local[cols], local[rows]] = edge_bias

        atom_mask = torch.arange(max_seqlen, device=x.device).unsqueeze(
            0
        ) < lengths.unsqueeze(1)
        return bias, atom_mask, edge_distance_embed


class DistanceAttnBias(nn.Module):
    """Additive cross-attention bias ``-softplus(raw_gamma) * d^2``."""

    def __init__(self, init_gamma: float = 1.0) -> None:
        """Initialize learnable inverse squared length-scale."""
        super().__init__()
        g = max(float(init_gamma), 1e-4)
        raw = (
            torch.log(torch.expm1(torch.tensor(g)))
            if g < 20.0
            else torch.tensor(g)
        )
        self.raw_gamma = nn.Parameter(raw)

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor) -> torch.Tensor:
        """Return ``(B, K, N)`` negative squared-distance attention bias."""
        d2 = torch.cdist(x_k.float(), x_q.float()).pow(2)
        return -F.softplus(self.raw_gamma) * d2


def build_distance_attn_bias(
    dist_bias: DistanceAttnBias,
    x_q: torch.Tensor,
    batch_q: torch.Tensor,
    n_pad_q: int,
    x_k: torch.Tensor,
    batch_k: torch.Tensor,
    k_pad: int,
    batch_size: int,
) -> torch.Tensor:
    """Build dense ``(B, k_pad, n_pad_q)`` cross-attention distance bias."""
    xq, _ = to_dense_batch(
        x_q, batch_q, batch_size=batch_size, max_num_nodes=max(1, n_pad_q)
    )
    xk, _ = to_dense_batch(
        x_k, batch_k, batch_size=batch_size, max_num_nodes=max(1, k_pad)
    )
    return dist_bias(xq[:, :n_pad_q], xk[:, :k_pad])
