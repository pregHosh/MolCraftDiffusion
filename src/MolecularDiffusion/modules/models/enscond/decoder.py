"""Decoder (`HybridGenerator`) and attention/AdaLN building blocks for EnsCond.

Ported from upstream ``enscondflow/models/util.py`` and
``enscondflow/models/decoder.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``). All submodule attribute names
match ``enscond.ckpt`` (`generator.*`, 382 tensors) 1:1.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from MolecularDiffusion.modules.models.enscond.builder import (
    adj_from_node_mask,
)


def adj_from_bonds(bonds: torch.Tensor) -> torch.Tensor:
    """Compute binary adjacency ``(bonds != 0).long()``."""
    return (bonds != 0).long()


def create_attention_mask(node_mask: torch.Tensor) -> torch.Tensor:
    """Build ``[B, N, N]`` additive attention mask (`0.0` / ``-inf``)."""
    adj_matrix = adj_from_node_mask(node_mask, self_connect=True)
    diag = torch.ones_like(node_mask, dtype=torch.long)
    node_idxs = torch.arange(node_mask.size(1), device=node_mask.device)
    adj_matrix[:, node_idxs, node_idxs] = diag

    attn_mask = torch.zeros_like(adj_matrix.float())
    attn_mask[adj_matrix == 0] = float("-inf")
    return attn_mask


def compute_rrwps(adj_matrix: torch.Tensor, iters: int) -> torch.Tensor:
    """Compute Relative Random Walk Probabilities ``[B, N, N, iters]``."""
    bs, n_nodes, _ = adj_matrix.shape
    device = adj_matrix.device
    adj_clone = adj_matrix.clone()
    idx = torch.arange(n_nodes, device=device)
    adj_clone[:, idx, idx] = 1

    degrees = adj_clone.sum(dim=1)
    degree_inv = 1.0 / degrees
    trans = adj_clone * degree_inv.unsqueeze(1)

    p_i = torch.eye(n_nodes, device=device).unsqueeze(0).repeat(bs, 1, 1)
    rrwps = torch.zeros(
        (bs, n_nodes, n_nodes, iters), device=device, dtype=torch.float32
    )
    for step_idx in range(iters):
        p_i = torch.bmm(p_i, trans)
        rrwps[:, :, :, step_idx] = p_i
    return rrwps


class NodeEmbedding(nn.Module):
    """Joint coordinate + discrete atom-token embedding (`util.py:88`)."""

    def __init__(
        self, d_model: int, n_atom_types: int, emb_pos: bool = False
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb_pos = emb_pos
        self.atom_emb = nn.Embedding(n_atom_types, d_model)
        self.coord_emb = nn.Linear(3, d_model)
        self.node_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self, coords: torch.Tensor, atoms: torch.Tensor
    ) -> torch.Tensor:
        """Embed ``coords [B,N,3]`` and ``atoms [B,N]`` into node tokens."""
        atom_emb = self.atom_emb(atoms)
        coord_emb = self.coord_emb(coords)
        node_emb = torch.cat((atom_emb, coord_emb), dim=-1)
        node_emb = self.node_proj(node_emb)
        if self.emb_pos:
            pos_embs = self._sinusoidal_embs(node_emb.size(1), atoms.device)
            node_emb = node_emb + pos_embs.unsqueeze(0)
        return node_emb

    def _sinusoidal_embs(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        encs = torch.tensor(
            [dim / self.d_model for dim in range(0, self.d_model, 2)],
            device=device,
        )
        encs = 10000**encs
        pairs = [
            (torch.sin(pos / encs), torch.cos(pos / encs))
            for pos in range(seq_len)
        ]
        stacked = [
            torch.stack(enc, dim=1).flatten()[: self.d_model] for enc in pairs
        ]
        return torch.stack(stacked)


class EdgeEmbedding(nn.Module):
    """Outer-product node + discrete bond embedding (`models/util.py:123`)."""

    def __init__(
        self,
        d_model: int,
        d_out: int,
        n_bond_types: int,
        d_emb: int = 64,
        n_rrwps: int | None = None,
    ) -> None:
        super().__init__()
        rrwps_dim = n_rrwps if n_rrwps is not None and n_rrwps > 0 else 0
        d_edge_in = (d_emb * 2) + rrwps_dim
        self.d_emb = d_emb
        self.n_rrwps = rrwps_dim

        self.node_proj = nn.Linear(d_model, d_emb * 2)
        self.bond_emb = nn.Embedding(n_bond_types, d_emb)
        self.edge_proj = nn.Sequential(
            nn.Linear(d_edge_in, d_out * 2),
            nn.SiLU(),
            nn.Linear(d_out * 2, d_out),
        )

    def forward(
        self, nodes: torch.Tensor, bonds: torch.Tensor
    ) -> torch.Tensor:
        """Embed ``nodes [B,N,d_model]`` + ``bonds [B,N,N]`` -> edges."""
        nodes_a, nodes_b = self.node_proj(nodes).split(self.d_emb, dim=-1)
        pairwise = nodes_a.unsqueeze(2) * nodes_b.unsqueeze(1)
        bond_embs = self.bond_emb(bonds)
        pairwise = torch.cat((pairwise, bond_embs), dim=-1)
        if self.n_rrwps > 0:
            adj = adj_from_bonds(bonds)
            rrwps = compute_rrwps(adj, self.n_rrwps)
            pairwise = torch.cat((pairwise, rrwps), dim=-1)
        return self.edge_proj(pairwise)


class CondEmbedding(nn.Module):
    """Sinusoidal time + AdaLN latent embedder (`models/util.py:159`)."""

    def __init__(
        self,
        d_model: int,
        d_latent: int | None = None,
        n_freqs: int = 128,
        max_period: int = 10000,
    ) -> None:
        super().__init__()
        if n_freqs % 2 != 0:
            msg = f"n_freqs must be even, got {n_freqs}"
            raise ValueError(msg)
        d_time_emb = d_model if d_latent is None else d_latent
        self.d_latent = d_latent
        self.n_freqs = n_freqs
        self.max_period = max_period

        self.time_proj = nn.Sequential(
            nn.Linear(n_freqs, d_time_emb),
            nn.LayerNorm(d_time_emb),
        )
        self.emb = nn.Sequential(
            nn.Linear(d_time_emb, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self, times: torch.Tensor, latents: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Embed ``times [B, 1]`` and ``latents [B, d_latent]``."""
        if self.d_latent is not None and latents is None:
            msg = (
                "Latent conditioning was set but no conditioning "
                "was provided."
            )
            raise ValueError(msg)
        if self.d_latent is None and latents is not None:
            msg = (
                "Latent conditioning was not set but conditioning "
                "was provided."
            )
            raise ValueError(msg)

        embs = self.time_emb(times)
        embs = self.time_proj(embs)
        if latents is not None:
            if latents.ndim == 3 and embs.ndim == 2:  # noqa: PLR2004
                embs = embs.unsqueeze(1)
            embs = embs + latents
        return self.emb(embs)

    def time_emb(self, times: torch.Tensor) -> torch.Tensor:
        """Sinusoidal embedding `[sin, cos]` of width `n_freqs`."""
        if times.ndim == 1:
            times = times.unsqueeze(-1)
        half_dim = self.n_freqs // 2
        log_period = torch.log(
            torch.tensor(self.max_period, device=times.device)
        )
        indices = torch.arange(
            half_dim, dtype=torch.float32, device=times.device
        )
        freqs = torch.exp(indices * -(log_period / half_dim))
        embs = times * freqs.unsqueeze(0)
        return torch.cat([torch.sin(embs), torch.cos(embs)], dim=-1)


class AtomPrediction(nn.Module):
    """Per-slot 38-class atom-token head (`models/util.py:233`)."""

    def __init__(self, d_model: int, n_atom_types: int) -> None:
        super().__init__()
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, n_atom_types),
        )

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """Predict unnormalized atom logits ``[B, N, n_atom_types]``."""
        return self.atom_proj(nodes)


class BondPrediction(nn.Module):
    """Symmetric pairwise 10-class bond head (`models/util.py:248`)."""

    def __init__(self, d_model: int, d_edge: int, n_bond_types: int) -> None:
        super().__init__()
        self.d_edge = d_edge
        self.node_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_edge * 2),
        )
        self.pairwise_proj = nn.Linear(d_edge * 2, d_edge)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_edge),
            nn.Linear(d_edge, d_edge * 2),
            nn.SiLU(),
            nn.Linear(d_edge * 2, n_bond_types),
        )

    def forward(
        self, nodes: torch.Tensor, edges: torch.Tensor
    ) -> torch.Tensor:
        """Predict symmetric bond logits ``[B, N, N, n_bond_types]``."""
        nodes_a, nodes_b = self.node_proj(nodes).split(self.d_edge, dim=-1)
        pairwise = nodes_a.unsqueeze(2) * nodes_b.unsqueeze(1)
        pairwise = torch.cat((edges, pairwise), dim=-1)
        pairwise = self.pairwise_proj(pairwise)
        return self.out_proj(pairwise + pairwise.transpose(1, 2))


class AdaParams:
    """Adaptive LayerNorm modulation triple ``(alpha, beta, gamma)``."""

    def __init__(
        self, alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma


class NormParams(nn.Module):
    """Zero-initialized AdaLN parameter generator (`models/util.py:292`)."""

    def __init__(
        self,
        d_model: int,
        n_blocks: int = 2,
        cond: bool = False,
        two_layer: bool = False,
        d_cond: int | None = None,
    ) -> None:
        super().__init__()
        if not cond and d_cond is not None:
            msg = "If cond is False for NormParams, d_cond must be None."
            raise ValueError(msg)

        cond_dim = d_model if d_cond is None else d_cond
        d_proj_in = d_model * 2 if two_layer else cond_dim

        self.d_model = d_model
        self.n_blocks = n_blocks
        self.cond = cond
        self.two_layer = two_layer

        if cond:
            if two_layer:
                self.in_proj = nn.Sequential(
                    nn.Linear(cond_dim, d_model * 2),
                    nn.SiLU(),
                )
            self.shift_scale_proj = nn.Linear(
                d_proj_in, d_model * n_blocks * 2
            )
            self.out_scale_proj = nn.Linear(d_proj_in, d_model * n_blocks)
        else:
            self.gammas = nn.Parameter(torch.ones(n_blocks, 1, d_model))
            self.betas = nn.Parameter(torch.zeros(n_blocks, 1, d_model))
            self.alphas = nn.Parameter(torch.zeros(n_blocks, 1, d_model))

    def forward(self, cond: torch.Tensor | None = None) -> list[AdaParams]:
        """Compute one ``AdaParams`` set per sub-block."""
        if cond is None and self.cond:
            msg = "Conditioning was set on NormParams but cond was None."
            raise ValueError(msg)
        if cond is not None and not self.cond:
            msg = "Conditioning was False on NormParams but cond was given."
            raise ValueError(msg)

        if not self.cond:
            return [
                AdaParams(
                    self.alphas[b_idx], self.betas[b_idx], self.gammas[b_idx]
                )
                for b_idx in range(self.n_blocks)
            ]

        assert cond is not None
        proj_cond = self.in_proj(cond) if self.two_layer else cond
        ada_params = (
            proj_cond.sum(dim=1)
            if proj_cond.ndim == 3  # noqa: PLR2004
            else proj_cond
        )
        shift_scales = self.shift_scale_proj(ada_params).split(
            self.d_model * 2, dim=-1
        )
        out_scales = self.out_scale_proj(ada_params).split(
            self.d_model, dim=-1
        )

        param_sets: list[AdaParams] = []
        for b_idx in range(self.n_blocks):
            beta, gamma = shift_scales[b_idx].split(self.d_model, dim=-1)
            param_sets.append(AdaParams(out_scales[b_idx], beta, gamma))
        return param_sets

    def init_params_(self) -> None:
        """Zero-initialize ``out_scale_proj`` so residuals start at 0."""
        if self.cond:
            nn.init.zeros_(self.out_scale_proj.weight)
            nn.init.zeros_(self.out_scale_proj.bias)


class AdaLN(nn.Module):
    """Affine-free LayerNorm modulated by ``gamma`` and ``beta``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)

    def forward(
        self, nodes: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``norm(nodes) * gamma + beta`` across node or edge tensors."""
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        if nodes.ndim != gamma.ndim:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return (self.norm(nodes) * gamma) + beta


class BiasedAttention(nn.Module):
    """Multi-head SDPA with optional pairwise additive bias (`util.py:399`)."""

    def __init__(
        self,
        d_qk: int,
        d_v: int,
        n_heads: int,
        mult_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_qk % n_heads != 0 or d_v % n_heads != 0:
            msg = (
                f"d_qk ({d_qk}) and d_v ({d_v}) must be divisible "
                f"by n_heads ({n_heads})"
            )
            raise ValueError(msg)
        self.d_qk = d_qk
        self.d_v = d_v
        self.n_heads = n_heads
        self.mult_bias = mult_bias
        self._flex_attention: Any = None
        if mult_bias:
            from torch.nn.attention.flex_attention import (  # noqa: PLC0415
                flex_attention,
            )

            self._flex_attention = torch.compile(flex_attention)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute multi-head dot-product attention ``[B, N_q, d_v]``."""
        q = query.unflatten(-1, (-1, self.n_heads)).movedim(-1, 1).contiguous()
        k = key.unflatten(-1, (-1, self.n_heads)).movedim(-1, 1).contiguous()
        v = value.unflatten(-1, (-1, self.n_heads)).movedim(-1, 1).contiguous()

        if self.mult_bias and attn_bias is not None:
            mask_use = attn_mask

            def score_mod(
                score: torch.Tensor,
                batch: torch.Tensor,
                head: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                out_s = score * attn_bias[batch, q_idx, kv_idx, head]
                if mask_use is not None:
                    out_s = out_s + mask_use[batch, q_idx, kv_idx]
                return out_s

            attn_out = self._flex_attention(q, k, v, score_mod=score_mod)
            return attn_out.movedim(1, -1).flatten(2, 3)

        bias: torch.Tensor | None = None
        if attn_bias is not None and attn_mask is not None:
            bias = attn_bias.movedim(-1, 1) + attn_mask.unsqueeze(1)
        elif attn_bias is not None:
            bias = attn_bias.movedim(-1, 1)
        elif attn_mask is not None:
            bias = attn_mask.unsqueeze(1)

        if bias is not None and bias.dtype != q.dtype:
            bias = bias.to(dtype=q.dtype)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return attn_out.movedim(1, -1).flatten(2, 3)


class SelfAttention(nn.Module):
    """Multi-head node self-attention (`models/util.py:477`)."""

    def __init__(
        self, d_model: int, n_heads: int, attn_gate: bool = False
    ) -> None:
        super().__init__()
        d_node_proj = d_model * 4 if attn_gate else 3 * d_model
        self.d_model = d_model
        self.attn_gate = attn_gate
        self.node_proj = nn.Linear(d_model, d_node_proj)
        self.attention = BiasedAttention(d_model, d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        nodes: torch.Tensor,
        bias: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply self-attention to ``nodes [B, N, d_model]``."""
        splits = self.node_proj(nodes).split(self.d_model, dim=-1)
        q, k, v = splits[:3]
        out = self.attention(q, k, v, attn_bias=bias, attn_mask=attn_mask)
        if self.attn_gate:
            out = out * torch.sigmoid(splits[3])
        return self.out_proj(out)


class CondAttention(nn.Module):
    """Joint self + conditioning cross-attention (`models/util.py:510`)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.q_node_proj = nn.Linear(d_model, d_model)
        self.kv_node_proj = nn.Linear(d_model, d_model * 2)
        self.kv_cond_proj = nn.Linear(d_model, d_model * 2)
        self.attn = BiasedAttention(d_model, d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        nodes: torch.Tensor,
        conds: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend ``nodes [B, N, d]`` over ``[nodes || conds]``."""
        q = self.q_node_proj(nodes)
        k, v = self.kv_node_proj(nodes).split(self.d_model, dim=-1)
        if conds is not None:
            k_cond, v_cond = self.kv_cond_proj(conds).split(
                self.d_model, dim=-1
            )
            k = torch.cat((k, k_cond), dim=1)
            v = torch.cat((v, v_cond), dim=1)
        attn_out = self.attn(q, k, v, attn_bias=bias, attn_mask=attn_mask)
        return self.out_proj(attn_out)


class FeatureMix(nn.Module):
    """Two-layer SiLU feedforward MLP (`models/util.py:555`)."""

    def __init__(
        self,
        d_model: int,
        d_out: int | None = None,
        ff_factor: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        out_dim = d_model if d_out is None else d_out
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * ff_factor),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_factor, out_dim),
        )

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """Apply feedforward MLP."""
        return self.mlp(nodes)


class GraphAttention(nn.Module):
    """SemlaFlow-style pairwise node-edge attention (`decoder.py:23`)."""

    def __init__(self, d_model: int, d_edge: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            msg = (
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
            raise ValueError(msg)
        d_node_proj = (d_edge * 2) + d_model
        d_edge_out = d_edge + n_heads

        self.d_model = d_model
        self.d_edge = d_edge
        self.n_heads = n_heads

        self.node_proj = nn.Linear(d_model, d_node_proj)
        self.message_proj = nn.Linear(d_edge, d_edge_out)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update ``nodes [B, N, d_model]`` and ``edges [B, N, N, d_edge]``."""
        proj_nodes = self.node_proj(nodes)
        q, k, v = proj_nodes.split(
            (self.d_edge, self.d_edge, self.d_model), dim=-1
        )
        v_heads = v.unflatten(-1, (-1, self.n_heads))

        pairwise = (q.unsqueeze(2) * k.unsqueeze(1)) * torch.sigmoid(edges)
        heads, edge_out = self.message_proj(pairwise).split(
            (self.n_heads, self.d_edge), dim=-1
        )

        mask_term = (
            attn_mask.to(dtype=heads.dtype)
            if attn_mask.dtype != heads.dtype
            else attn_mask
        )
        scores = torch.softmax(heads + mask_term.unsqueeze(-1), dim=2)
        if scores.dtype != v_heads.dtype:
            scores = scores.to(dtype=v_heads.dtype)
        attn_out = torch.einsum("bnmh,bmdh->bndh", scores, v_heads).flatten(
            2, 3
        )
        node_out = self.out_proj(attn_out)
        return node_out, edge_out


class TransformerLayer(nn.Module):
    """Node + conditioning AdaLN transformer layer (`models/decoder.py:70`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ada_cond: bool = False,
        ff_factor: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ada_cond = ada_cond
        self.ada_params = NormParams(
            d_model, cond=ada_cond, n_blocks=2, two_layer=False
        )
        self.attn_norm = AdaLN(d_model)
        self.ff_norm = AdaLN(d_model)
        self.cond_norm = nn.LayerNorm(d_model)
        self.attn = CondAttention(d_model, n_heads)
        self.ff = FeatureMix(d_model, ff_factor=ff_factor, dropout=dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        ada_cond: torch.Tensor | None = None,
        attn_cond: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one node+conditioning transformer layer."""
        adas = self.ada_params(ada_cond)
        norm_cond = (
            self.cond_norm(attn_cond) if attn_cond is not None else None
        )

        norm_nodes = self.attn_norm(nodes, adas[0].gamma, adas[0].beta)
        attn_out = self.attn(
            norm_nodes, conds=norm_cond, bias=bias, attn_mask=attn_mask
        )
        nodes = (attn_out * adas[0].alpha.unsqueeze(1)) + nodes

        norm_nodes = self.ff_norm(nodes, adas[1].gamma, adas[1].beta)
        ff_out = self.ff(norm_nodes)
        return (ff_out * adas[1].alpha.unsqueeze(1)) + nodes


class GraphLayer(nn.Module):
    """Joint node+edge geometric graph transformer layer (`decoder.py:116`)."""

    def __init__(
        self,
        d_model: int,
        d_edge: int,
        n_heads: int,
        ada_cond: bool = True,
        ff_factor: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_ada = NormParams(d_model, cond=ada_cond, two_layer=True)
        self.edge_ada = NormParams(
            d_edge, cond=ada_cond, d_cond=d_model, two_layer=True
        )

        self.node_attn_norm = AdaLN(d_model)
        self.node_ff_norm = AdaLN(d_model)
        self.edge_attn_norm = AdaLN(d_edge)
        self.edge_ff_norm = AdaLN(d_edge)

        self.attention = GraphAttention(d_model, d_edge, n_heads)
        self.node_ff = FeatureMix(
            d_model, ff_factor=ff_factor, dropout=dropout
        )
        self.edge_ff = FeatureMix(d_edge, ff_factor=2, dropout=dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        ada_cond: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one node+edge update layer."""
        node_adas = self.node_ada(ada_cond)
        edge_adas = self.edge_ada(ada_cond)

        norm_nodes = self.node_attn_norm(
            nodes, node_adas[0].gamma, node_adas[0].beta
        )
        norm_edges = self.edge_attn_norm(
            edges, edge_adas[0].gamma, edge_adas[0].beta
        )

        node_out, edge_out = self.attention(
            norm_nodes, norm_edges, attn_mask=attn_mask
        )
        nodes = (node_out * node_adas[0].alpha.unsqueeze(1)) + nodes
        edges = (
            edge_out * edge_adas[0].alpha.unsqueeze(1).unsqueeze(2)
        ) + edges

        norm_nodes = self.node_ff_norm(
            nodes, node_adas[1].gamma, node_adas[1].beta
        )
        node_out = self.node_ff(norm_nodes)
        nodes = (node_out * node_adas[1].alpha.unsqueeze(1)) + nodes

        norm_edges = self.edge_ff_norm(
            edges, edge_adas[1].gamma, edge_adas[1].beta
        )
        edge_out = self.edge_ff(norm_edges)
        edges = (
            edge_out * edge_adas[1].alpha.unsqueeze(1).unsqueeze(2)
        ) + edges
        return nodes, edges


class HybridBlock(nn.Module):
    """3 ``TransformerLayer`` + 1 ``GraphLayer`` block (`decoder.py:175`)."""

    def __init__(
        self,
        d_model: int,
        d_edge: int,
        n_heads: int,
        n_layers: int,
        ada_cond: bool = False,
        ff_factor: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_layers < 2:  # noqa: PLR2004
            msg = f"n_layers in HybridBlock must be >= 2, got {n_layers}"
            raise ValueError(msg)
        d_bias = (n_layers - 1) * n_heads
        self.n_heads = n_heads
        self._d_bias = d_bias

        layer = TransformerLayer(
            d_model,
            n_heads,
            ada_cond=ada_cond,
            ff_factor=ff_factor,
            dropout=dropout,
        )
        self.bias_proj = nn.Linear(d_edge, d_bias)
        self.layers = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(n_layers - 1)]
        )
        self.graph_layer = GraphLayer(
            d_model,
            d_edge,
            n_heads,
            ada_cond=ada_cond,
            ff_factor=ff_factor,
            dropout=dropout,
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        ada_cond: torch.Tensor | None,
        attn_cond: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one hybrid block over ``nodes`` and ``edges``."""
        biases_full = self.bias_proj(edges)
        if attn_cond is not None:
            zero_bias = torch.zeros(
                (*nodes.shape[:2], attn_cond.size(1), self._d_bias),
                device=biases_full.device,
                dtype=biases_full.dtype,
            )
            biases_full = torch.cat((biases_full, zero_bias), dim=2)
        biases = biases_full.split(self.n_heads, dim=-1)

        for idx, layer in enumerate(self.layers):
            nodes = layer(
                nodes,
                ada_cond=ada_cond,
                attn_cond=attn_cond,
                bias=biases[idx],
                attn_mask=attn_mask,
            )

        node_attn_mask = attn_mask[:, :, : nodes.size(1)]
        return self.graph_layer(
            nodes, edges, ada_cond=ada_cond, attn_mask=node_attn_mask
        )


class HybridGenerator(nn.Module):
    """Joint continuous/discrete flow-matching decoder (`decoder.py:242`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_edge: int,
        n_layers: int,
        n_blocks: int,
        n_atom_types: int,
        n_bond_types: int,
        ff_factor: int = 4,
        dropout: float = 0.1,
        d_emb: int = 64,
    ) -> None:
        super().__init__()
        if (n_layers % n_blocks) != 0:
            msg = (
                f"n_layers ({n_layers}) must be divisible "
                f"by n_blocks ({n_blocks})"
            )
            raise ValueError(msg)
        layers_per_block = n_layers // n_blocks

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_edge = d_edge
        self._hparams: dict[str, Any] = {
            "d_model": d_model,
            "n_heads": n_heads,
            "d_edge": d_edge,
            "n_layers": n_layers,
            "n_blocks": n_blocks,
            "ff_factor": ff_factor,
            "dropout": dropout,
            "d_emb": d_emb,
        }

        self.node_emb = NodeEmbedding(d_model, n_atom_types)
        self.edge_emb = EdgeEmbedding(
            d_model, d_edge, n_bond_types, d_emb=d_emb
        )
        self.cond_emb = CondEmbedding(d_model, d_latent=d_model)
        self.attn_cond_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * ff_factor),
            nn.SiLU(),
            nn.Linear(d_model * ff_factor, d_model),
        )

        block = HybridBlock(
            d_model,
            d_edge,
            n_heads,
            layers_per_block,
            ada_cond=True,
            ff_factor=ff_factor,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [copy.deepcopy(block) for _ in range(n_blocks)]
        )

        self.coord_pred = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )
        self.atom_pred = AtomPrediction(d_model, n_atom_types)
        self.bond_pred = BondPrediction(d_model, d_edge, n_bond_types)

    @property
    def hparams(self) -> dict[str, Any]:
        """Upstream hyperparameter dict."""
        return self._hparams

    def forward(
        self,
        coords: torch.Tensor,
        atoms: torch.Tensor,
        bonds: torch.Tensor,
        ada_latents: torch.Tensor,
        times: torch.Tensor,
        mask: torch.Tensor | None = None,
        conds: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict endpoint ``(coords, atom_logits, bond_logits)``."""
        if conds is not None and cond_mask is None:
            msg = "cond_mask must be provided if conditioning is provided."
            raise ValueError(msg)

        node_mask = torch.ones_like(atoms) if mask is None else mask
        attn_mask = self._create_attn_mask(node_mask, cond_mask)

        nodes = self.node_emb(coords, atoms)
        edges = self.edge_emb(nodes, bonds)

        adas = self.cond_emb(times, latents=ada_latents)
        if adas.ndim == 2:  # noqa: PLR2004
            adas = adas.unsqueeze(1)
        attn_cond = (
            self.attn_cond_mlp(conds) + conds if conds is not None else None
        )

        for block in self.blocks:
            nodes, edges = block(
                nodes,
                edges,
                ada_cond=adas,
                attn_cond=attn_cond,
                attn_mask=attn_mask,
            )

        pred_coords = self.coord_pred(nodes)
        pred_atoms = self.atom_pred(nodes)
        pred_bonds = self.bond_pred(nodes, edges)
        return pred_coords, pred_atoms, pred_bonds

    @staticmethod
    def _create_attn_mask(
        node_mask: torch.Tensor, cond_mask: torch.Tensor | None
    ) -> torch.Tensor:
        adj_matrix = adj_from_node_mask(node_mask, self_connect=True)
        diag = torch.ones_like(node_mask, dtype=torch.long)
        node_idxs = torch.arange(node_mask.size(1), device=node_mask.device)
        adj_matrix[:, node_idxs, node_idxs] = diag

        if cond_mask is not None:
            cond_adj_matrix = cond_mask.long().unsqueeze(1).expand(
                -1, node_mask.size(1), -1
            )
            adj_matrix = torch.cat((adj_matrix, cond_adj_matrix), dim=2)

        attn_mask = torch.zeros_like(adj_matrix.float())
        attn_mask[adj_matrix == 0] = float("-inf")
        return attn_mask
