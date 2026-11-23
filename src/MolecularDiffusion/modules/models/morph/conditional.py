"""Conditional DiT backbones, context encoders, and weight loader."""

from __future__ import annotations

import math
import re
import sys
import types
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import to_dense_batch

from MolecularDiffusion.modules.models.morph.dit import (
    DiTBackbone,
    MorphDiTBackboneWithHeads,
    SwiGLU,
    _clean_kwargs,
    _swiglu_width,
)
from MolecularDiffusion.modules.models.morph.layers import (
    BiasedSelfAttentionBlock,
    DistanceAttnBias,
    ExtrapolatableCountEmbedding,
    PairBias,
    RBFEmbedding,
    build_distance_attn_bias,
    compute_dense_index,
    pad_dense,
    unpad_dense,
)
from MolecularDiffusion.modules.models.morph.vocab import (
    ChemBatch,
    Distributions,
    Vocab,
    batched_triu_edge_layout,
    filter_nodes,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

CondPorts = dict[str, torch.Tensor | None]

_EDGE_SC_SC = 2
_N_EDGE_SCAFFOLD_TYPES = 3


class GatedCrossAttention(nn.Module):
    """Flamingo-style tanh-gated cross-attention and SwiGLU FFN block."""

    def __init__(
        self,
        hidden_dim: int,
        ctx_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
    ) -> None:
        """Initialize query/KV projections, SwiGLU FFN, and zero-init gates."""
        super().__init__()
        if hidden_dim % num_heads != 0:
            msg = (
                f"hidden_dim ({hidden_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
            raise ValueError(msg)
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_dim) // self.num_heads
        self.scale = self.head_dim**-0.5

        self.norm_q = nn.LayerNorm(int(hidden_dim))
        self.norm_kv = nn.LayerNorm(int(ctx_dim))
        self.q_proj = nn.Linear(int(hidden_dim), int(hidden_dim), bias=True)
        self.kv_proj = nn.Linear(int(ctx_dim), 2 * int(hidden_dim), bias=True)
        self.out_proj = nn.Linear(int(hidden_dim), int(hidden_dim), bias=True)
        self.attn_gate = nn.Parameter(torch.zeros(1))

        mlp_hidden = _swiglu_width(int(hidden_dim), float(mlp_ratio), 64)
        self.norm_ffn = nn.LayerNorm(int(hidden_dim))
        self.ffn = SwiGLU(int(hidden_dim), mlp_hidden)
        self.ffn_gate = nn.Parameter(torch.zeros(1))
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        nn.init.zeros_(self.attn_gate)
        nn.init.zeros_(self.ffn_gate)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: torch.Tensor | None,
        attn_bias: torch.Tensor | None,
        query_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Attend atom queries ``x`` to context tokens ``ctx``."""
        bsz, n_len, _ = x.shape
        k_len = ctx.shape[1]
        if k_len == 0 or n_len == 0:
            return x

        has_context = None
        safe_ctx_mask = ctx_mask
        if ctx_mask is not None:
            has_context = ctx_mask.any(dim=-1)
            if bool((~has_context).any()):
                safe_ctx_mask = ctx_mask.clone()
                safe_ctx_mask[~has_context, 0] = True

        q = self.q_proj(self.norm_q(x))
        k, v = self.kv_proj(self.norm_kv(ctx)).chunk(2, dim=-1)
        q = q.view(bsz, n_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask: torch.Tensor | None = None
        if attn_bias is not None or ctx_mask is not None:
            if attn_bias is not None:
                attn_mask = (
                    attn_bias.transpose(-1, -2)
                    if attn_bias.dim() == 4
                    else attn_bias.transpose(1, 2).unsqueeze(1)
                ).to(q.dtype)
            else:
                attn_mask = torch.zeros(
                    (bsz, 1, n_len, k_len), dtype=q.dtype, device=q.device
                )
            if safe_ctx_mask is not None:
                attn_mask = attn_mask.masked_fill(
                    ~safe_ctx_mask[:, None, None, :], float("-inf")
                )

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, n_len, -1)
        out = self.out_proj(out)

        if query_mask is not None:
            out = out * query_mask.unsqueeze(-1).to(out.dtype)
        if has_context is not None:
            out = out * has_context[:, None, None].to(out.dtype)

        x = x + torch.tanh(self.attn_gate) * out
        ffn_out = self.ffn(self.norm_ffn(x))
        if has_context is not None:
            ffn_out = ffn_out * has_context[:, None, None].to(ffn_out.dtype)
        return x + torch.tanh(self.ffn_gate) * ffn_out


class ConditionalDiTBackbone(nn.Module):
    """DiT backbone composing ``self.dit`` with four zero-gated cond ports."""

    graph_gate: nn.Parameter | None
    node_gate: nn.Parameter | None
    edge_cond_gate: nn.Parameter | None

    def __init__(
        self,
        d_input: int,
        d_cond: int,
        ctx_dim: int | None = None,
        d_model: int = 512,
        out_node_nf: int = 256,
        out_edge_nf: int | None = None,
        num_layers: int = 8,
        nhead: int = 16,
        mlp_ratio: float = 4.0,
        in_edge_nf: int = 128,
        rbf_embedding_args: Mapping[str, Any] | None = None,
        pair_bias_hidden_dim: int = 32,
        pair_bias_all_layers: bool | None = None,
        pair_bias_mode: str | None = None,
        ffn_hidden_dim: int | None = None,
        ffn_multiple_of: int = 64,
        qk_norm: bool = True,
        edge_pair_dim: int | None = None,
        coordinate_output_init_std: float = 0.0,
        center_coordinate_output: bool = True,
        num_atom_types: int | None = 10,
        use_cross_attn: bool = False,
        use_node_cond: bool = False,
        use_edge_cond: bool = False,
        cross_attn_mlp_ratio: float | None = None,
        lora: Mapping[str, Any] | None = None,
        use_graph_cond: bool = False,
        cross_attn_position: str = "residual",
    ) -> None:
        """Initialize conditional DiT trunk and requested gated ports."""
        super().__init__()
        if use_cross_attn and ctx_dim is None:
            msg = "ctx_dim is required when use_cross_attn=True"
            raise ValueError(msg)
        if cross_attn_position not in ("residual", "post_norm1"):
            msg = f"Invalid cross_attn_position {cross_attn_position!r}"
            raise ValueError(msg)
        self.ctx_dim = ctx_dim
        self.in_edge_nf = int(in_edge_nf)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)

        self.use_cross_attn = bool(use_cross_attn)
        self.cross_attn_position = cross_attn_position
        self.use_node_cond = bool(use_node_cond)
        self.use_edge_cond = bool(use_edge_cond)
        self.use_graph_cond = bool(use_graph_cond)

        self.dit = DiTBackbone(
            d_input=d_input,
            d_cond=d_cond,
            d_model=d_model,
            out_node_nf=out_node_nf,
            out_edge_nf=out_edge_nf,
            num_layers=num_layers,
            nhead=nhead,
            mlp_ratio=mlp_ratio,
            in_edge_nf=in_edge_nf,
            rbf_embedding_args=rbf_embedding_args,
            pair_bias_hidden_dim=pair_bias_hidden_dim,
            pair_bias_all_layers=pair_bias_all_layers,
            pair_bias_mode=pair_bias_mode,
            ffn_hidden_dim=ffn_hidden_dim,
            ffn_multiple_of=ffn_multiple_of,
            qk_norm=qk_norm,
            edge_pair_dim=edge_pair_dim,
            coordinate_output_init_std=coordinate_output_init_std,
            center_coordinate_output=center_coordinate_output,
            num_atom_types=num_atom_types,
            lora=lora,
        )

        if self.use_cross_attn:
            assert ctx_dim is not None
            x_ratio = (
                float(mlp_ratio)
                if cross_attn_mlp_ratio is None
                else float(cross_attn_mlp_ratio)
            )
            self.cross_attn_blocks: nn.ModuleList | None = nn.ModuleList(
                [
                    GatedCrossAttention(
                        self.d_model, int(ctx_dim), self.nhead, x_ratio
                    )
                    for _ in range(self.num_layers)
                ]
            )
        else:
            self.cross_attn_blocks = None

        if self.use_graph_cond:
            self.graph_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("graph_gate", None)

        if self.use_node_cond:
            self.node_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("node_gate", None)

        if self.use_edge_cond:
            self.edge_cond_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("edge_cond_gate", None)

    @property
    def pos_out(self) -> nn.Module:
        """Expose underlying DiT coordinate readout."""
        return self.dit.pos_out

    def set_lora_trainable(self, trainable: bool = True) -> int:
        """Forward LoRA trainability toggle to ``self.dit``."""
        return self.dit.set_lora_trainable(trainable)

    def forward(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        e_embed: torch.Tensor,
        batch: torch.Tensor,
        max_seqlen: int,
        cond_tokens: torch.Tensor | None = None,
        cond_token_mask: torch.Tensor | None = None,
        cond_token_attn_bias: torch.Tensor | None = None,
        node_cond: torch.Tensor | None = None,
        edge_cond: torch.Tensor | None = None,
        atom_types: torch.Tensor | None = None,
        node_counts: torch.Tensor | None = None,
        graph_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run conditional DiT trunk with zero-gated external conditioning."""
        if node_counts is None:
            node_counts = torch.bincount(batch, minlength=cond.shape[0])
        h, cu_seqlens, c = self.dit.encode(
            a_embed, x, cond, batch, node_counts
        )
        if graph_cond is not None:
            if self.graph_gate is None:
                msg = "graph_cond supplied with use_graph_cond=False"
                raise ValueError(msg)
            c = c + torch.tanh(self.graph_gate) * graph_cond

        triu_edge_positions, full_to_triu = batched_triu_edge_layout(
            edge_index, batch, node_counts
        )

        if node_cond is not None:
            if self.node_gate is None:
                msg = "node_cond supplied with use_node_cond=False"
                raise ValueError(msg)
            h = h + torch.tanh(self.node_gate) * node_cond.to(dtype=h.dtype)

        batch_size = cond.shape[0]
        do_cross_attn = (
            self.cross_attn_blocks is not None and cond_tokens is not None
        )
        dense_slot = compute_dense_index(
            batch, batch_size, max_seqlen, node_counts
        )
        pair_bias, atom_mask, distance_embed = self.dit.pair_bias(
            x,
            edge_index,
            e_embed,
            batch,
            batch_size,
            max_seqlen,
            atom_types=atom_types,
            lengths=node_counts,
            dense_slot=dense_slot,
            triu_edge_positions=triu_edge_positions,
        )

        for i, block in enumerate(self.dit.blocks):
            normalized_attention_input = None
            if do_cross_attn:
                assert self.cross_attn_blocks is not None
                assert cond_tokens is not None
                cross_in = (
                    block.norm1(h)  # type: ignore[operator]
                    if self.cross_attn_position == "post_norm1"
                    else h
                )
                h_dense = pad_dense(
                    cross_in, dense_slot, batch_size, max_seqlen
                )
                h_dense = self.cross_attn_blocks[i](
                    h_dense,
                    cond_tokens,
                    cond_token_mask,
                    cond_token_attn_bias,
                    query_mask=atom_mask,
                )
                conditioned = unpad_dense(h_dense, dense_slot)
                if self.cross_attn_position == "post_norm1":
                    normalized_attention_input = conditioned
                else:
                    h = conditioned

            h = block(
                h,
                c,
                batch,
                cu_seqlens,
                max_seqlen,
                pair_bias=self.dit.pair_bias_for_layer(pair_bias, i),
                atom_mask=atom_mask,
                dense_slot=dense_slot,
                normalized_attention_input=normalized_attention_input,
            )

        if edge_cond is not None:
            if self.edge_cond_gate is None:
                msg = "edge_cond supplied with use_edge_cond=False"
                raise ValueError(msg)
            e_embed = e_embed + torch.tanh(self.edge_cond_gate) * edge_cond

        triu_edge_index = (
            edge_index[0][triu_edge_positions],
            edge_index[1][triu_edge_positions],
        )
        h_out, x_out, e_out = self.dit.decode(
            h,
            c,
            batch,
            x,
            triu_edge_index,
            e_embed[triu_edge_positions],
            distance_embed,
        )
        return h_out, x_out, e_out, full_to_triu


class ConditionalDiTBackboneWithHeads(MorphDiTBackboneWithHeads):
    """``MorphDiTBackboneWithHeads`` forwarding optional conditioning ports."""

    def freeze_pretrained(self) -> int:
        """Freeze pretrained clean-lane modules while keeping adapters/LoRA."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.embedding_backbone.requires_grad_(False)
        self.backbone.dit.requires_grad_(False)
        self.backbone.dit.set_lora_trainable()
        self.heads.requires_grad_(False)
        self.insertion_head.requires_grad_(False)
        self.ins_edge_head.requires_grad_(False)
        after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return before - after

    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        cond_tokens: torch.Tensor | None = None,
        cond_token_mask: torch.Tensor | None = None,
        cond_token_attn_bias: torch.Tensor | None = None,
        node_cond: torch.Tensor | None = None,
        edge_cond: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        graph_cond: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Predict clean states and edits using optional conditions."""
        x, a, _c, _e, edge_index, batch = mols_t.unpack()
        if max_seqlen is None:
            max_seqlen = mols_t.max_seqlen
        a_embed, e_embed, cond = self.embedding_backbone(mols_t, t)
        edge_index_tuple = (edge_index[0], edge_index[1])
        h, x_out, e_out_triu, full_to_triu = self.backbone(
            a_embed,
            x,
            cond,
            edge_index_tuple,
            e_embed,
            batch,
            max_seqlen,
            cond_tokens=cond_tokens,
            cond_token_mask=cond_token_mask,
            cond_token_attn_bias=cond_token_attn_bias,
            node_cond=node_cond,
            edge_cond=edge_cond,
            graph_cond=graph_cond,
            atom_types=a,
            node_counts=mols_t.num_nodes_per_graph,
        )
        return self._assemble_outputs(
            h, x_out, e_out_triu, full_to_triu, x, batch, edge_index_tuple
        )


class ConditioningDiTBackboneWithHeads(ConditionalDiTBackboneWithHeads):
    """Template-method base populating conditioning ports before forward."""

    def _build_conditioning(
        self,
        mols_t: ChemBatch,
        cond: CondPorts,
        force_uncond: bool,
    ) -> CondPorts:
        del mols_t, force_uncond
        return cond

    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        cond_tokens: torch.Tensor | None = None,
        cond_token_mask: torch.Tensor | None = None,
        cond_token_attn_bias: torch.Tensor | None = None,
        node_cond: torch.Tensor | None = None,
        edge_cond: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        force_uncond: bool = False,
        graph_cond: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Encode task context and run the conditional DiT with heads."""
        cond = self._build_conditioning(
            mols_t,
            {
                "cond_tokens": cond_tokens,
                "cond_token_mask": cond_token_mask,
                "cond_token_attn_bias": cond_token_attn_bias,
                "node_cond": node_cond,
                "edge_cond": edge_cond,
                "graph_cond": graph_cond,
            },
            force_uncond,
        )
        return super().forward(mols_t, t, max_seqlen=max_seqlen, **cond)


class LightweightContextEncoder(nn.Module):
    """Per-atom (type/charge/position) context featurizer + self-attention."""

    def __init__(
        self,
        num_atom_types: int,
        num_charges: int,
        atom_embed_dim: int = 64,
        charge_embed_dim: int = 16,
        pos_embed_dim: int = 32,
        ctx_dim: int = 128,
        extra_feat_dim: int = 0,
        num_attn_layers: int = 0,
        nhead: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_pair_bias: bool = False,
        num_edge_types: int | None = None,
        edge_embed_dim: int = 32,
        num_rbf: int = 32,
        rbf_dmax: float = 5.0,
        pair_bias_hidden_dim: int = 32,
    ) -> None:
        """Initialize context atom/charge/position embeddings and self-attn."""
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.atom_embed = nn.Embedding(
            int(num_atom_types), int(atom_embed_dim)
        )
        self.charge_embed = nn.Embedding(
            int(num_charges), int(charge_embed_dim)
        )
        self.pos_proj = nn.Sequential(
            nn.Linear(3, int(pos_embed_dim)),
            nn.GELU(),
            nn.Linear(int(pos_embed_dim), int(pos_embed_dim)),
        )

        feat_dim = (
            int(atom_embed_dim)
            + int(charge_embed_dim)
            + int(pos_embed_dim)
            + int(extra_feat_dim)
        )
        self.token_proj = nn.Sequential(
            nn.Linear(feat_dim, self.ctx_dim),
            nn.GELU(),
            nn.Linear(self.ctx_dim, self.ctx_dim),
        )

        self.attn: nn.TransformerEncoder | None = None
        self.biased_blocks: nn.ModuleList | None = None
        self.edge_embed: nn.Embedding | None = None
        self.pair_bias: PairBias | None = None

        if use_pair_bias:
            if num_attn_layers <= 0 or num_edge_types is None:
                msg = "use_pair_bias requires num_attn_layers>0 & edge types"
                raise ValueError(msg)
            self.edge_embed = nn.Embedding(
                int(num_edge_types), int(edge_embed_dim)
            )
            self.pair_bias = PairBias(
                rbf_embedding=RBFEmbedding(
                    num_rbf=int(num_rbf),
                    rbf_dmax=float(rbf_dmax),
                    out_dim=int(num_rbf),
                    trainable=False,
                ),
                rbf_out_dim=int(num_rbf),
                edge_nf=int(edge_embed_dim),
                num_heads=int(nhead),
                hidden_dim=int(pair_bias_hidden_dim),
                num_atom_types=None,
            )
            self.biased_blocks = nn.ModuleList(
                BiasedSelfAttentionBlock(
                    self.ctx_dim, int(nhead), float(mlp_ratio), float(dropout)
                )
                for _ in range(int(num_attn_layers))
            )
        elif num_attn_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=self.ctx_dim,
                nhead=int(nhead),
                dim_feedforward=int(self.ctx_dim * float(mlp_ratio)),
                dropout=float(dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.attn = nn.TransformerEncoder(
                layer,
                num_layers=int(num_attn_layers),
                norm=nn.LayerNorm(self.ctx_dim),
            )

    def base_feats(
        self, a: torch.Tensor, c: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """Return concatenated ``[atom | charge | position]`` embeddings."""
        a_emb = self.atom_embed(a)
        c_emb = self.charge_embed(c)
        x_emb = self.pos_proj(x.to(dtype=a_emb.dtype))
        return torch.cat([a_emb, c_emb, x_emb], dim=-1)

    def apply_self_attn(
        self, cond_tokens: torch.Tensor, cond_token_mask: torch.Tensor
    ) -> torch.Tensor:
        """Mix tokens within each graph and zero padded positions."""
        if self.attn is None or cond_tokens.shape[1] == 0:
            return cond_tokens
        out = self.attn(cond_tokens, src_key_padding_mask=~cond_token_mask)
        return out.masked_fill(~cond_token_mask.unsqueeze(-1), 0.0)

    def encode(
        self, mol: ChemBatch, extra_feat: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``mol`` into ``(cond_tokens, cond_token_mask)``."""
        batch = mol.batch
        batch_size = mol.num_graphs
        assert mol.c is not None
        feats = self.base_feats(mol.a, mol.c, mol.x)
        if extra_feat is not None:
            feats = torch.cat(
                [feats, extra_feat.to(dtype=feats.dtype)], dim=-1
            )
        tokens = self.token_proj(feats)
        cond_tokens, cond_token_mask = to_dense_batch(
            tokens,
            batch,
            batch_size=batch_size,
            max_num_nodes=max(1, mol.max_seqlen),
        )
        if mol.max_seqlen == 0:
            return (
                cond_tokens[:, :0],
                cond_token_mask[:, :0],
            )
        if self.pair_bias is not None:
            cond_tokens = self._apply_biased_self_attn(
                cond_tokens, cond_token_mask, mol, batch, batch_size
            )
        else:
            cond_tokens = self.apply_self_attn(cond_tokens, cond_token_mask)
        return cond_tokens, cond_token_mask

    def _apply_biased_self_attn(
        self,
        cond_tokens: torch.Tensor,
        cond_token_mask: torch.Tensor,
        mol: ChemBatch,
        batch: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        assert self.edge_embed is not None
        assert self.pair_bias is not None
        assert self.biased_blocks is not None
        assert mol.e is not None
        k_len = cond_tokens.shape[1]
        edge_index = mol.edge_index
        e_embed = self.edge_embed(mol.e)
        triu_edge_positions, _ = batched_triu_edge_layout(
            edge_index, batch, mol.num_nodes_per_graph
        )
        bias, atom_mask, _ = self.pair_bias(
            mol.x,
            (edge_index[0], edge_index[1]),
            e_embed,
            batch,
            batch_size,
            k_len,
            lengths=mol.num_nodes_per_graph,
            triu_edge_positions=triu_edge_positions,
        )
        bias = bias.masked_fill((~atom_mask)[:, None, :, None], 0.0)
        for block in self.biased_blocks:
            cond_tokens = block(cond_tokens, bias)
        return cond_tokens.masked_fill(~cond_token_mask.unsqueeze(-1), 0.0)

    def forward(self, mol: ChemBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode every atom of ``mol`` into dense context tokens."""
        return self.encode(mol)

    @staticmethod
    def freeze_pretrained_body() -> int:
        """Return 0 because context encoder carries no pretrained body."""
        return 0


class KeepEdgeCond(nn.Module):
    """Per-edge scaffold membership encoder producing ``edge_cond``."""

    def __init__(self, in_edge_nf: int) -> None:
        """Initialize 3-class scaffold-edge embedding."""
        super().__init__()
        self.embed = nn.Embedding(_N_EDGE_SCAFFOLD_TYPES, int(in_edge_nf))

    def forward(self, mols_t: ChemBatch) -> torch.Tensor | None:
        """Embed retained-atom edge classes; return None without keep_mask."""
        sc_mask = getattr(mols_t, "keep_mask", None)
        if sc_mask is None:
            return None
        sc_bool = sc_mask.bool()
        edge_index = mols_t.edge_index
        edge_types = (
            sc_bool[edge_index[0]].long() + sc_bool[edge_index[1]].long()
        ).clamp(max=_EDGE_SC_SC)
        out = self.embed(edge_types)
        return out * (edge_types > 0).unsqueeze(-1).to(out.dtype)


class KeepNodeCond(nn.Module):
    """Per-node scaffold membership encoder producing ``node_cond``."""

    def __init__(self, d_model: int) -> None:
        """Initialize binary scaffold-node embedding."""
        super().__init__()
        self.embed = nn.Embedding(2, int(d_model))

    def forward(self, mols_t: ChemBatch) -> torch.Tensor | None:
        """Embed kept atoms while leaving editable atoms unconditioned."""
        sc_mask = getattr(mols_t, "keep_mask", None)
        if sc_mask is None:
            return None
        keep = sc_mask.long()
        out = self.embed(keep)
        return out * keep.unsqueeze(-1).to(out.dtype)


class PocketContextEncoder(LightweightContextEncoder):
    """Protein atom encoder supporting empty context rows without NaNs."""

    def forward(self, pocket: ChemBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode fixed protein heavy atoms into dense tokens and mask."""
        assert pocket.c is not None
        tokens = self.token_proj(
            self.base_feats(pocket.a, pocket.c, pocket.x)
        )
        dense, mask = to_dense_batch(
            tokens,
            pocket.batch,
            batch_size=pocket.num_graphs,
            max_num_nodes=max(1, pocket.max_seqlen),
        )
        dense = dense + tokens.sum() * 0.0
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        dense = self.apply_self_attn(dense, safe_mask)
        return dense.masked_fill(~mask.unsqueeze(-1), 0.0), mask


def atom_count_delta(mols: ChemBatch) -> torch.Tensor:
    """Return ``target_n_atoms - current_n_atoms`` per graph."""
    target = getattr(mols, "target_n_atoms", None)
    if target is None:
        msg = "Atom-count conditioning requires target_n_atoms on ChemBatch"
        raise ValueError(msg)
    return target.view(-1) - mols.num_nodes_per_graph


class AtomCountDiTBackboneWithHeads(MorphDiTBackboneWithHeads):
    """Scalar MLP atom-count delta conditioning on plain DiTBackbone."""

    def __init__(
        self,
        *args: Any,
        delta_scale: float = 64.0,
        delta_hidden_dim: int = 128,
        **kwargs: Any,
    ) -> None:
        """Initialize scalar atom-count delta encoder."""
        super().__init__(*args, **kwargs)
        if not math.isfinite(delta_scale) or delta_scale <= 0:
            msg = "delta_scale must be finite and positive"
            raise ValueError(msg)
        self.delta_scale = float(delta_scale)
        cond_dim = int(kwargs["backbone_model_args"]["d_cond"])
        self.delta_embedding = nn.Sequential(
            nn.Linear(1, int(delta_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(delta_hidden_dim), cond_dim, bias=False),
        )
        nn.init.zeros_(self.delta_embedding[-1].weight)

    def embed_inputs(
        self, mols_t: ChemBatch, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Add delta embedding to intrinsic time/node-count conditioning."""
        atoms, edges, cond = super().embed_inputs(mols_t, t)
        delta = atom_count_delta(mols_t).to(cond.dtype).unsqueeze(-1)
        return atoms, edges, cond + self.delta_embedding(
            delta / self.delta_scale
        )

    def freeze_pretrained(self) -> int:
        """Keep ``delta_embedding`` and LoRA trainable."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        super().freeze_pretrained()
        self.delta_embedding.requires_grad_(True)
        return before - sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )


class FourierAtomCountDiTBackboneWithHeads(ConditionalDiTBackboneWithHeads):
    """Fourier signed atom-count delta conditioning through ``graph_cond``."""

    def __init__(
        self,
        *args: Any,
        delta_scale: float = 128.0,
        delta_hidden_dim: int = 256,
        delta_min_period: float = 512.0,
        delta_max_period: float = 4096.0,
        **kwargs: Any,
    ) -> None:
        """Initialize Fourier count-delta encoder and graph gate."""
        backbone_args = deepcopy(dict(kwargs["backbone_model_args"]))
        backbone_args["_target_"] = "ConditionalDiTBackbone"
        backbone_args["use_graph_cond"] = True
        kwargs["backbone_model_args"] = backbone_args
        super().__init__(*args, **kwargs)
        self.delta_embedding = ExtrapolatableCountEmbedding(
            embedding_dim=int(delta_hidden_dim),
            out_dim=int(backbone_args["d_model"]),
            min_period=float(delta_min_period),
            max_period=float(delta_max_period),
            max_count=float(delta_scale),
        )

    def forward(  # type: ignore[override]
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        max_seqlen: int | None = None,
    ) -> dict[str, Any]:
        """Recompute signed count delta and supply ``graph_cond``."""
        return super().forward(
            mols_t,
            t,
            max_seqlen=max_seqlen,
            graph_cond=self.delta_embedding(atom_count_delta(mols_t)),
        )

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any
    ) -> None:
        legacy_gate = prefix + "graph_gate"
        if legacy_gate in state_dict:
            backbone_prefix = prefix + "backbone."
            legacy_bb = not any(
                k.startswith(backbone_prefix + "dit.") for k in state_dict
            )
            for key in list(state_dict):
                if key == legacy_gate:
                    dest = backbone_prefix + "graph_gate"
                elif legacy_bb and key.startswith(backbone_prefix):
                    dest = (
                        backbone_prefix
                        + "dit."
                        + key[len(backbone_prefix) :]
                    )
                else:
                    continue
                state_dict[dest] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def freeze_pretrained(self) -> int:
        """Keep Fourier count projection and graph gate trainable."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        super().freeze_pretrained()
        self.delta_embedding.requires_grad_(True)
        return before - sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )


class LogPDiTBackboneWithHeads(ConditionalDiTBackboneWithHeads):
    """Absolute Crippen logP conditioning through zero-gated ``graph_cond``."""

    def __init__(
        self,
        *args: Any,
        logp_hidden_dim: int = 256,
        **kwargs: Any,
    ) -> None:
        """Initialize scalar logP MLP encoder and graph gate."""
        backbone_args = deepcopy(dict(kwargs["backbone_model_args"]))
        backbone_args["_target_"] = "ConditionalDiTBackbone"
        backbone_args["use_graph_cond"] = True
        kwargs["backbone_model_args"] = backbone_args
        super().__init__(*args, **kwargs)
        self.logp_embedding = nn.Sequential(
            nn.Linear(1, int(logp_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(logp_hidden_dim), int(backbone_args["d_model"])),
        )

    def forward(  # type: ignore[override]
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        max_seqlen: int | None = None,
    ) -> dict[str, Any]:
        """Embed ``mols_t.target_logp`` into ``graph_cond``."""
        requested = getattr(mols_t, "target_logp", None)
        if requested is None:
            msg = "LogP conditioning requires target_logp on ChemBatch"
            raise ValueError(msg)
        return super().forward(
            mols_t,
            t,
            max_seqlen=max_seqlen,
            graph_cond=self.logp_embedding(requested.float().view(-1, 1)),
        )

    def freeze_pretrained(self) -> int:
        """Keep ``logp_embedding`` and graph gate trainable."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        super().freeze_pretrained()
        self.logp_embedding.requires_grad_(True)
        return before - sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )


class ScaffoldConditionalDiTBackboneWithHeads(
    ConditioningDiTBackboneWithHeads
):
    """Scaffold-conditioned DiT with node/edge keep streams + cross-attn."""

    def __init__(
        self,
        *args: Any,
        xattn_encoder_args: Mapping[str, Any] | None = None,
        use_distance_bias: bool = True,
        dist_bias_init_gamma: float = 1.0,
        **kwargs: Any,
    ) -> None:
        """Initialize scaffold node/edge encoders and optional xattn."""
        super().__init__(*args, **kwargs)
        bb = self.backbone
        self.node_cond_encoder = (
            KeepNodeCond(bb.d_model) if bb.use_node_cond else None
        )
        self.edge_cond_encoder = (
            KeepEdgeCond(bb.in_edge_nf) if bb.use_edge_cond else None
        )
        if bb.use_cross_attn:
            if xattn_encoder_args is None:
                msg = "xattn_encoder_args required when use_cross_attn=True"
                raise ValueError(msg)
            self.xattn_encoder: LightweightContextEncoder | None = (
                LightweightContextEncoder(**_clean_kwargs(xattn_encoder_args))
            )
            self.dist_bias = (
                DistanceAttnBias(dist_bias_init_gamma)
                if use_distance_bias
                else None
            )
        else:
            self.xattn_encoder = None
            self.dist_bias = None

    def freeze_pretrained(self) -> int:
        """Freeze clean lane while leaving scaffold encoders trainable."""
        frozen = super().freeze_pretrained()
        if self.xattn_encoder is not None:
            frozen += self.xattn_encoder.freeze_pretrained_body()
        return frozen

    def _encode_scaffold_cross_attn(
        self, mols_t: ChemBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self.xattn_encoder is not None
        scaffold = filter_nodes(mols_t, mols_t.keep_mask.bool())
        assert isinstance(scaffold, ChemBatch)
        cond_tokens, cond_token_mask = self.xattn_encoder(scaffold)
        cond_token_attn_bias = None
        if self.dist_bias is not None and cond_tokens.shape[1] > 0:
            cond_token_attn_bias = build_distance_attn_bias(
                self.dist_bias,
                mols_t.x,
                mols_t.batch,
                int(mols_t.max_seqlen),
                scaffold.x,
                scaffold.batch,
                cond_tokens.shape[1],
                cond_tokens.shape[0],
            )
        return cond_tokens, cond_token_mask, cond_token_attn_bias

    def _build_conditioning(
        self, mols_t: ChemBatch, cond: CondPorts, force_uncond: bool
    ) -> CondPorts:
        if getattr(mols_t, "keep_mask", None) is not None:
            if (
                cond["node_cond"] is None
                and self.node_cond_encoder is not None
            ):
                cond["node_cond"] = self.node_cond_encoder(mols_t)
            if (
                cond["edge_cond"] is None
                and self.edge_cond_encoder is not None
            ):
                cond["edge_cond"] = self.edge_cond_encoder(mols_t)
            if (
                not force_uncond
                and self.xattn_encoder is not None
                and cond["cond_tokens"] is None
            ):
                tokens, mask, sc_bias = self._encode_scaffold_cross_attn(
                    mols_t
                )
                cond["cond_tokens"] = tokens
                cond["cond_token_mask"] = mask
                if cond["cond_token_attn_bias"] is None:
                    cond["cond_token_attn_bias"] = sc_bias
        return cond


class PocketConditionalDiTBackboneWithHeads(ConditioningDiTBackboneWithHeads):
    """Pocket-conditioned DiT attending to ``mols_t.contexts['pocket']``."""

    def __init__(
        self,
        *args: Any,
        encoder_args: Mapping[str, Any],
        use_distance_bias: bool = True,
        dist_bias_init_gamma: float = 1.0,
        **kwargs: Any,
    ) -> None:
        """Initialize ``PocketContextEncoder`` and 3D distance bias."""
        super().__init__(*args, **kwargs)
        self.encoder = PocketContextEncoder(**_clean_kwargs(encoder_args))
        self.dist_bias = (
            DistanceAttnBias(dist_bias_init_gamma)
            if use_distance_bias
            else None
        )

    def _encode_pocket(
        self, mols_t: ChemBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        pocket = mols_t.contexts["pocket"]
        tokens, mask = self.encoder(pocket)
        bias = None
        if self.dist_bias is not None and tokens.shape[1] > 0:
            bias = build_distance_attn_bias(
                self.dist_bias,
                mols_t.x,
                mols_t.batch,
                int(mols_t.max_seqlen),
                pocket.x,
                pocket.batch,
                tokens.shape[1],
                tokens.shape[0],
            )
        return tokens, mask, bias

    def _build_conditioning(
        self, mols_t: ChemBatch, cond: CondPorts, force_uncond: bool
    ) -> CondPorts:
        if (
            not force_uncond
            and "pocket" in mols_t.contexts
            and cond["cond_tokens"] is None
        ):
            tokens, mask, bias = self._encode_pocket(mols_t)
            cond["cond_tokens"] = tokens
            if cond["cond_token_mask"] is None:
                cond["cond_token_mask"] = mask
            if cond["cond_token_attn_bias"] is None:
                cond["cond_token_attn_bias"] = bias
        return cond


class ScaffoldPocketConditionalDiTBackboneWithHeads(
    PocketConditionalDiTBackboneWithHeads
):
    """Joint scaffold + pocket conditional DiT (DiffDec mode)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize pocket cross-attn plus scaffold keep encoders."""
        super().__init__(*args, **kwargs)
        bb = self.backbone
        self.node_cond_encoder = (
            KeepNodeCond(bb.d_model) if bb.use_node_cond else None
        )
        self.edge_cond_encoder = (
            KeepEdgeCond(bb.in_edge_nf) if bb.use_edge_cond else None
        )

    def _build_conditioning(
        self, mols_t: ChemBatch, cond: CondPorts, force_uncond: bool
    ) -> CondPorts:
        if getattr(mols_t, "keep_mask", None) is not None:
            if (
                cond["node_cond"] is None
                and self.node_cond_encoder is not None
            ):
                cond["node_cond"] = self.node_cond_encoder(mols_t)
            if (
                cond["edge_cond"] is None
                and self.edge_cond_encoder is not None
            ):
                cond["edge_cond"] = self.edge_cond_encoder(mols_t)
        return super()._build_conditioning(mols_t, cond, force_uncond)


def _ensure_morph_unpickle_shim() -> None:
    """Shim ``morph.dataset.core.vocab`` for raw checkpoint unpickling."""
    if "morph.dataset.core.vocab" in sys.modules:
        return
    morph_pkg = sys.modules.setdefault("morph", types.ModuleType("morph"))
    ds_pkg = sys.modules.setdefault(
        "morph.dataset", types.ModuleType("morph.dataset")
    )
    core_pkg = sys.modules.setdefault(
        "morph.dataset.core", types.ModuleType("morph.dataset.core")
    )
    vocab_mod = types.ModuleType("morph.dataset.core.vocab")
    vocab_mod.Vocab = Vocab  # type: ignore[attr-defined]
    vocab_mod.Distributions = Distributions  # type: ignore[attr-defined]
    morph_pkg.dataset = ds_pkg  # type: ignore[attr-defined]
    ds_pkg.core = core_pkg  # type: ignore[attr-defined]
    core_pkg.vocab = vocab_mod  # type: ignore[attr-defined]
    sys.modules["morph.dataset.core.vocab"] = vocab_mod


def load_pretrained_into_morph_model(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    prefer_ema: bool = True,
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """Load a raw Morph or MolCraft checkpoint into ``model``."""
    path = Path(ckpt_path)
    if not path.exists():
        msg = f"Pretrained checkpoint not found: {path}"
        raise FileNotFoundError(msg)

    _ensure_morph_unpickle_shim()
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    if prefer_ema and "ema_state_dict" in raw and isinstance(
        raw["ema_state_dict"], dict
    ):
        ema_sd = raw["ema_state_dict"]
        if any(k.startswith("model.") for k in ema_sd):
            sd = ema_sd

    prefixes = (
        ("model_ema.", "model.") if prefer_ema else ("model.", "model_ema.")
    )
    stripped: dict[str, torch.Tensor] = {}
    for prefix in prefixes:
        matches = {k: v for k, v in sd.items() if k.startswith(prefix)}
        if matches:
            for k, v in matches.items():
                clean = k[len(prefix) :].replace("._orig_mod.", ".")
                clean = clean.removeprefix("_orig_mod.")
                stripped[clean] = v
            break
    if not stripped:
        stripped = {
            k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
            for k, v in sd.items()
            if isinstance(v, torch.Tensor)
        }

    dest_is_cond = any(
        name.startswith("backbone.dit.")
        for name, _ in model.named_parameters()
    )
    src_is_cond = any(k.startswith("backbone.dit.") for k in stripped)
    if dest_is_cond and not src_is_cond:
        pattern = re.compile(r"^backbone\.(?!dit\.)(.+)")
        retargeted: dict[str, torch.Tensor] = {}
        for k, v in stripped.items():
            m = pattern.match(k)
            retargeted[f"backbone.dit.{m.group(1)}" if m else k] = v
        stripped = retargeted

    res = model.load_state_dict(stripped, strict=strict)
    return list(res.missing_keys), list(res.unexpected_keys)


def build_morph_backbone_with_heads(
    *,
    conditioning_mode: str,
    n_atom_types: int,
    n_edge_types: int,
    n_charge_types: int,
    d_model: int = 512,
    out_node_nf: int = 256,
    out_edge_nf: int = 256,
    num_layers: int = 8,
    nhead: int = 16,
    mlp_ratio: float = 4.0,
    edge_pair_dim: int = 256,
    pair_bias_hidden_dim: int = 32,
    qk_norm: bool = True,
    atom_embed_dim: int = 64,
    atom_out_dim: int = 128,
    edge_embed_dim: int = 64,
    edge_out_dim: int = 128,
    time_embed_dim: int = 128,
    count_embed_dim: int = 64,
    count_out_dim: int = 128,
    count_min_period: float = 128.0,
    count_max_period: float = 1024.0,
    count_max_count: float = 96.0,
    num_rbf: int = 128,
    rbf_dmax: float = 3.5,
    rbf_out_dim: int = 64,
    head_adapter_dim: int = 256,
    head_independent_adapters: bool = True,
    head_output_init_std: float = 1e-3,
    incident_bond_embedding: bool = False,
    lora_enabled: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.0,
    lora_freeze_base: bool = True,
    ctx_dim: int = 128,
    cross_attn_mlp_ratio: float | None = None,
    use_cross_attn: bool = True,
    use_distance_bias: bool = True,
    dist_bias_init_gamma: float = 1.0,
    pocket_num_atom_types: int = 4,
    pocket_num_charges: int = 1,
    pocket_attn_layers: int = 2,
    scaffold_attn_layers: int = 4,
) -> MorphDiTBackboneWithHeads:
    """Build unconditional or conditional Morph DiT model from flat kwargs."""
    atom_emb_args = {
        "num_embeddings": n_atom_types,
        "embedding_dim": atom_embed_dim,
        "out_dim": atom_out_dim,
    }
    edge_emb_args = {
        "num_embeddings": n_edge_types,
        "embedding_dim": edge_embed_dim,
        "out_dim": edge_out_dim,
    }
    time_emb_args = {
        "embedding_dim": time_embed_dim,
        "out_dim": time_embed_dim,
    }
    count_emb_args = {
        "embedding_dim": count_embed_dim,
        "out_dim": count_out_dim,
        "min_period": count_min_period,
        "max_period": count_max_period,
        "max_count": count_max_count,
    }
    rbf_args = {
        "num_rbf": num_rbf,
        "rbf_dmax": rbf_dmax,
        "out_dim": rbf_out_dim,
        "dropout": 0.0,
        "trainable": False,
    }
    lora_cfg = {
        "enabled": lora_enabled,
        "rank": lora_rank,
        "alpha": lora_alpha,
        "dropout": lora_dropout,
        "targets": list(DiTBackbone.LORA_TARGETS),
        "freeze_base": lora_freeze_base,
    }
    backbone_args: dict[str, Any] = {
        "d_input": atom_out_dim,
        "d_cond": time_embed_dim + count_out_dim,
        "d_model": d_model,
        "out_node_nf": out_node_nf,
        "out_edge_nf": out_edge_nf,
        "num_layers": num_layers,
        "nhead": nhead,
        "mlp_ratio": mlp_ratio,
        "in_edge_nf": edge_out_dim,
        "edge_pair_dim": edge_pair_dim,
        "pair_bias_hidden_dim": pair_bias_hidden_dim,
        "qk_norm": qk_norm,
        "coordinate_output_init_std": 0.0,
        "center_coordinate_output": True,
        "num_atom_types": n_atom_types,
        "lora": lora_cfg,
        "rbf_embedding_args": rbf_args,
    }
    heads_args = {
        "output_init_std": head_output_init_std,
        "independent_adapters": head_independent_adapters,
        "heads_configs": {
            "graph_aggregation": "mean",
            "node_heads": {
                "atom_type_head": {
                    "input_dim": out_node_nf,
                    "output_dim": n_atom_types,
                    "adapter_dim": head_adapter_dim,
                    "group": "state",
                },
                "charge_head": {
                    "input_dim": out_node_nf,
                    "output_dim": n_charge_types,
                    "adapter_dim": head_adapter_dim,
                    "group": "state",
                },
                "ins_rate_head": {
                    "input_dim": out_node_nf,
                    "output_dim": 1,
                    "adapter_dim": head_adapter_dim,
                    "group": "edit",
                    "initial_rate": math.log(2.0),
                },
                "do_del_head": {
                    "input_dim": out_node_nf,
                    "output_dim": 1,
                    "adapter_dim": head_adapter_dim,
                    "group": "edit",
                    "initial_probability": 0.5,
                },
                "do_sub_a_head": {
                    "input_dim": out_node_nf,
                    "output_dim": 1,
                    "adapter_dim": head_adapter_dim,
                    "group": "edit",
                    "initial_probability": 0.5,
                },
            },
            "edge_heads": {
                "edge_type_head": {
                    "input_dim": out_edge_nf,
                    "output_dim": n_edge_types,
                    "adapter_dim": head_adapter_dim,
                    "group": "state",
                },
                "do_sub_e_head": {
                    "input_dim": out_edge_nf,
                    "output_dim": 1,
                    "adapter_dim": head_adapter_dim,
                    "group": "state",
                    "initial_probability": 0.5,
                },
            },
        },
    }
    insertion_head_args = {
        "hidden_dim": out_node_nf,
        "readout_dim": head_adapter_dim,
        "output_init_std": head_output_init_std,
        "independent_adapters": head_independent_adapters,
        "N_a": n_atom_types,
        "N_c": n_charge_types,
    }
    ins_edge_head_args = {
        "hidden_dim": out_node_nf,
        "readout_dim": head_adapter_dim,
        "output_init_std": head_output_init_std,
        "n_edge_types": n_edge_types,
        "n_atom_types": n_atom_types,
        "n_charge_types": n_charge_types,
        "rbf_embedding_args": rbf_args,
    }
    common = {
        "atom_type_embedding_args": atom_emb_args,
        "edge_type_embedding_args": edge_emb_args,
        "time_embedding_args": time_emb_args,
        "node_count_embedding_args": count_emb_args,
        "heads_args": heads_args,
        "insertion_head_args": insertion_head_args,
        "ins_edge_head_args": ins_edge_head_args,
        "incident_bond_embedding": incident_bond_embedding,
    }

    mode = conditioning_mode.lower()
    if mode in {"none", "unconditional"}:
        return MorphDiTBackboneWithHeads(
            backbone_model_args=backbone_args, **common
        )
    if mode in {"atom_count", "fourier_atom_count"}:
        return FourierAtomCountDiTBackboneWithHeads(
            backbone_model_args=backbone_args, **common
        )
    if mode == "scalar_atom_count":
        return AtomCountDiTBackboneWithHeads(
            backbone_model_args=backbone_args, **common
        )
    if mode == "logp":
        return LogPDiTBackboneWithHeads(
            backbone_model_args=backbone_args, **common
        )
    if mode == "scaffold":
        cond_bb = {
            **backbone_args,
            "_target_": "ConditionalDiTBackbone",
            "ctx_dim": ctx_dim,
            "use_cross_attn": use_cross_attn,
            "use_node_cond": True,
            "use_edge_cond": True,
            "cross_attn_mlp_ratio": cross_attn_mlp_ratio,
        }
        xattn_args = {
            "num_atom_types": n_atom_types,
            "num_charges": n_charge_types,
            "ctx_dim": ctx_dim,
            "num_attn_layers": scaffold_attn_layers,
            "nhead": 8,
            "use_pair_bias": True,
            "num_edge_types": n_edge_types,
        }
        return ScaffoldConditionalDiTBackboneWithHeads(
            backbone_model_args=cond_bb,
            xattn_encoder_args=xattn_args if use_cross_attn else None,
            use_distance_bias=use_distance_bias,
            dist_bias_init_gamma=dist_bias_init_gamma,
            **common,
        )
    if mode == "pocket":
        cond_bb = {
            **backbone_args,
            "_target_": "ConditionalDiTBackbone",
            "ctx_dim": ctx_dim,
            "use_cross_attn": True,
            "use_node_cond": False,
            "use_edge_cond": False,
            "cross_attn_mlp_ratio": cross_attn_mlp_ratio,
        }
        enc_args = {
            "num_atom_types": pocket_num_atom_types,
            "num_charges": pocket_num_charges,
            "ctx_dim": ctx_dim,
            "num_attn_layers": pocket_attn_layers,
            "nhead": 8,
            "use_pair_bias": False,
        }
        return PocketConditionalDiTBackboneWithHeads(
            backbone_model_args=cond_bb,
            encoder_args=enc_args,
            use_distance_bias=use_distance_bias,
            dist_bias_init_gamma=dist_bias_init_gamma,
            **common,
        )
    if mode in {"scaffold_pocket", "diffdec"}:
        cond_bb = {
            **backbone_args,
            "_target_": "ConditionalDiTBackbone",
            "ctx_dim": ctx_dim,
            "use_cross_attn": True,
            "use_node_cond": True,
            "use_edge_cond": True,
            "cross_attn_mlp_ratio": cross_attn_mlp_ratio,
        }
        enc_args = {
            "num_atom_types": pocket_num_atom_types,
            "num_charges": pocket_num_charges,
            "ctx_dim": ctx_dim,
            "num_attn_layers": pocket_attn_layers,
            "nhead": 8,
            "use_pair_bias": False,
        }
        return ScaffoldPocketConditionalDiTBackboneWithHeads(
            backbone_model_args=cond_bb,
            encoder_args=enc_args,
            use_distance_bias=use_distance_bias,
            dist_bias_init_gamma=dist_bias_init_gamma,
            **common,
        )
    msg = f"Unknown Morph conditioning_mode: {conditioning_mode!r}"
    raise ValueError(msg)
