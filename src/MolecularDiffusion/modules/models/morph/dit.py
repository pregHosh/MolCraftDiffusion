"""Molecular Diffusion Transformer (DiT) backbone and wrapper for Morph."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import scatter

from MolecularDiffusion.modules.layers.lora import LoRALinear, merge_lora
from MolecularDiffusion.modules.models.morph.heads import (
    GMMInsertionHead,
    InsertionEdgeHead,
    InsertionEdgePredictorMixin,
    MultiHeadModule,
    UnimodalInsertionHead,
    _build_rbf_embedding,
)
from MolecularDiffusion.modules.models.morph.layers import (
    Embedding,
    ExtrapolatableCountEmbedding,
    PairBias,
    TimeEmbedding,
    compute_dense_index,
    packed_self_attention,
)
from MolecularDiffusion.modules.models.morph.vocab import (
    batched_triu_edge_layout,
)

if TYPE_CHECKING:
    from MolecularDiffusion.modules.models.morph.vocab import (
        ChemBatch,
        Distributions,
    )


def _clean_kwargs(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in dict(cfg).items() if not k.startswith("_")}


def modulate(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    batch_idx: torch.Tensor,
) -> torch.Tensor:
    """Apply graph-level adaptive modulation to packed node features."""
    return x * (1.0 + scale[batch_idx]) + shift[batch_idx]


class FinalLayer(nn.Module):
    """Final adaLN-conditioned projection in packed node layout."""

    def __init__(self, hidden_dim: int, out_dim: int) -> None:
        """Initialize non-affine LayerNorm, projection, and adaLN."""
        super().__init__()
        self.norm_final = nn.LayerNorm(
            hidden_dim, elementwise_affine=False, eps=1e-6
        )
        self.linear = nn.Linear(hidden_dim, out_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim)
        )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, batch_idx: torch.Tensor
    ) -> torch.Tensor:
        """Modulate normalized node features with graph conditioning ``c``."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        normed = modulate(self.norm_final(x), shift, scale, batch_idx)
        return self.linear(normed)


def _swiglu_width(hidden_dim: int, mlp_ratio: float, multiple_of: int) -> int:
    """Compute equal-budget SwiGLU hidden width rounded to ``multiple_of``."""
    target = 2.0 * hidden_dim * mlp_ratio / 3.0
    return max(multiple_of, round(target / multiple_of) * multiple_of)


class SwiGLU(nn.Module):
    """Fused SwiGLU feed-forward network."""

    def __init__(self, in_features: int, hidden_features: int) -> None:
        """Initialize gate/value and output projections."""
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.gate_value = nn.Linear(self.in_features, 2 * self.hidden_features)
        self.out_proj = nn.Linear(self.hidden_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SiLU-gated feed-forward projection."""
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.out_proj(F.silu(gate) * value)


class DiTBlock(nn.Module):
    """adaLN-Zero transformer block with QK RMSNorm and SwiGLU FFN."""

    geometry_scale: nn.Parameter

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        ffn_hidden_dim: int | None = None,
        ffn_multiple_of: int = 64,
        qk_norm: bool = True,
    ) -> None:
        """Initialize attention, QK norm, SwiGLU, and adaLN-Zero layers."""
        super().__init__()
        if hidden_dim % num_heads != 0:
            msg = (
                f"hidden_dim ({hidden_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
            raise ValueError(msg)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads

        self.norm1 = nn.LayerNorm(
            self.hidden_dim, elementwise_affine=False, eps=1e-6
        )
        self.qkv = nn.Linear(self.hidden_dim, 3 * self.hidden_dim)
        self.q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.norm2 = nn.LayerNorm(
            self.hidden_dim, elementwise_affine=False, eps=1e-6
        )
        if ffn_hidden_dim is None:
            ffn_hidden_dim = _swiglu_width(
                self.hidden_dim, float(mlp_ratio), int(ffn_multiple_of)
            )
        self.mlp = SwiGLU(self.hidden_dim, int(ffn_hidden_dim))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(self.hidden_dim, 6 * self.hidden_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        pair_bias: torch.Tensor | None = None,
        atom_mask: torch.Tensor | None = None,
        dense_slot: torch.Tensor | None = None,
        *,
        normalized_attention_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply conditioned packed self-attention and gated SwiGLU update."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        x_norm = (
            self.norm1(x)
            if normalized_attention_input is None
            else normalized_attention_input
        )
        x_mod = modulate(x_norm, shift_msa, scale_msa, batch_idx)
        qkv = self.qkv(x_mod).view(-1, 3, self.num_heads, self.head_dim)
        attn_out = packed_self_attention(
            qkv,
            cu_seqlens,
            max_seqlen,
            batch_idx,
            pair_bias=pair_bias,
            atom_mask=atom_mask,
            dense_slot=dense_slot,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
        )
        attn_out = self.proj(attn_out.reshape(-1, self.hidden_dim))
        x = x + gate_msa[batch_idx] * attn_out
        return x + gate_mlp[batch_idx] * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp, batch_idx)
        )


class SymmetricEdgeDecoder(nn.Module):
    """Decode undirected edges from DeepSets-style symmetric pair features."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        distance_dim: int,
        output_dim: int,
        pair_dim: int,
    ) -> None:
        """Initialize node projection and symmetric pair decoder MLP."""
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.Linear(node_dim, pair_dim),
            nn.SiLU(),
        )
        input_dim = 2 * pair_dim + edge_dim + distance_dim
        self.output = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        edge_embed: torch.Tensor,
        distance_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Decode symmetric edge features on upper-triangular edges."""
        rows, cols = edge_index
        p = self.node_proj(h)
        p_i, p_j = p[rows], p[cols]
        scale = math.sqrt(0.5)
        pair_sum = scale * (p_i + p_j)
        pair_diff = scale * (p_i - p_j).abs()
        return self.output(
            torch.cat(
                [pair_sum, pair_diff, edge_embed, distance_embed], dim=-1
            )
        )


class ResidualCoordinateReadout(nn.Module):
    """Predict residual clean coordinates and center per graph."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_init_std: float = 0.0,
        center_output: bool = True,
    ) -> None:
        """Initialize RMSNorm, hidden SiLU projection, and output head."""
        super().__init__()
        self.center_output = bool(center_output)
        self.norm = nn.RMSNorm(input_dim, eps=1e-6)
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 3)
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        if output_init_std == 0:
            nn.init.zeros_(self.output.weight)
        else:
            nn.init.normal_(
                self.output.weight, mean=0.0, std=float(output_init_std)
            )
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        h: torch.Tensor,
        x_t: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """Predict clean coordinates with optional per-graph centering."""
        delta = self.output(F.silu(self.hidden(self.norm(h))))
        x_1 = x_t + delta
        if not self.center_output or x_1.numel() == 0:
            return x_1
        if num_graphs == 1:
            return x_1 - x_1.mean(dim=0, keepdim=True)
        center = scatter(x_1, batch, dim=0, dim_size=num_graphs, reduce="mean")
        return x_1 - center[batch]


class DiTBackbone(nn.Module):
    """Scalar DiT trunk with per-layer/head geometry scaling and LoRA."""

    LORA_TARGETS = ("qkv", "proj", "mlp.gate_value", "mlp.out_proj")

    def __init__(
        self,
        d_input: int,
        d_cond: int,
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
        lora: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize Morph DiT backbone."""
        super().__init__()
        self.d_model = int(d_model)
        self.out_node_nf = int(out_node_nf)
        self.out_edge_nf = (
            self.out_node_nf if out_edge_nf is None else int(out_edge_nf)
        )
        if pair_bias_mode is None:
            pair_bias_mode = (
                "scale" if pair_bias_all_layers is None else "shared"
            )
        self.pair_bias_all_layers = (
            True
            if pair_bias_all_layers is None
            else bool(pair_bias_all_layers)
        )
        self.pair_bias_mode = str(pair_bias_mode)

        self.input_proj = nn.Sequential(
            nn.Linear(int(d_input), self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.pos_embedding = nn.Sequential(
            nn.Linear(3, self.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(int(d_cond), self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    self.d_model,
                    int(nhead),
                    mlp_ratio=float(mlp_ratio),
                    ffn_hidden_dim=ffn_hidden_dim,
                    ffn_multiple_of=int(ffn_multiple_of),
                    qk_norm=bool(qk_norm),
                )
                for _ in range(int(num_layers))
            ]
        )
        self.final_layer = FinalLayer(self.d_model, self.d_model)
        self.node_out: nn.Module = (
            nn.Identity()
            if self.out_node_nf == self.d_model
            else nn.Sequential(
                nn.Linear(self.d_model, self.out_node_nf),
                nn.SiLU(),
                nn.Linear(self.out_node_nf, self.out_node_nf),
            )
        )
        self.rbf_embedding = _build_rbf_embedding(rbf_embedding_args)
        self._rbf_has_dropout = any(
            isinstance(module, nn.Dropout) and module.p > 0
            for module in self.rbf_embedding.modules()
        )
        rbf_out_dim = self.rbf_embedding.out_dim
        self.pair_bias = PairBias(
            rbf_embedding=self.rbf_embedding,
            rbf_out_dim=rbf_out_dim,
            edge_nf=int(in_edge_nf),
            num_heads=int(nhead),
            hidden_dim=int(pair_bias_hidden_dim),
            num_atom_types=num_atom_types,
        )
        resolved_pair_dim = (
            min(self.out_node_nf, 256)
            if edge_pair_dim is None
            else int(edge_pair_dim)
        )
        self.edge_output = SymmetricEdgeDecoder(
            node_dim=self.out_node_nf,
            edge_dim=int(in_edge_nf),
            distance_dim=rbf_out_dim,
            output_dim=self.out_edge_nf,
            pair_dim=resolved_pair_dim,
        )

        self._initialize_weights()
        nn.init.xavier_uniform_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        self.pos_out = ResidualCoordinateReadout(
            input_dim=self.out_node_nf,
            hidden_dim=self.d_model,
            output_init_std=float(coordinate_output_init_std),
            center_output=bool(center_coordinate_output),
        )
        if self.pair_bias_mode == "scale":
            for block in self.blocks:
                assert isinstance(block, DiTBlock)
                block.geometry_scale = nn.Parameter(torch.ones(int(nhead)))
        if lora is not None and bool(lora.get("enabled", False)):
            rank = int(lora.get("rank", 8))
            self.enable_lora(
                rank=rank,
                alpha=float(lora.get("alpha", rank)),
                dropout=float(lora.get("dropout", 0.0)),
                targets=tuple(lora.get("targets", self.LORA_TARGETS)),
                freeze_base=bool(lora.get("freeze_base", True)),
            )

    def _initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_basic_init)
        for block in self.blocks:
            assert isinstance(block, DiTBlock)
            last_lin = block.adaLN_modulation[-1]
            assert isinstance(last_lin, nn.Linear)
            nn.init.zeros_(last_lin.weight)
            nn.init.zeros_(last_lin.bias)

        final_mod = self.final_layer.adaLN_modulation[-1]
        assert isinstance(final_mod, nn.Linear)
        nn.init.zeros_(final_mod.weight)
        nn.init.zeros_(final_mod.bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        nn.init.xavier_uniform_(self.pair_bias.down_proj.weight)

    def pair_bias_for_layer(
        self, pair_bias: torch.Tensor, index: int
    ) -> torch.Tensor | None:
        """Return scaled or shared pair bias for block ``index``."""
        if not self.pair_bias_all_layers and index > 0:
            return None
        block = self.blocks[index]
        assert isinstance(block, DiTBlock)
        if self.pair_bias_mode == "scale":
            valid = torch.isfinite(pair_bias)
            scaled = pair_bias.masked_fill(
                ~valid, 0.0
            ) * block.geometry_scale.to(pair_bias.dtype).view(1, -1, 1, 1)
            return scaled.masked_fill(~valid, -torch.inf)
        return pair_bias

    def enable_lora(
        self,
        *,
        rank: int = 8,
        alpha: float | None = None,
        dropout: float = 0.0,
        targets: tuple[str, ...] | list[str] = LORA_TARGETS,
        freeze_base: bool = True,
    ) -> int:
        """Replace target Linears in every DiTBlock with ``LoRALinear``."""
        if self.has_lora:
            msg = "LoRA is already enabled on this DiT backbone"
            raise RuntimeError(msg)
        resolved_alpha = float(rank if alpha is None else alpha)
        if freeze_base:
            self.requires_grad_(False)

        for block in self.blocks:
            assert isinstance(block, DiTBlock)
            modules = {
                "qkv": (block, "qkv"),
                "proj": (block, "proj"),
                "mlp.gate_value": (block.mlp, "gate_value"),
                "mlp.out_proj": (block.mlp, "out_proj"),
            }
            for target in targets:
                parent, name = modules[target]
                linear = getattr(parent, name)
                assert isinstance(linear, nn.Linear)
                lora_mod = LoRALinear.from_linear(
                    linear,
                    r=int(rank),
                    lora_alpha=resolved_alpha,
                    lora_dropout=float(dropout),
                )
                if freeze_base:
                    lora_mod.weight.requires_grad_(False)
                    if lora_mod.bias is not None:
                        lora_mod.bias.requires_grad_(False)
                setattr(parent, name, lora_mod)
        return self.set_lora_trainable(True)

    @property
    def has_lora(self) -> bool:
        """Return whether any ``LoRALinear`` adapters are installed."""
        return any(isinstance(m, LoRALinear) for m in self.modules())

    def set_lora_trainable(self, trainable: bool = True) -> int:
        """Toggle ``requires_grad`` on all LoRA low-rank matrices."""
        total = 0
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad_(trainable)
                module.lora_B.requires_grad_(trainable)
                total += module.lora_A.numel() + module.lora_B.numel()
        return total

    def merge_lora_(self) -> DiTBackbone:
        """Merge all LoRA adapters into base weights in place."""
        merge_lora(self)
        return self

    def unmerge_lora_(self) -> DiTBackbone:
        """Unmerge all LoRA adapters back into separate adapter deltas."""
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.unmerge()
        return self

    def train(self, mode: bool = True) -> DiTBackbone:
        """Set training mode, unmerging any merged LoRA adapters first."""
        if mode:
            self.unmerge_lora_()
        return super().train(mode)

    def encode(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        batch: torch.Tensor,
        node_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project packed node features and graph conditioning."""
        batch_size = cond.shape[0]
        h = self.input_proj(a_embed) + self.pos_embedding(x)
        c = self.cond_proj(cond)
        if node_counts is None:
            node_counts = torch.bincount(batch, minlength=batch_size)
        cu_seqlens = F.pad(node_counts.cumsum(dim=0), (1, 0)).to(torch.int32)
        return h, cu_seqlens, c

    def decode(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        x: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        e_embed: torch.Tensor,
        distance_embed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project final node latents, clean positions, and symmetric edges."""
        h = self.node_out(self.final_layer(h, c, batch_idx))
        if self.training and self._rbf_has_dropout:
            rows, cols = edge_index
            distance_embed = self.rbf_embedding(
                (x[rows] - x[cols]).norm(dim=1)
            )
        e_out = self.edge_output(h, edge_index, e_embed, distance_embed)
        return h, self.pos_out(h, x, batch_idx, c.shape[0]), e_out

    def forward(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        e_embed: torch.Tensor,
        batch: torch.Tensor,
        max_seqlen: int,
        atom_types: torch.Tensor | None = None,
        node_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run packed DiT trunk returning ``(h, x_out, e_triu, full_map)``."""
        if node_counts is None:
            node_counts = torch.bincount(batch, minlength=cond.shape[0])
        h, cu_seqlens, c = self.encode(a_embed, x, cond, batch, node_counts)
        batch_size = cond.shape[0]
        triu_edge_positions, full_to_triu = batched_triu_edge_layout(
            edge_index, batch, node_counts
        )
        dense_slot = compute_dense_index(
            batch, batch_size, max_seqlen, node_counts
        )
        pair_bias, atom_mask, distance_embed = self.pair_bias(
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

        for idx, block in enumerate(self.blocks):
            h = block(
                h,
                c,
                batch,
                cu_seqlens,
                max_seqlen,
                pair_bias=self.pair_bias_for_layer(pair_bias, idx),
                atom_mask=atom_mask,
                dense_slot=dense_slot,
            )

        triu_edge_index = (
            edge_index[0][triu_edge_positions],
            edge_index[1][triu_edge_positions],
        )
        h_out, x_out, e_out = self.decode(
            h,
            c,
            batch,
            x,
            triu_edge_index,
            e_embed[triu_edge_positions],
            distance_embed,
        )
        return h_out, x_out, e_out, full_to_triu


class DiTEmbedding(nn.Module):
    """Input embedding module for atom, edge, time, and node-count channels."""

    def __init__(
        self,
        atom_type_embedding_args: Mapping[str, Any] | Embedding,
        edge_type_embedding_args: Mapping[str, Any] | Embedding,
        time_embedding_args: Mapping[str, Any] | TimeEmbedding,
        node_count_embedding_args: (
            Mapping[str, Any] | ExtrapolatableCountEmbedding
        ),
        incident_bond_embedding: bool = False,
    ) -> None:
        """Initialize token and graph-conditioning embeddings."""
        super().__init__()
        self.atom_type_embedding = (
            atom_type_embedding_args
            if isinstance(atom_type_embedding_args, nn.Module)
            else Embedding(**_clean_kwargs(atom_type_embedding_args))
        )
        self.edge_type_embedding = (
            edge_type_embedding_args
            if isinstance(edge_type_embedding_args, nn.Module)
            else Embedding(**_clean_kwargs(edge_type_embedding_args))
        )
        self.time_embedding = (
            time_embedding_args
            if isinstance(time_embedding_args, nn.Module)
            else TimeEmbedding(**_clean_kwargs(time_embedding_args))
        )
        self.node_count_embedding = (
            node_count_embedding_args
            if isinstance(node_count_embedding_args, nn.Module)
            else ExtrapolatableCountEmbedding(
                **_clean_kwargs(node_count_embedding_args)
            )
        )
        self.incident_bond_projection: nn.Linear | None = None
        if incident_bond_embedding:
            assert isinstance(atom_type_embedding_args, Mapping)
            assert isinstance(edge_type_embedding_args, Mapping)
            atom_dim = int(
                atom_type_embedding_args.get("out_dim")
                or atom_type_embedding_args["embedding_dim"]
            )
            edge_dim = int(
                edge_type_embedding_args.get("out_dim")
                or edge_type_embedding_args["embedding_dim"]
            )
            self.incident_bond_projection = nn.Linear(
                edge_dim, atom_dim, bias=False
            )
            nn.init.zeros_(self.incident_bond_projection.weight)

    def forward(
        self, mols: ChemBatch, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(a_embed, e_embed, cond)``."""
        a = mols.a
        e = mols.e
        assert e is not None
        a_embed = self.atom_type_embedding(a)
        e_embed = self.edge_type_embedding(e)
        if self.incident_bond_projection is not None:
            incident = e_embed.new_zeros((a.shape[0], e_embed.shape[-1]))
            bonded = e_embed * (e != 0).unsqueeze(-1)
            incident.index_add_(0, mols.edge_index[0], bonded)
            a_embed = a_embed + self.incident_bond_projection(incident)

        t_embed = self.time_embedding(t)
        n_embed = self.node_count_embedding(mols.num_nodes_per_graph)
        return a_embed, e_embed, torch.cat([t_embed, n_embed], dim=-1)


def _instantiate_backbone(backbone_args: Mapping[str, Any] | nn.Module) -> Any:
    if isinstance(backbone_args, nn.Module):
        return backbone_args
    target = str(backbone_args.get("_target_", ""))
    kwargs = _clean_kwargs(backbone_args)
    if "ConditionalDiTBackbone" in target or any(
        key in kwargs
        for key in (
            "use_cross_attn",
            "use_node_cond",
            "use_edge_cond",
            "use_graph_cond",
            "ctx_dim",
        )
    ):
        from MolecularDiffusion.modules.models.morph.conditional import (
            ConditionalDiTBackbone,
        )

        return ConditionalDiTBackbone(**kwargs)
    return DiTBackbone(**kwargs)


def _instantiate_insertion_head(
    insertion_head_args: Mapping[str, Any] | nn.Module,
) -> nn.Module:
    if isinstance(insertion_head_args, nn.Module):
        return insertion_head_args
    target = str(insertion_head_args.get("_target_", ""))
    kwargs = _clean_kwargs(insertion_head_args)
    if "GMMInsertionHead" in target or "num_components" in kwargs:
        return GMMInsertionHead(**kwargs)
    return UnimodalInsertionHead(**kwargs)


class MorphDiTBackboneWithHeads(InsertionEdgePredictorMixin, nn.Module):
    """Complete Morph model: DiTEmbedding -> DiTBackbone -> Readout Heads."""

    def __init__(
        self,
        atom_type_embedding_args: Mapping[str, Any] | Embedding,
        edge_type_embedding_args: Mapping[str, Any] | Embedding,
        time_embedding_args: Mapping[str, Any] | TimeEmbedding,
        node_count_embedding_args: (
            Mapping[str, Any] | ExtrapolatableCountEmbedding
        ),
        backbone_model_args: Mapping[str, Any] | nn.Module,
        heads_args: Mapping[str, Any] | MultiHeadModule,
        insertion_head_args: Mapping[str, Any] | nn.Module,
        ins_edge_head_args: Mapping[str, Any] | InsertionEdgeHead,
        incident_bond_embedding: bool = False,
    ) -> None:
        """Initialize Morph DiT backbone and multi-task readout heads."""
        super().__init__()
        self.embedding_backbone = DiTEmbedding(
            atom_type_embedding_args=atom_type_embedding_args,
            edge_type_embedding_args=edge_type_embedding_args,
            time_embedding_args=time_embedding_args,
            node_count_embedding_args=node_count_embedding_args,
            incident_bond_embedding=incident_bond_embedding,
        )
        self.backbone = _instantiate_backbone(backbone_model_args)
        self.heads = (
            heads_args
            if isinstance(heads_args, MultiHeadModule)
            else MultiHeadModule(**_clean_kwargs(heads_args))
        )
        self.insertion_head = _instantiate_insertion_head(insertion_head_args)
        self.ins_edge_head = (
            ins_edge_head_args
            if isinstance(ins_edge_head_args, InsertionEdgeHead)
            else InsertionEdgeHead(**_clean_kwargs(ins_edge_head_args))
        )

        # Sampling-time attributes synced to RateIntegrator on task.sample()
        # (supports S8 interference.model_attrs & S20 GenerativeEvalCallback).
        self.fm_num_timesteps: int = 100
        self.time_strategy: str = "log"
        self.renoise_insertions: bool = True
        self.exact_schedule_integration: bool = True
        self.ins_noise_scale: float = 0.65
        self.max_atoms: int = 82

    @property
    def T(self) -> int:  # noqa: N802
        """Alias for ``fm_num_timesteps`` for ``GenerativeEvalCallback``."""
        return self.fm_num_timesteps

    @T.setter
    def T(self, value: int) -> None:  # noqa: N802
        self.fm_num_timesteps = int(value)

    def freeze_pretrained(self) -> int:
        """Freeze pretrained weights while leaving LoRA adapters trainable."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.requires_grad_(False)
        if hasattr(self.backbone, "set_lora_trainable"):
            self.backbone.set_lora_trainable()
        after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return before - after

    def output_head_modules(self) -> tuple[nn.Module, ...]:
        """Return task prediction heads including coordinate readout."""
        return (
            self.heads,
            self.insertion_head,
            self.ins_edge_head,
            self.backbone.pos_out,
        )

    def set_output_heads_trainable(self, trainable: bool = True) -> int:
        """Toggle ``requires_grad`` on all output heads."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        for head in self.output_head_modules():
            head.requires_grad_(trainable)
        after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return abs(after - before)

    def initialize_output_priors(self, distributions: Distributions) -> None:
        """Initialize categorical head biases from empirical distributions."""
        self.heads.initialize_class_priors(
            atom=distributions.atom_type_distribution,
            charge=distributions.charge_type_distribution,
            edge=distributions.edge_type_distribution,
        )
        init_priors = getattr(
            self.insertion_head, "initialize_class_priors", None
        )
        if callable(init_priors):
            init_priors(
                atom=distributions.atom_type_distribution,
                charge=distributions.charge_type_distribution,
            )
        self.ins_edge_head.initialize_edge_prior(
            distributions.edge_type_distribution
        )

    def embed_inputs(
        self, mols_t: ChemBatch, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed molecular tokens and graph conditioning."""
        return self.embedding_backbone(mols_t, t)

    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        max_seqlen: int | None = None,
    ) -> dict[str, Any]:
        """Run forward pass through Embedding -> DiTBackbone -> Heads."""
        x, a, _c, _e, edge_index, batch = mols_t.unpack()
        if max_seqlen is None:
            max_seqlen = mols_t.max_seqlen
        a_embed, e_embed, cond = self.embed_inputs(mols_t, t)
        edge_index_tuple = (edge_index[0], edge_index[1])
        h, x_out, e_out_triu, full_to_triu = self.backbone(
            a_embed,
            x,
            cond,
            edge_index_tuple,
            e_embed,
            batch,
            max_seqlen,
            atom_types=a,
            node_counts=mols_t.num_nodes_per_graph,
        )
        return self._assemble_outputs(
            h, x_out, e_out_triu, full_to_triu, x, batch, edge_index_tuple
        )


DiTBackboneWithHeads = MorphDiTBackboneWithHeads
