"""Conditioning encoder (`FeatureEncoder`) for EnsCond.

Ported from upstream ``enscondflow/models/encoder.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``). All submodule attribute names
match ``enscond.ckpt`` (`encoder.*`, 242 tensors) 1:1.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from MolecularDiffusion.modules.models.enscond.decoder import (
    AdaLN,
    NormParams,
    SelfAttention,
    create_attention_mask,
)
from MolecularDiffusion.modules.models.enscond.pharmacophore import (
    PharmacophoreFinder,
)
from MolecularDiffusion.modules.models.enscond.vocab import AtomVocab

N_PROFILE_POINT_TYPES = 8


class _PropEmbedding(nn.Module):
    """Scalar ensemble-property MLP (`models/encoder.py:25`)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Embed ``features [B]`` -> ``[B, d_model]``."""
        return self.mlp(features.unsqueeze(-1))


class _ShapeLayer(nn.Module):
    """AdaLN self-attention encoder layer (`models/encoder.py:39`)."""

    def __init__(
        self, d_model: int, n_heads: int, d_cond: int, ff_factor: int = 4
    ) -> None:
        super().__init__()
        self.ada_params = NormParams(
            d_model, n_blocks=2, cond=True, d_cond=d_cond
        )
        self.attn_norm = AdaLN(d_model)
        self.attn = SelfAttention(d_model, n_heads)
        self.mlp_norm = AdaLN(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * ff_factor),
            nn.SiLU(),
            nn.Linear(d_model * ff_factor, d_model),
        )

    def forward(
        self,
        nodes: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one shape/pocket encoder layer."""
        adas = self.ada_params(cond)
        norm_nodes = self.attn_norm(nodes, adas[0].gamma, adas[0].beta)
        attn_out = self.attn(norm_nodes, attn_mask=attn_mask)
        nodes = (attn_out * adas[0].alpha.unsqueeze(1)) + nodes

        norm_nodes = self.mlp_norm(nodes, adas[1].gamma, adas[1].beta)
        mlp_out = self.mlp(norm_nodes)
        return (mlp_out * adas[1].alpha.unsqueeze(1)) + nodes


class _PropEncoder(nn.Module):
    """Masked ensemble-property encoder (`models/encoder.py:85`)."""

    def __init__(
        self, d_model: int, n_props: int, d_out: int | None = None
    ) -> None:
        super().__init__()
        out_dim = d_model if d_out is None else d_out
        self.embs = nn.ModuleList(
            [_PropEmbedding(d_model) for _ in range(n_props)]
        )
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, props: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Embed ``props [B, n_props]`` masked by ``mask [B, n_props]``."""
        embs = [emb(props[:, idx]) for idx, emb in enumerate(self.embs)]
        stacked = torch.stack(embs).transpose(0, 1)
        masked = stacked * mask.unsqueeze(-1)
        return self.out_mlp(masked.sum(dim=1))


class _ProfileEncoder(nn.Module):
    """Shape + pharmacophore point-cloud encoder (`models/encoder.py:116`)."""

    def __init__(  # noqa: PLR0913
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        n_types: int,
        d_out: int | None = None,
        d_emb: int = 64,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        out_dim = d_model if d_out is None else d_out
        self.eps = eps

        self.coord_emb = nn.Linear(3, d_emb)
        self.type_emb = nn.Embedding(n_types, d_emb)
        self.dir_emb = nn.Linear(3, d_emb)
        self.node_emb = nn.Linear(d_emb * 3, d_model)

        self.rot_emb = nn.Embedding(2, d_model)
        self.mode_emb = nn.Embedding(3, d_model)
        self.sigma_emb = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        layer = _ShapeLayer(d_model, n_heads, d_cond=d_model)
        self.layers = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(n_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim),
        )

    def forward(  # noqa: PLR0913
        self,
        points: torch.Tensor,
        types: torch.Tensor,
        directions: torch.Tensor,
        rotated: torch.Tensor,
        profile_mode: torch.Tensor,
        pos_noise_std: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode ``points``, ``types``, and ``directions`` into latents."""
        attn_mask = create_attention_mask(mask)
        coords = self.coord_emb(points)
        type_embs = self.type_emb(types)
        dirs = self.dir_emb(directions)

        nodes = self.node_emb(torch.cat((coords, type_embs, dirs), dim=-1))

        rot_cond = self.rot_emb(rotated.long())
        mode_cond = self.mode_emb(profile_mode.long())
        sigma_cond = self.sigma_emb(pos_noise_std.unsqueeze(-1))
        cond = self.cond_proj(rot_cond + mode_cond + sigma_cond)

        for layer in self.layers:
            nodes = layer(nodes, cond=cond, attn_mask=attn_mask)

        nodes = self.out_proj(nodes)
        return nodes * mask.unsqueeze(-1)


class _PocketEncoder(nn.Module):
    """6A heavy-atom protein pocket encoder (`models/encoder.py:206`)."""

    def __init__(  # noqa: PLR0913
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        n_atom_types: int,
        d_out: int | None = None,
        d_emb: int = 64,
    ) -> None:
        super().__init__()
        out_dim = d_model if d_out is None else d_out
        self.coord_emb = nn.Linear(3, d_emb)
        self.type_emb = nn.Embedding(n_atom_types, d_emb)
        self.node_emb = nn.Linear(d_emb * 2, d_model)

        self.rot_emb = nn.Embedding(2, d_model)
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

        layer = _ShapeLayer(d_model, n_heads, d_cond=d_model)
        self.layers = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(n_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim),
        )

    def forward(
        self,
        atoms: torch.Tensor,
        coords: torch.Tensor,
        rotated: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode pocket ``atoms [B, M]`` and ``coords [B, M, 3]``."""
        attn_mask = create_attention_mask(mask)
        coord_embs = self.coord_emb(coords)
        type_embs = self.type_emb(atoms)
        nodes = self.node_emb(torch.cat((coord_embs, type_embs), dim=-1))

        cond = self.cond_proj(self.rot_emb(rotated.long()))
        for layer in self.layers:
            nodes = layer(nodes, cond=cond, attn_mask=attn_mask)

        nodes = self.out_proj(nodes)
        return nodes * mask.unsqueeze(-1)


class FeatureEncoder(nn.Module):
    """Unified profile, pocket, and property encoder (`encoder.py:265`)."""

    def __init__(  # noqa: PLR0913
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        n_props: int,
        d_out: int | None = None,
        include_pocket: bool = False,
        eps: float = 1e-5,
        n_point_types: int | None = None,
        n_atom_types: int | None = None,
    ) -> None:
        super().__init__()
        out_dim = d_model if d_out is None else d_out
        eff_point_types = (
            PharmacophoreFinder.get_vocab_size() + 2
            if n_point_types is None
            else int(n_point_types)
        )
        eff_atom_types = (
            len(AtomVocab) if n_atom_types is None else int(n_atom_types)
        )

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_props = n_props
        self.d_out = out_dim
        self.include_pocket = include_pocket
        self.eps = eps
        self.n_point_types = eff_point_types
        self.n_atom_types = eff_atom_types

        pocket_emb = (
            _PocketEncoder(
                d_model,
                n_heads,
                n_layers,
                eff_atom_types,
                d_out=out_dim,
            )
            if include_pocket
            else None
        )
        profile_emb = _ProfileEncoder(
            d_model,
            n_heads,
            n_layers,
            eff_point_types,
            d_out=out_dim,
            eps=eps,
        )

        self.prop_emb = _PropEncoder(d_model, n_props, d_out=out_dim)
        self.profile_emb = profile_emb
        self.pocket_emb = pocket_emb
        self.null_props = nn.Parameter(torch.randn(out_dim))

    @property
    def hparams(self) -> dict[str, Any]:
        """Upstream hyperparameter dict."""
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "n_props": self.n_props,
            "d_out": self.d_out,
            "include_pocket": self.include_pocket,
        }

    def encode_profiles(  # noqa: PLR0913
        self,
        points: torch.Tensor,
        types: torch.Tensor,
        directions: torch.Tensor,
        rotated: torch.Tensor,
        profile_mode: torch.Tensor,
        pos_noise_std: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode shape + pharmacophore profile points."""
        return self.profile_emb(
            points,
            types,
            directions,
            rotated,
            profile_mode,
            pos_noise_std,
            mask,
        )

    def encode_properties(
        self, props: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode properties, swapping ``null_props`` when all masks are 0."""
        out = self.prop_emb(props, mask)
        all_masked = mask.sum(dim=-1) == 0
        null = self.null_props.unsqueeze(0).expand_as(out)
        return torch.where(all_masked.unsqueeze(-1), null, out)

    def encode_pocket(
        self,
        atoms: torch.Tensor,
        coords: torch.Tensor,
        rotated: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode protein pocket heavy atoms."""
        if self.pocket_emb is None:
            msg = (
                "FeatureEncoder was created without pocket embedding support."
            )
            raise RuntimeError(msg)
        return self.pocket_emb(atoms, coords, rotated, mask)
