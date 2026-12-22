"""CGFlow LigandDecoderV3, PosePrediction, and ODE Integrator.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/models/model.py`` and ``src/cgflow/models/utils.py``.
Parameter names match ``cgflow_crossdock.ckpt`` verbatim.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .pocket import PocketEncoder, PocketEncoderConfig, PocketEncoderV3, ResidueEncoder
from .semla import (
    CoordNorm,
    InvariantEmbedding,
    PairwiseMessages,
    SemlaLayer,
    get_adj_mask,
)
from .vocab import (
    NUM_ATOMS,
    NUM_BOND_TYPES,
    NUM_CHARGES,
    ConditionBatch,
    LigandBatch,
    PocketBatch,
    PocketEmbedding,
)


@dataclass
class LigandDecoderConfig:
    """Configuration for :class:`LigandDecoderV3`."""

    d_equi: int = 96
    d_inv: int = 384
    d_edge: int = 128
    n_layers: int = 8
    n_attn_heads: int = 64
    d_message: int = 128
    d_message_ff: int = 256
    d_pocket_inv: int = 384
    d_pocket_equi: int = 96
    time_cond_dim: int = 3
    self_cond: bool = True
    max_num_atoms: int | None = 60
    eps: float = 1e-3


class LigandDecoderV3(nn.Module):
    """Pocket-conditioned Semla ligand coordinate decoder."""

    def __init__(
        self,
        config: LigandDecoderConfig,
        n_atom_types: int = NUM_ATOMS,
        n_bond_types: int = NUM_BOND_TYPES,
        n_charge_types: int = NUM_CHARGES,
    ) -> None:
        super().__init__()
        self.config = config
        self.time_cond = config.time_cond_dim > 0
        self.self_cond = config.self_cond
        self.max_num_atoms = config.max_num_atoms
        self.eps = config.eps

        self.d_inv = config.d_inv
        self.d_equi = config.d_equi
        self.d_pocket_inv = config.d_pocket_inv
        self.d_pocket_equi = config.d_equi

        extra_dim = 128
        self.attachment_emb = nn.Parameter(torch.randn(extra_dim))
        if config.max_num_atoms is not None:
            self.size_emb = nn.Embedding(config.max_num_atoms, extra_dim)
        if self.time_cond:
            self.time_emb = nn.Linear(config.time_cond_dim, extra_dim)
        self.inv_emb = InvariantEmbedding(
            config.d_inv,
            config.d_edge,
            n_atom_types,
            n_bond_types,
            n_charge_types,
            n_extra_feats=extra_dim,
        )
        self.bond_emb = PairwiseMessages(
            d_equi=config.d_equi,
            d_inv=config.d_inv,
            d_edge=config.d_edge,
            d_out=config.d_edge,
            d_message=config.d_message,
            d_ff=config.d_message_ff,
        )
        coord_proj_feats = 2 if config.self_cond else 1
        self.coord_emb = nn.Linear(coord_proj_feats, config.d_equi, bias=False)
        self.distance_emb = nn.Linear(1, config.d_edge, bias=False)

        enc_layer = SemlaLayer(
            config.d_equi,
            config.d_inv,
            config.d_edge,
            config.d_message,
            config.n_attn_heads,
            config.d_message_ff,
            d_inv_cond=config.d_pocket_inv,
            d_equi_cond=config.d_pocket_equi,
            d_edge_cond=config.d_edge,
            use_condition=True,
            zero_com=False,
            eps=config.eps,
        )
        self.layers = nn.ModuleList(
            [copy.deepcopy(enc_layer) for _ in range(config.n_layers)]
        )
        self.final_coord_norm = CoordNorm(
            config.d_equi, zero_com=False, eps=config.eps
        )
        self.coord_out_proj = nn.Linear(config.d_equi, 1, bias=False)

    def forward(
        self,
        ligand: LigandBatch,
        condition: ConditionBatch,
        pocket_embedding: PocketEmbedding,
        interaction_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.run(ligand, condition, pocket_embedding, interaction_mask)[
            0
        ]

    def run(
        self,
        ligand: LigandBatch,
        condition: ConditionBatch,
        pocket_embedding: PocketEmbedding,
        interaction_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coords = ligand.coords.unsqueeze(-1)
        if self.self_cond:
            coords = torch.cat(
                (coords, condition.self_cond.unsqueeze(-1)), dim=-1
            )
        x_equi = self.coord_emb(coords)

        extra_emb = ligand.attachments.unsqueeze(
            -1
        ) * self.attachment_emb.view(1, 1, -1)
        if self.max_num_atoms is not None:
            n_atoms = ligand.mask.sum(dim=-1).clamp(
                max=self.max_num_atoms - 1
            )
            extra_emb = extra_emb + self.size_emb(n_atoms).unsqueeze(1)
        if self.time_cond:
            extra_emb = extra_emb + self.time_emb(condition.time_cond)
        x_inv, x_edge = self.inv_emb(
            ligand.atoms,
            ligand.charges,
            ligand.adjacency,
            ligand.mask,
            extra_emb,
        )

        adj_mask = get_adj_mask(ligand.coords, ligand.mask, self_connect=True)
        x_edge = self.bond_emb(x_equi, x_inv, x_equi, x_inv, x_edge)
        x_edge = x_edge * adj_mask.unsqueeze(-1)

        cond_equi, cond_inv = pocket_embedding.equi, pocket_embedding.inv
        if cond_equi.shape[-1] == 1:
            cond_equi = cond_equi.expand(-1, -1, -1, self.d_equi)

        pl_dist = ligand.coords.unsqueeze(
            -2
        ) - pocket_embedding.coords.unsqueeze(-3)
        pl_dist = pl_dist.norm(dim=-1, keepdim=True)
        cond_edge = self.distance_emb(pl_dist)

        if interaction_mask is None:
            interaction_mask = ligand.mask.unsqueeze(
                -1
            ) & pocket_embedding.mask.unsqueeze(-2)

        for layer in self.layers:
            x_equi, x_inv = layer(
                x_equi,
                x_inv,
                x_edge,
                ligand.mask,
                adj_mask,
                cond_equis=cond_equi,
                cond_invs=cond_inv,
                cond_edges=cond_edge,
                cond_adj_mask=interaction_mask,
            )

        x_equi_norm = self.final_coord_norm(x_equi, ligand.mask)
        out_coords = self.coord_out_proj(x_equi_norm).squeeze(-1)
        return out_coords, x_equi, x_inv


class PosePrediction(nn.Module):
    """CGFlow encoder-decoder backbone (carries ``.T`` for seam S20)."""

    def __init__(
        self,
        pocket_enc: PocketEncoder,
        ligand_dec: LigandDecoderV3,
        sampling_steps: int = 50,
    ) -> None:
        super().__init__()
        self.pocket_enc = pocket_enc
        self.ligand_dec = ligand_dec
        if pocket_enc.d_inv != ligand_dec.d_pocket_inv:
            raise ValueError(
                f"pocket_enc.d_inv ({pocket_enc.d_inv}) != "
                f"ligand_dec.d_pocket_inv ({ligand_dec.d_pocket_inv})"
            )
        # Seam S20: cli/generate.py writes task.model.T on diffusion_steps.
        self.T: int = int(sampling_steps)

    @classmethod
    def from_configs(
        cls,
        pocket_cfg: PocketEncoderConfig,
        ligand_cfg: LigandDecoderConfig,
        pocket_encoder_type: str = "ResidueEncoder",
        sampling_steps: int = 50,
    ) -> PosePrediction:
        if pocket_encoder_type == "ResidueEncoder":
            pocket_enc: PocketEncoder = ResidueEncoder(pocket_cfg)
        elif pocket_encoder_type == "PocketEncoderV3":
            pocket_enc = PocketEncoderV3(pocket_cfg)
        else:
            raise ValueError(
                f"Unsupported pocket_encoder_type: {pocket_encoder_type!r}"
            )
        ligand_dec = LigandDecoderV3(ligand_cfg)
        return cls(pocket_enc, ligand_dec, sampling_steps=sampling_steps)

    def encode(self, pocket: PocketBatch) -> PocketEmbedding:
        return self.pocket_enc(pocket)

    def decode(
        self,
        ligand: LigandBatch,
        condition: ConditionBatch,
        pocket: PocketBatch | None = None,
        pocket_embedding: PocketEmbedding | None = None,
        interaction_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pocket_embedding is None:
            if pocket is None:
                raise ValueError("Either pocket or pocket_embedding required.")
            pocket_embedding = self.pocket_enc(pocket)
        return self.ligand_dec(
            ligand, condition, pocket_embedding, interaction_mask
        )

    def decode_with_embedding(
        self,
        ligand: LigandBatch,
        condition: ConditionBatch,
        pocket: PocketBatch | None = None,
        pocket_embedding: PocketEmbedding | None = None,
        interaction_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pocket_embedding is None:
            if pocket is None:
                raise ValueError("Either pocket or pocket_embedding required.")
            pocket_embedding = self.pocket_enc(pocket)
        return self.ligand_dec.run(
            ligand, condition, pocket_embedding, interaction_mask
        )

    def init_xavier(self) -> None:
        """Apply upstream Xavier-uniform weight initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


class Integrator:
    """Linear Euler ODE integrator for CGFlow compositional flow matching."""

    def __init__(self, noise_std: float = 0.0, eps: float = 1e-5) -> None:
        self.noise_std = noise_std
        self.eps = eps

    def step(
        self,
        curr: LigandBatch,
        predicted: LigandBatch,
        t: torch.Tensor | float,
        step_size: float,
        end_t: torch.Tensor | None = None,
    ) -> LigandBatch:
        device = curr.device
        if end_t is None:
            end_t = torch.ones((1, 1), device=device)
        if isinstance(t, torch.Tensor):
            t = t.view(-1, 1)
        time_left = end_t - t
        step = torch.clamp(step_size / time_left, max=1.0)
        delta = (predicted.coords - curr.coords) * step.unsqueeze(-1)
        if self.noise_std > 0:
            raise ValueError("CGFlow uses an ODE sampler (noise_std=0).")
        return curr.copy_with(coords=curr.coords + delta)  # type: ignore[return-value]


def calc_coord_loss(
    pred: torch.Tensor, target: torch.Tensor, loss_fn: str = "huber"
) -> torch.Tensor:
    """Compute coordinate regression loss (huber, mse, or mae)."""
    if loss_fn == "huber":
        return F.huber_loss(pred, target, reduction="mean")
    if loss_fn == "mse":
        return F.mse_loss(pred, target, reduction="mean")
    if loss_fn == "mae":
        return F.l1_loss(pred, target, reduction="mean")
    raise NotImplementedError(f"Unsupported loss_fn: {loss_fn!r}")


def calc_distance_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    adjacency: torch.Tensor,
    n_hops: int = 3,
    loss_fn: str = "huber",
) -> torch.Tensor:
    """3-hop pairwise distance consistency loss (bonds, angles, dihedrals)."""
    with torch.no_grad():
        adj_float = adjacency.float()
        adj_n_hop = (
            torch.matrix_power(adj_float, n_hops) if n_hops > 1 else adjacency
        )
        edge_indices = torch.nonzero(adj_n_hop, as_tuple=False)
        if edge_indices.numel() == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    batch_idcs, u, v = torch.split(edge_indices, 1, dim=-1)
    pred_dists = (pred[batch_idcs, u] - pred[batch_idcs, v]).norm(dim=-1)
    with torch.no_grad():
        true_dists = (target[batch_idcs, u] - target[batch_idcs, v]).norm(
            dim=-1
        )
    valid = pred_dists.isfinite()
    if not valid.all():
        if not valid.any():
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        pred_dists, true_dists = pred_dists[valid], true_dists[valid]
    return calc_coord_loss(pred_dists, true_dists, loss_fn=loss_fn)
