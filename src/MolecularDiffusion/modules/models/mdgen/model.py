"""The MDGen latent network: IPA frame encoder plus space-time transformer.

Ported from ``mdgen/model/latent_model.py`` and ``layers.py`` (MIT; notice in
``LICENSE``). Parameter names are upstream's, so released weights load after
the renaming and RoPE permutation done by the converter (see
:func:`~MolecularDiffusion.modules.models.mdgen.attention.rope_channel_permutation`).

One token per (frame, residue) carries the SE(3)-invariant latent (rigid
offset + torsions) plus conditioning; ``x`` has shape ``(B, T, L, D)`` with
``D`` 21 (one key frame), 28 (key frames at both ends) or +20 simplex
channels for the design variant. The network predicts the flow-matching
velocity of the same shape.

Pieces reused from the platform instead of ported: the sinusoidal timestep
embedder, ``modulate`` and the adaLN output layer come from
:mod:`MolecularDiffusion.modules.models.ldm.denoisers.dit` (same code as
upstream's ``layers.py``), and rotary positions from
:mod:`.rope` through :mod:`.attention`.

Variants supported (the five released checkpoints): forward simulation and
upsampling (``sim_condition``), interpolation (``tps_condition``), and
inpainting with sequence design (``inpainting`` + ``design``). Hyena
operators, MPNN heads, interleaved IPA and absolute time embeddings of the
upstream flags are not ported and are refused by the task factory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from MolecularDiffusion.modules.models.ldm.denoisers.dit import (
    FinalLayer,
    TimestepEmbedder,
    modulate,
)
from MolecularDiffusion.modules.models.mdgen.attention import AttentionWithRoPE
from MolecularDiffusion.modules.models.mdgen.dirichlet import (
    NUM_CLASSES,
    DirichletConditionalFlow,
    dirichlet_flow,
)
from MolecularDiffusion.modules.models.mdgen.ipa import (
    InvariantPointAttention,
)

if TYPE_CHECKING:
    from MolecularDiffusion.data.integrations.mdgen_rigid import Rigid

_LN_EPS = 1e-6
_TOKEN_ONE_KEY = 21
_TOKEN_TWO_KEYS = 28
_OFFSET_DIM = 7
_CLASS_ALPHA_SPACING = 0.001


@dataclass(frozen=True)
class MDGenConfig:
    """Architecture and conditioning flags of one MDGen checkpoint.

    The names are upstream's training flags. ``latent_dim`` is derived.
    """

    embed_dim: int = 384
    num_layers: int = 5
    mha_heads: int = 16
    ipa_heads: int = 4
    ipa_head_dim: int = 32
    ipa_qk: int = 8
    ipa_v: int = 8
    dropout: float = 0.0
    time_multiplier: float = 100.0
    crop: int = 4
    abs_pos_emb: bool = True
    no_rope: bool = False
    sim_condition: bool = False
    tps_condition: bool = False
    inpainting: bool = False
    design: bool = False
    no_aa_emb: bool = False
    grad_checkpointing: bool = False
    dirichlet_flow_temp: float = 1.0
    alpha_max: float = 8.0
    allow_nan_cfactor: bool = False
    # Token layout only: the network never reads these two.
    no_torsion: bool = False
    cond_interval: int = 0

    def __post_init__(self) -> None:
        """Refuse flag combinations no released checkpoint uses.

        Raises:
            ValueError: If the flags are not one of forward simulation,
                upsampling, transition path sampling or design.
        """
        sim, tps = self.sim_condition, self.tps_condition
        valid = (
            (sim and not (tps or self.inpainting or self.design))
            or (tps and not (sim or self.inpainting or self.design))
            or (self.inpainting and self.design and not (sim or tps))
        )
        if not valid or (self.cond_interval and not sim):
            msg = (
                "unsupported flag combination (sim_condition="
                f"{sim}, tps_condition={tps}, inpainting={self.inpainting}"
                f", design={self.design}, cond_interval="
                f"{self.cond_interval}); the supported modes are "
                "sim_condition (forward simulation, with cond_interval for "
                "upsampling), tps_condition (transition path sampling) and "
                "inpainting + design (dynamics-conditioned design)"
            )
            raise ValueError(msg)

    @property
    def mode(self) -> str:
        """``sim``, ``upsampling``, ``tps`` or ``design``."""
        if self.design:
            return "design"
        if self.tps_condition:
            return "tps"
        return "upsampling" if self.cond_interval else "sim"

    @property
    def end_frame(self) -> bool:
        """Whether a second key frame (the last one) is fed to the IPA."""
        return self.tps_condition or self.inpainting

    @property
    def latent_dim(self) -> int:
        """Channels per token: 21, 28 with an end frame, plus 20 (design)."""
        base = _TOKEN_TWO_KEYS if self.end_frame else _TOKEN_ONE_KEY
        return base + (NUM_CLASSES if self.design else 0)

    @property
    def cond_dim(self) -> int:
        """Channels of the conditioning tokens (no simplex channels)."""
        return self.latent_dim - (NUM_CLASSES if self.design else 0)


def get_1d_sincos_pos_embed_from_grid(
    embed_dim: int, pos: np.ndarray
) -> np.ndarray:
    """Sine-cosine positional embedding of integer positions.

    Args:
        embed_dim: Output channels (even).
        pos: ``(M,)`` positions.

    Returns:
        ``(M, embed_dim)`` float64 embedding, sines then cosines.
    """
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class MDGenFinalLayer(FinalLayer):
    """The platform's adaLN output layer applied to ``(B, T, L, C)`` tokens.

    Identical math and parameter names (``norm_final``, ``linear``,
    ``adaLN_modulation``) to upstream; the tokens are flattened to
    ``(B, T * L, C)`` for the shared implementation and the conditioning
    ``(B, 1, C)`` is squeezed to ``(B, C)``.
    """

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Modulate and project.

        Args:
            x: ``(B, T, L, C)`` tokens.
            c: ``(B, 1, C)`` timestep embedding.

        Returns:
            ``(B, T, L, out_dim)`` outputs.
        """
        b, n_t, n_res, ch = x.shape
        out = super().forward(x.reshape(b, n_t * n_res, ch), c[:, 0])
        return out.reshape(b, n_t, n_res, -1)


class IPALayer(nn.Module):
    """Frame-conditioned transformer block over residues (no time axis)."""

    def __init__(  # noqa: PLR0913 - upstream's block arguments
        self,
        embed_dim: int,
        ffn_embed_dim: int,
        mha_heads: int,
        ipa_args: dict[str, Any],
        *,
        dropout: float = 0.0,
        use_rotary_embeddings: bool = True,
    ) -> None:
        """Build the block.

        Args:
            embed_dim: Model width.
            ffn_embed_dim: Width of the feed-forward hidden layer.
            mha_heads: Heads of the residue attention.
            ipa_args: Keyword arguments of :class:`InvariantPointAttention`.
            dropout: Dropout on the attention weights.
            use_rotary_embeddings: Rotary positions in the attention.
        """
        super().__init__()
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim, bias=True)
        )
        self.ipa_norm = nn.LayerNorm(embed_dim)
        self.ipa = InvariantPointAttention(**ipa_args)
        self.mha_l = AttentionWithRoPE(
            embed_dim,
            mha_heads,
            dropout=dropout,
            use_rotary_embeddings=use_rotary_embeddings,
        )
        self.mha_layer_norm = nn.LayerNorm(
            embed_dim, elementwise_affine=False, eps=_LN_EPS
        )
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(
            embed_dim, elementwise_affine=False, eps=_LN_EPS
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        frames: Rigid,
    ) -> torch.Tensor:
        """Update residue features.

        Args:
            x: ``(B, L, C)`` features.
            t: ``(B, C)`` timestep embedding.
            mask: ``(B, L)`` 1 for real residues.
            frames: ``(B, L)`` backbone frames.

        Returns:
            ``(B, L, C)`` features.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(t).chunk(6, dim=-1)
        )
        x = x + self.ipa(self.ipa_norm(x), frames, frame_mask=mask)
        residual = x
        x = modulate(self.mha_layer_norm(x), shift_msa, scale_msa)
        x = residual + gate_msa.unsqueeze(1) * self.mha_l(x, mask=mask)
        residual = x
        x = modulate(self.final_layer_norm(x), shift_mlp, scale_mlp)
        x = self.fc2(functional.gelu(self.fc1(x)))
        return residual + gate_mlp.unsqueeze(1) * x


class LatentMDGenLayer(nn.Module):
    """Space-time block: attention over residues, then over frames."""

    def __init__(
        self,
        embed_dim: int,
        ffn_embed_dim: int,
        mha_heads: int,
        *,
        dropout: float = 0.0,
        use_rotary_embeddings: bool = True,
    ) -> None:
        """Build the block.

        Args:
            embed_dim: Model width.
            ffn_embed_dim: Width of the feed-forward hidden layer.
            mha_heads: Heads of both attentions.
            dropout: Dropout on the attention weights.
            use_rotary_embeddings: Rotary positions in both attentions.
        """
        super().__init__()
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(embed_dim, 9 * embed_dim, bias=True)
        )
        self.mha_t = AttentionWithRoPE(
            embed_dim,
            mha_heads,
            dropout=dropout,
            use_rotary_embeddings=use_rotary_embeddings,
        )
        self.mha_l = AttentionWithRoPE(
            embed_dim,
            mha_heads,
            dropout=dropout,
            use_rotary_embeddings=use_rotary_embeddings,
        )
        self.mha_layer_norm = nn.LayerNorm(
            embed_dim, elementwise_affine=False, eps=_LN_EPS
        )
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(
            embed_dim, elementwise_affine=False, eps=_LN_EPS
        )

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Update the tokens.

        Args:
            x: ``(B, T, L, C)`` tokens.
            t: ``(B, 1, C)`` timestep embedding.
            mask: ``(B, T, L)`` 1 for real residues.

        Returns:
            ``(B, T, L, C)`` tokens.
        """
        b, n_t, n_res, ch = x.shape
        (
            shift_l,
            scale_l,
            gate_l,
            shift_t,
            scale_t,
            gate_t,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(t).chunk(9, dim=-1)

        residual = x
        x = modulate(self.mha_layer_norm(x), shift_l, scale_l)
        x = self.mha_l(
            x.reshape(b * n_t, n_res, ch), mask=mask.reshape(b * n_t, n_res)
        ).reshape(b, n_t, n_res, ch)
        x = residual + gate_l.unsqueeze(1) * x

        residual = x
        x = modulate(self.mha_layer_norm(x), shift_t, scale_t)
        x = self.mha_t(
            x.transpose(1, 2).reshape(b * n_res, n_t, ch),
            mask=mask.transpose(1, 2).reshape(b * n_res, n_t),
        )
        x = x.reshape(b, n_res, n_t, ch).transpose(1, 2)
        x = residual + gate_t.unsqueeze(1) * x

        residual = x
        x = modulate(self.final_layer_norm(x), shift_mlp, scale_mlp)
        x = self.fc2(functional.gelu(self.fc1(x)))
        return residual + gate_mlp.unsqueeze(1) * x


class LatentMDGenModel(nn.Module):
    """Velocity network of MDGen over ``(B, T, L, D)`` trajectory tokens."""

    def __init__(self, cfg: MDGenConfig) -> None:
        """Build the network and initialise it as upstream.

        Args:
            cfg: Architecture and conditioning flags.

        Raises:
            ValueError: If neither a start key frame nor a start and end key
                frame is configured.
        """
        super().__init__()
        if not (cfg.sim_condition or cfg.end_frame):
            msg = (
                "MDGen needs sim_condition, tps_condition or inpainting to "
                "choose a conditioning branch"
            )
            raise ValueError(msg)
        self.cfg = cfg
        dim = cfg.embed_dim
        self.latent_to_emb = nn.Linear(cfg.latent_dim, dim)
        if cfg.end_frame:
            self.latent_to_emb_f = nn.Linear(_OFFSET_DIM, dim)
            self.latent_to_emb_r = nn.Linear(_OFFSET_DIM, dim)
        self.cond_to_emb = nn.Linear(cfg.cond_dim, dim)
        self.mask_to_emb = nn.Embedding(2, dim)
        if cfg.design:
            self.x_d_to_emb = nn.Linear(NUM_CLASSES, dim)

        ipa_args: dict[str, Any] = {
            "c_s": dim,
            "c_z": 0,
            "c_hidden": cfg.ipa_head_dim,
            "no_heads": cfg.ipa_heads,
            "no_qk_points": cfg.ipa_qk,
            "no_v_points": cfg.ipa_v,
            "dropout": cfg.dropout,
        }
        if not cfg.no_aa_emb:
            self.aatype_to_emb = nn.Embedding(21, dim)
        self.ipa_layers = nn.ModuleList(
            [
                IPALayer(
                    dim,
                    4 * dim,
                    cfg.mha_heads,
                    ipa_args,
                    dropout=cfg.dropout,
                    use_rotary_embeddings=not cfg.no_rope,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.layers = nn.ModuleList(
            [
                LatentMDGenLayer(
                    dim,
                    4 * dim,
                    cfg.mha_heads,
                    dropout=cfg.dropout,
                    use_rotary_embeddings=not cfg.no_rope,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.emb_to_latent = MDGenFinalLayer(dim, cfg.latent_dim)
        if cfg.design:
            self.fc1 = nn.Linear(dim, dim)
            self.fc2 = nn.Linear(dim, dim)
            self.fc3 = nn.Linear(dim, dim)
            self.emb_to_logits = nn.Linear(dim, NUM_CLASSES)
        self.t_embedder = TimestepEmbedder(dim)
        if cfg.abs_pos_emb:
            self.register_buffer("pos_embed", torch.zeros(1, cfg.crop, dim))
        self._condflow: DirichletConditionalFlow | None = None
        self.initialize_weights()

    @property
    def condflow(self) -> DirichletConditionalFlow:
        """The tabulated Dirichlet flow factor, built on first use."""
        if self._condflow is None:
            self._condflow = DirichletConditionalFlow(
                num_classes=NUM_CLASSES,
                alpha_spacing=_CLASS_ALPHA_SPACING,
                alpha_max=self.cfg.alpha_max,
            )
        return self._condflow

    def initialize_weights(self) -> None:
        """Initialise as upstream.

        Xavier on every linear, zero IPA output projections, a sine-cosine
        ``pos_embed``, small time MLP and zero adaLN and output layers (so a
        fresh network predicts a zero velocity for the continuous channels).
        """

        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        for block in self.ipa_layers:
            nn.init.constant_(block.ipa.linear_out.weight, 0)
            nn.init.constant_(block.ipa.linear_out.bias, 0)
        if self.cfg.abs_pos_emb:
            pos = get_1d_sincos_pos_embed_from_grid(
                self.pos_embed.shape[-1], np.arange(self.cfg.crop)
            )
            self.pos_embed.data.copy_(
                torch.from_numpy(pos).float().unsqueeze(0)
            )
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.layers:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.emb_to_latent.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.emb_to_latent.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.emb_to_latent.linear.weight, 0)
        nn.init.constant_(self.emb_to_latent.linear.bias, 0)

    def run_ipa(  # noqa: PLR0913 - upstream signature
        self,
        t: torch.Tensor,
        mask: torch.Tensor,
        start_frames: Rigid,
        end_frames: Rigid | None,
        aatype: torch.Tensor | None,
        x_d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode the key-frame geometry (and the sequence) per residue.

        Args:
            t: ``(B, C)`` timestep embedding.
            mask: ``(B, L)`` 1 for real residues.
            start_frames: ``(B, L)`` backbone frames of the first key frame.
            end_frames: ``(B, L)`` backbone frames of the last key frame
                (variants with an end frame).
            aatype: ``(B, L)`` residue types, 20 for designed positions.
            x_d: ``(B, L, 20)`` simplex state of the sequence (design).

        Returns:
            ``(B, L, C)`` residue features.

        Raises:
            ValueError: If an end-frame variant gets no ``end_frames``.
        """
        cfg = self.cfg
        if cfg.sim_condition:
            x = torch.zeros(
                *mask.shape, cfg.embed_dim, device=mask.device, dtype=t.dtype
            )
            if aatype is not None and not cfg.no_aa_emb:
                x = x + self.aatype_to_emb(aatype)
            if x_d is not None:
                x = x + self.x_d_to_emb(x_d)
            for layer in self.ipa_layers:
                x = layer(x, t, mask, frames=start_frames)
            return x
        if end_frames is None:
            msg = "this variant needs end_frames"
            raise ValueError(msg)
        # Upstream feeds the raw eigenvector sign here; fixing it keeps the
        # network invariant to a global rigid motion (attempts/1_executor.md,
        # section 4).
        rel_f = start_frames.invert().compose(end_frames)
        rel_r = end_frames.invert().compose(start_frames)
        x_f = self.latent_to_emb_f(rel_f.to_tensor_7_canonical())
        x_r = self.latent_to_emb_r(rel_r.to_tensor_7_canonical())
        if aatype is not None and not cfg.no_aa_emb:
            x_f = x_f + self.aatype_to_emb(aatype)
            x_r = x_r + self.aatype_to_emb(aatype)
        if x_d is not None:
            x_f = x_f + self.x_d_to_emb(x_d)
            x_r = x_r + self.x_d_to_emb(x_d)
        for layer in self.ipa_layers:
            x_r = layer(x_r, t, mask, frames=start_frames)
            x_f = layer(x_f, t, mask, frames=end_frames)
        return x_r + x_f

    def forward(  # noqa: PLR0913 - upstream signature
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        start_frames: Rigid | None = None,
        end_frames: Rigid | None = None,
        x_cond: torch.Tensor | None = None,
        x_cond_mask: torch.Tensor | None = None,
        aatype: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the velocity of the tokens.

        Args:
            x: ``(B, T, L, D)`` noisy tokens (``D`` = ``cfg.latent_dim``).
            t: ``(B,)`` flow time in ``[0, 1]``.
            mask: ``(B, T, L)`` 1 for real residues.
            start_frames: ``(B, L)`` frames of the first key frame.
            end_frames: ``(B, L)`` frames of the last key frame.
            x_cond: ``(B, T, L, cond_dim)`` conditioning tokens (zero where
                not conditioned).
            x_cond_mask: ``(B, T, L)`` long, 1 where a token is conditioned.
            aatype: ``(B, L)`` residue types (20 = designed).

        Returns:
            ``(B, T, L, D)`` velocity.

        Raises:
            ValueError: If ``start_frames`` is missing.
        """
        cfg = self.cfg
        if start_frames is None:
            msg = "start_frames is required"
            raise ValueError(msg)
        x_d = x[..., -NUM_CLASSES:].mean(1) if cfg.design else None
        x = self.latent_to_emb(x)
        if cfg.abs_pos_emb:
            x = x + self.pos_embed
        if x_cond is not None and x_cond_mask is not None:
            x = x + self.cond_to_emb(x_cond) + self.mask_to_emb(x_cond_mask)
        t_emb = self.t_embedder(t * cfg.time_multiplier)[:, None]
        x = (
            x
            + self.run_ipa(
                t_emb[:, 0], mask[:, 0], start_frames, end_frames, aatype, x_d
            )[:, None]
        )
        for layer in self.layers:
            if cfg.grad_checkpointing:
                x = checkpoint(layer, x, t_emb, mask, use_reentrant=False)
            else:
                x = layer(x, t_emb, mask)
        latent = self.emb_to_latent(x, t_emb)
        if cfg.design:
            x_l = self.fc2(functional.gelu(self.fc1(x))).mean(1)
            logits = self.emb_to_logits(functional.gelu(self.fc3(x_l)))
            latent = torch.cat(
                [
                    latent[..., :-NUM_CLASSES],
                    latent[..., -NUM_CLASSES:] + logits[:, None],
                ],
                dim=-1,
            )
        return latent

    def forward_inference(  # noqa: PLR0913 - upstream signature
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        start_frames: Rigid | None = None,
        end_frames: Rigid | None = None,
        x_cond: torch.Tensor | None = None,
        x_cond_mask: torch.Tensor | None = None,
        aatype: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Velocity for sampling: the design head becomes a simplex flow.

        Without ``design`` this is :meth:`forward`. With it, the last 20
        channels of the network output are class logits, turned into the
        Dirichlet flow of the simplex state ``x[..., -20:]``.

        Args:
            x: ``(B, T, L, D)`` current state.
            t: ``(B,)`` flow time.
            mask: ``(B, T, L)`` 1 for real residues.
            start_frames: ``(B, L)`` frames of the first key frame.
            end_frames: ``(B, L)`` frames of the last key frame.
            x_cond: ``(B, T, L, cond_dim)`` conditioning tokens.
            x_cond_mask: ``(B, T, L)`` long conditioning flags.
            aatype: ``(B, L)`` residue types.

        Returns:
            ``(B, T, L, D)`` velocity of the state.
        """
        out = self.forward(
            x, t, mask, start_frames, end_frames, x_cond, x_cond_mask, aatype
        )
        if not self.cfg.design:
            return out
        flow = dirichlet_flow(
            x[..., -NUM_CLASSES:],
            out[..., -NUM_CLASSES:],
            t,
            self.condflow,
            alpha_max=self.cfg.alpha_max,
            temp=self.cfg.dirichlet_flow_temp,
            allow_nan_cfactor=self.cfg.allow_nan_cfactor,
        )
        return torch.cat([out[..., :-NUM_CLASSES], flow], dim=-1)
