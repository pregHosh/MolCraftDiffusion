"""Core `EnsCondModel` module (`generator` + `encoder` + `integrator`).

Ported from upstream ``enscondflow/models/fm.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``), stripped of Lightning and
``torchmetrics`` wrappers so ``state_dict`` contains strictly ``generator.*``
(382 tensors) and ``encoder.*`` (242 tensors) matching ``enscond.ckpt`` 1:1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from MolecularDiffusion.modules.models.enscond.builder import (
    MolBuilder,
    adj_from_node_mask,
)
from MolecularDiffusion.modules.models.enscond.decoder import HybridGenerator
from MolecularDiffusion.modules.models.enscond.encoder import FeatureEncoder
from MolecularDiffusion.modules.models.enscond.integrator import Integrator
from MolecularDiffusion.modules.models.enscond.vocab import (
    AtomVocab,
    BondVocab,
)


class EnsCondModel(nn.Module):
    """Encoder-decoder flow-matching model (`enscondflow/models/fm.py`)."""

    def __init__(
        self,
        generator: HybridGenerator,
        encoder: FeatureEncoder,
        integrator: Integrator,
        type_loss_weight: float = 0.3,
        bond_loss_weight: float = 5.0,
        cfg_freq: float = 0.9,
    ) -> None:
        super().__init__()
        self.generator = generator
        self.encoder = encoder
        self.integrator = integrator
        self.type_loss_weight = float(type_loss_weight)
        self.bond_loss_weight = float(bond_loss_weight)
        self.cfg_freq = float(cfg_freq)

        self.n_atom_names = len(AtomVocab)
        self.n_bond_types = len(BondVocab)

        self.init_params_()

    @property
    def fm_num_timesteps(self) -> int:
        """Seam S20 alias exposing ``self.integrator.steps``."""
        return int(self.integrator.steps)

    @fm_num_timesteps.setter
    def fm_num_timesteps(self, value: int) -> None:
        self.integrator.steps = int(value)

    @property
    def step_size(self) -> str:
        """Seam S8 alias for ``self.integrator.step_size``."""
        return self.integrator.step_size

    @step_size.setter
    def step_size(self, value: str) -> None:
        self.integrator.step_size = str(value)

    @property
    def cat_strategy(self) -> str:
        """Seam S8 alias for ``self.integrator.cat_strategy``."""
        return self.integrator.cat_strategy

    @cat_strategy.setter
    def cat_strategy(self, value: str) -> None:
        self.integrator.cat_strategy = str(value)

    @property
    def cat_noise_level(self) -> float:
        """Seam S8 alias for ``self.integrator.cat_noise_level``."""
        return self.integrator.cat_noise_level

    @cat_noise_level.setter
    def cat_noise_level(self, value: float) -> None:
        self.integrator.cat_noise_level = value

    @property
    def coord_noise_std(self) -> float:
        """Seam S8 alias for ``self.integrator.coord_noise_std``."""
        return self.integrator.coord_noise_std

    @coord_noise_std.setter
    def coord_noise_std(self, value: float) -> None:
        self.integrator.coord_noise_std = float(value)

    @property
    def runtime_device(self) -> torch.device:
        """Return device of model parameters."""
        return next(self.parameters()).device

    def init_params_(self) -> None:
        """Xavier-uniform Linear weights + zero-init AdaLN output scales."""
        with torch.no_grad():
            for root in (self.generator, self.encoder):
                for module in root.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight)
        for root in (self.generator, self.encoder):
            for module in root.modules():
                if hasattr(module, "init_params_"):
                    module.init_params_()

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        ada_latents: torch.Tensor,
        times: torch.Tensor,
        cond_latents: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        training: bool = False,  # noqa: ARG002
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``HybridGenerator`` forward (`models/fm.py:120-156`)."""
        return self.generator(
            batch["coords"],
            batch["atomics"],
            batch["bonds"],
            ada_latents,
            times.unsqueeze(-1),
            mask=batch["mask"],
            conds=cond_latents,
            cond_mask=cond_mask,
        )

    def encode_profiles(
        self,
        features: dict[str, Any],
        mask_pharmas: bool = False,
        mask_shapes: bool = False,
        training: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``features['profile']`` (`models/fm.py:157-210`)."""
        if mask_pharmas and mask_shapes:
            msg = (
                "At least one of shape and pharmacophore features "
                "must be unmasked."
            )
            raise ValueError(msg)

        prof = features["profile"]
        points = prof["coords"]
        types = prof["types"]
        directions = prof["directions"]
        rotated = prof["rotated"]
        pos_noise_std = prof["pos_noise_std"]
        base_mask = prof["mask"]

        if mask_pharmas:
            mask = base_mask * (types == 1).long()
        elif mask_shapes:
            mask = base_mask * (types >= 2).long()  # noqa: PLR2004
        else:
            mask = base_mask

        if training:
            profile_mode = prof["profile_mode"]
            latent = self.encoder.encode_profiles(
                points,
                types,
                directions,
                rotated,
                profile_mode,
                pos_noise_std,
                mask,
            )
            return latent, mask

        mode_val = 1 if mask_pharmas else (2 if mask_shapes else 0)
        profile_mode = torch.full(
            (points.size(0),),
            mode_val,
            dtype=torch.long,
            device=points.device,
        )
        with torch.inference_mode():
            latent = self.encoder.encode_profiles(
                points,
                types,
                directions,
                rotated,
                profile_mode,
                pos_noise_std,
                mask,
            )
        return latent, mask

    def encode_properties(
        self, features: dict[str, Any], training: bool = False
    ) -> torch.Tensor:
        """Encode standardized ensemble properties (`models/fm.py:211-226`)."""
        pairwise_rmsds = features["standardised-mean-pairwise-rmsd"]
        psa3ds = features["standardised-psa3d"]
        pairwise_rmsd_mask = features["standardised-mean-pairwise-rmsd-mask"]
        psa3d_mask = features["standardised-psa3d-mask"]

        feats = torch.stack((pairwise_rmsds, psa3ds), dim=-1)
        mask = torch.stack((pairwise_rmsd_mask, psa3d_mask), dim=-1)

        if training:
            return self.encoder.encode_properties(feats, mask)
        with torch.inference_mode():
            return self.encoder.encode_properties(feats, mask)

    def encode_pocket(
        self, pocket: dict[str, Any], training: bool = False
    ) -> torch.Tensor:
        """Encode 6A heavy-atom protein pocket (`models/fm.py:227-240`)."""
        proteins = pocket["proteins"]
        rotated = pocket["rotated"]
        atoms = proteins["atomics"]
        coords = proteins["coords"]
        mask = proteins["mask"]

        if training:
            return self.encoder.encode_pocket(atoms, coords, rotated, mask)
        with torch.inference_mode():
            return self.encoder.encode_pocket(atoms, coords, rotated, mask)

    def create_latents(
        self,
        features: dict[str, Any],
        pocket: dict[str, Any] | None = None,
        profile_cond: str = "profile",
        drop_props: bool = False,
        training: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Build cross-attention tokens + AdaLN latents (`fm.py:241-300`)."""
        if profile_cond not in {"profile", "shape", "pharma", "none"}:
            msg = (
                "profile_cond must be in {'profile','shape','pharma','none'}, "
                f"got {profile_cond!r}"
            )
            raise ValueError(msg)

        bs = features["profile"]["coords"].size(0)
        device = features["profile"]["coords"].device
        has_pocket = pocket is not None

        if training:
            prof_keep, props_keep, pocket_keep = self._sample_cfg_keep(
                bs, device, has_pocket
            )
        else:
            prof_keep = torch.full(
                (bs,), profile_cond != "none", dtype=torch.bool, device=device
            )
            props_keep = torch.full(
                (bs,), not drop_props, dtype=torch.bool, device=device
            )
            pocket_keep = torch.full(
                (bs,), has_pocket, dtype=torch.bool, device=device
            )

        profile_latent: torch.Tensor | None = None
        profile_mask: torch.Tensor | None = None
        if training or profile_cond != "none":
            profile_latent, profile_mask = self.encode_profiles(
                features,
                mask_pharmas=(profile_cond == "shape"),
                mask_shapes=(profile_cond == "pharma"),
                training=training,
            )
            profile_mask = profile_mask * prof_keep.view(-1, 1).long()

        props_latent = self.encode_properties(features, training=training)
        null = self.encoder.null_props.unsqueeze(0).expand_as(props_latent)
        ada_latents = torch.where(props_keep.view(-1, 1), props_latent, null)

        pocket_latent: torch.Tensor | None = None
        pocket_mask: torch.Tensor | None = None
        if has_pocket and pocket is not None:
            pocket_latent = self.encode_pocket(pocket, training=training)
            pocket_mask = (
                pocket["proteins"]["mask"] * pocket_keep.view(-1, 1).long()
            )

        latents = [t for t in (profile_latent, pocket_latent) if t is not None]
        masks = [t for t in (profile_mask, pocket_mask) if t is not None]
        cond_tokens = torch.cat(latents, dim=1) if latents else None
        cond_mask = torch.cat(masks, dim=1) if masks else None
        return cond_tokens, cond_mask, ada_latents

    def _sample_cfg_keep(
        self, batch_size: int, device: torch.device, has_pocket: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_keep = torch.rand(batch_size, device=device) < self.cfg_freq
        prof_keep = (
            torch.rand(batch_size, device=device) < self.cfg_freq
        ) & global_keep
        props_keep = (
            torch.rand(batch_size, device=device) < self.cfg_freq
        ) & global_keep
        if has_pocket:
            pocket_keep = (
                torch.rand(batch_size, device=device) < self.cfg_freq
            ) & global_keep
        else:
            pocket_keep = torch.zeros(
                batch_size, dtype=torch.bool, device=device
            )
        return prof_keep, props_keep, pocket_keep

    def null_ada_latents(
        self, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Return ``[B, d_model]`` learned ``null_props`` (`fm.py:315`)."""
        return self.encoder.null_props.to(device).unsqueeze(0).expand(
            batch_size, -1
        )

    def compute_loss(
        self,
        data: dict[str, torch.Tensor],
        predicted: dict[str, torch.Tensor],
        t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Time-weighted endpoint loss (`models/fm.py:551-602`)."""
        pred_coords = predicted["coords"]
        coords = data["coords"]
        mask = data["mask"].unsqueeze(-1)

        coord_loss = F.mse_loss(pred_coords, coords, reduction="none")
        coord_loss = (coord_loss * mask).mean(dim=-1).sum(dim=1)

        type_loss = self._type_loss(data, predicted)
        bond_loss = self._bond_loss(data, predicted)

        t_weight = (t / (1 - t)).clamp(max=10.0)
        coord_loss = (coord_loss * t_weight).mean()
        type_loss = (type_loss * t_weight).mean() * self.type_loss_weight
        bond_loss = (bond_loss * t_weight).mean() * self.bond_loss_weight

        return {
            "coord-loss": coord_loss,
            "type-loss": type_loss,
            "bond-loss": bond_loss,
        }

    def _loss(
        self,
        data: dict[str, torch.Tensor],
        predicted: dict[str, torch.Tensor],
        t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Alias matching upstream ``EnsCondFlow._loss``."""
        return self.compute_loss(data, predicted, t)

    @staticmethod
    def _type_loss(
        data: dict[str, torch.Tensor], predicted: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        bs, n_atoms = data["atomics"].size()
        pred_logits = predicted["atomics"].flatten(0, 1)
        atomics = data["atomics"].flatten(0, 1)
        mask = data["mask"]

        type_loss = F.cross_entropy(pred_logits, atomics, reduction="none")
        type_loss = type_loss.unflatten(0, (bs, n_atoms))
        return (type_loss * mask).sum(dim=1)

    @staticmethod
    def _bond_loss(
        data: dict[str, torch.Tensor],
        predicted: dict[str, torch.Tensor],
        eps: float = 1e-3,
    ) -> torch.Tensor:
        bs, n_atoms = data["atomics"].size()
        pred_logits = predicted["bonds"].flatten(0, 2)
        bonds = data["bonds"].flatten(0, 2)

        bond_loss = F.cross_entropy(pred_logits, bonds, reduction="none")
        bond_loss = bond_loss.unflatten(0, (bs, n_atoms, n_atoms))

        adj_matrix = adj_from_node_mask(data["mask"], self_connect=True)
        bond_loss_per_atom = (bond_loss * adj_matrix).sum(dim=2) / (
            adj_matrix.sum(dim=2) + eps
        )
        return bond_loss_per_atom.sum(dim=1)

    @staticmethod
    def generate_mols(
        generated: dict[str, torch.Tensor], sanitise: bool = True
    ) -> list[Any]:
        """Decode ``generated`` tensors into RDKit mols via ``MolBuilder``."""
        return MolBuilder.mols_from_tensors(
            generated["atomics"],
            bond_dists=generated["bonds"],
            coords=generated["coords"],
            mask=generated["mask"],
            sanitise=sanitise,
            n_workers=None,
        )

    def generate(
        self,
        prior: dict[str, torch.Tensor],
        cond_tokens: torch.Tensor | None,
        cond_mask: torch.Tensor | None,
        ada_latents: torch.Tensor | None,
        n_steps: int,
        step_strategy: str = "decay",
        cfg_gamma: float = 0.0,
        snapshot_every: int | None = None,
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], list[Any]]:
        """Integrate flow from ``t=0`` prior to ``t=1`` (`fm.py:626`)."""
        dev = self.runtime_device
        times = torch.zeros(prior["coords"].size(0), device=dev)
        step_sizes = self._create_step_sizes(n_steps, step_strategy)
        snapshots: list[tuple[float, dict[str, torch.Tensor]]] = []

        use_cond = cfg_gamma != 0.0
        use_null = cfg_gamma != 1.0
        if not (use_cond or use_null):
            msg = "At least one of cond or null prediction must be active."
            raise ValueError(msg)

        null_ada_ls = (
            self.null_ada_latents(prior["coords"].size(0), dev)
            if use_null
            else None
        )
        step_dev = torch.device("cpu") if dev.type == "mps" else dev
        curr = {k: v.clone().to(step_dev) for k, v in prior.items()}
        pred: dict[str, torch.Tensor] = {}

        for step_idx, step in enumerate(step_sizes):
            device_curr = {k: v.to(dev) for k, v in curr.items()}
            if snapshot_every is not None and step_idx % snapshot_every == 0:
                snapshots.append(
                    (
                        float(times[0].item()),
                        {k: v.clone() for k, v in curr.items()},
                    )
                )

            cond_pred = (
                self._model_pred(
                    device_curr, times, cond_tokens, cond_mask, ada_latents
                )
                if use_cond
                else None
            )
            null_pred = (
                self._model_pred(device_curr, times, None, None, null_ada_ls)
                if use_null
                else None
            )

            if use_cond and use_null:
                assert cond_pred is not None
                assert null_pred is not None
                coord_vel = self._cfg_combine_continuous(
                    cond_pred["coord_vel"], null_pred["coord_vel"], cfg_gamma
                )
                atomics = self._cfg_combine_discrete(
                    cond_pred["atomics"], null_pred["atomics"], cfg_gamma
                )
                bonds = self._cfg_combine_discrete(
                    cond_pred["bonds"], null_pred["bonds"], cfg_gamma
                )
                pred_coords = (
                    cond_pred["coords"]
                    if cfg_gamma >= 0.5  # noqa: PLR2004
                    else null_pred["coords"]
                )
                pred = {
                    "coords": pred_coords,
                    "coord_vel": coord_vel,
                    "atomics": atomics,
                    "bonds": bonds,
                    "mask": curr["mask"],
                }
            else:
                chosen = cond_pred if use_cond else null_pred
                assert chosen is not None
                pred = chosen

            curr = self.integrator.step(
                curr,
                pred,
                times.to(step_dev),
                step,
                coord_vel=pred["coord_vel"],
            )
            times = times + step

        if snapshot_every is not None:
            return pred, snapshots
        return pred

    def generate_multi_cond(
        self,
        prior: dict[str, torch.Tensor],
        enc_cond_a: torch.Tensor | None,
        cond_a_mask: torch.Tensor | None,
        enc_cond_b: torch.Tensor | None,
        cond_b_mask: torch.Tensor | None,
        ada_latents: torch.Tensor,
        n_steps: int,
        step_strategy: str = "decay",
        negate_b: bool = False,
        cfg_gamma: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Two-condition pos_pos (`0.5, 0.5`) or pos_neg (`1.5, -0.5`)."""
        dev = self.runtime_device
        times = torch.zeros(prior["coords"].size(0), device=dev)
        step_sizes = self._create_step_sizes(n_steps, step_strategy)

        use_uncond = cfg_gamma != 1.0
        null_ada_ls = (
            self.null_ada_latents(prior["coords"].size(0), dev)
            if use_uncond
            else None
        )
        gamma = 1.5 if negate_b else 0.5
        step_dev = torch.device("cpu") if dev.type == "mps" else dev
        curr = {k: v.clone().to(step_dev) for k, v in prior.items()}
        pred: dict[str, torch.Tensor] = {}

        for step in step_sizes:
            device_curr = {k: v.to(dev) for k, v in curr.items()}
            pred_uncond = (
                self._model_pred(device_curr, times, None, None, null_ada_ls)
                if use_uncond
                else None
            )
            pred_a = self._model_pred(
                device_curr, times, enc_cond_a, cond_a_mask, ada_latents
            )
            pred_b = self._model_pred(
                device_curr, times, enc_cond_b, cond_b_mask, ada_latents
            )

            coord_vel = self._cfg_combine_continuous(
                pred_a["coord_vel"], pred_b["coord_vel"], gamma
            )
            atomics = self._cfg_combine_discrete(
                pred_a["atomics"], pred_b["atomics"], gamma
            )
            bonds = self._cfg_combine_discrete(
                pred_a["bonds"], pred_b["bonds"], gamma
            )

            if cfg_gamma != 1.0:
                assert pred_uncond is not None
                coord_vel = self._cfg_combine_continuous(
                    coord_vel, pred_uncond["coord_vel"], cfg_gamma
                )
                atomics = self._cfg_combine_discrete(
                    atomics, pred_uncond["atomics"], cfg_gamma
                )
                bonds = self._cfg_combine_discrete(
                    bonds, pred_uncond["bonds"], cfg_gamma
                )

            pred = {
                "coords": pred_a["coords"],
                "coord_vel": coord_vel,
                "atomics": atomics,
                "bonds": bonds,
                "mask": curr["mask"],
            }
            curr = self.integrator.step(
                curr, pred, times.to(step_dev), step, coord_vel=coord_vel
            )
            times = times + step

        return pred

    def generate_multi_pocket(
        self,
        prior: dict[str, torch.Tensor],
        on_pocket: dict[str, Any],
        off_pockets: list[dict[str, Any]],
        ada_latents: torch.Tensor,
        n_steps: int,
        step_strategy: str = "decay",
        neg_weight: float = 0.5,
        reduce: str = "mean",
        cfg_gamma: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """On-target pocket vs off-target pockets contrastive sampling."""
        enc_on = self.encode_pocket(on_pocket)
        mask_on = on_pocket["proteins"]["mask"]
        enc_offs = [self.encode_pocket(pkt) for pkt in off_pockets]
        mask_offs = [pkt["proteins"]["mask"] for pkt in off_pockets]
        return self.generate_multi_latent(
            prior,
            enc_on,
            mask_on,
            enc_offs,
            mask_offs,
            ada_latents,
            n_steps,
            step_strategy=step_strategy,
            neg_weight=neg_weight,
            reduce=reduce,
            cfg_gamma=cfg_gamma,
        )

    def generate_multi_latent(
        self,
        prior: dict[str, torch.Tensor],
        enc_on: torch.Tensor | None,
        mask_on: torch.Tensor | None,
        enc_offs: list[torch.Tensor | None],
        mask_offs: list[torch.Tensor | None],
        ada_latents: torch.Tensor,
        n_steps: int,
        step_strategy: str = "decay",
        neg_weight: float = 0.5,
        reduce: str = "mean",
        cfg_gamma: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Contrastive sampling from pre-encoded positive/negative latents."""
        return self.generate_multi_pos_neg(
            prior=prior,
            pos_latents=[enc_on],
            pos_masks=[mask_on],
            neg_latents=enc_offs,
            neg_masks=mask_offs,
            ada_latents=ada_latents,
            n_steps=n_steps,
            step_strategy=step_strategy,
            neg_weight=neg_weight,
            reduce=reduce,
            cfg_gamma=cfg_gamma,
        )

    def generate_multi_pos_neg(
        self,
        prior: dict[str, torch.Tensor],
        pos_latents: list[torch.Tensor | None],
        pos_masks: list[torch.Tensor | None],
        neg_latents: list[torch.Tensor | None],
        neg_masks: list[torch.Tensor | None],
        ada_latents: torch.Tensor,
        n_steps: int,
        step_strategy: str = "decay",
        neg_weight: float = 0.5,
        reduce: str = "mean",
        cfg_gamma: float = 1.0,
        pos_weights: list[float] | None = None,
    ) -> dict[str, torch.Tensor]:
        """General K-positive + M-negative compositional sampler."""
        if reduce not in {"mean", "sum"}:
            msg = f"reduce must be 'mean' or 'sum', got {reduce!r}"
            raise ValueError(msg)
        if len(pos_latents) == 0:
            msg = (
                "generate_multi_pos_neg needs at least one "
                "positive conditioner."
            )
            raise ValueError(msg)

        dev = self.runtime_device
        times = torch.zeros(prior["coords"].size(0), device=dev)
        step_sizes = self._create_step_sizes(n_steps, step_strategy)

        use_uncond = cfg_gamma != 1.0
        null_ada_ls = (
            self.null_ada_latents(prior["coords"].size(0), dev)
            if use_uncond
            else None
        )

        n_pos = len(pos_latents)
        if pos_weights is None:
            weights = [1.0 / n_pos] * n_pos
        else:
            if len(pos_weights) != n_pos:
                msg = (
                    f"pos_weights must have {n_pos} entries, "
                    f"got {len(pos_weights)}"
                )
                raise ValueError(msg)
            total = float(sum(pos_weights))
            weights = [float(w) / total for w in pos_weights]

        k_neg = len(neg_latents)
        norm = k_neg if (reduce == "mean" and k_neg > 0) else 1
        step_dev = torch.device("cpu") if dev.type == "mps" else dev
        curr = {key: val.clone().to(step_dev) for key, val in prior.items()}
        pred: dict[str, torch.Tensor] = {}

        for step in step_sizes:
            device_curr = {key: val.to(dev) for key, val in curr.items()}
            pred_uncond = (
                self._model_pred(device_curr, times, None, None, null_ada_ls)
                if use_uncond
                else None
            )
            preds_pos = [
                self._model_pred(device_curr, times, e, m, ada_latents)
                for e, m in zip(pos_latents, pos_masks, strict=True)
            ]
            preds_neg = [
                self._model_pred(device_curr, times, e, m, ada_latents)
                for e, m in zip(neg_latents, neg_masks, strict=True)
            ]

            pos_vel = torch.zeros_like(preds_pos[0]["coord_vel"])
            pos_atom = torch.ones_like(preds_pos[0]["atomics"])
            pos_bond = torch.ones_like(preds_pos[0]["bonds"])
            for w, p in zip(weights, preds_pos, strict=True):
                pos_vel = pos_vel + (w * p["coord_vel"])
                pos_atom = pos_atom * torch.pow(
                    p["atomics"].clamp(min=1e-10), w
                )
                pos_bond = pos_bond * torch.pow(p["bonds"].clamp(min=1e-10), w)

            coord_vel, atomics, bonds = pos_vel, pos_atom, pos_bond
            for pred_neg in preds_neg:
                scale = neg_weight / norm
                coord_vel = coord_vel + scale * (
                    pos_vel - pred_neg["coord_vel"]
                )
                atom_ratio = pos_atom / pred_neg["atomics"].clamp(min=1e-10)
                bond_ratio = pos_bond / pred_neg["bonds"].clamp(min=1e-10)
                atomics = atomics * torch.pow(atom_ratio, scale)
                bonds = bonds * torch.pow(bond_ratio, scale)

            if cfg_gamma != 1.0:
                assert pred_uncond is not None
                coord_vel = self._cfg_combine_continuous(
                    coord_vel, pred_uncond["coord_vel"], cfg_gamma
                )
                atomics = self._cfg_combine_discrete(
                    atomics, pred_uncond["atomics"], cfg_gamma
                )
                bonds = self._cfg_combine_discrete(
                    bonds, pred_uncond["bonds"], cfg_gamma
                )

            pred = {
                "coords": preds_pos[0]["coords"],
                "coord_vel": coord_vel,
                "atomics": atomics,
                "bonds": bonds,
                "mask": curr["mask"],
            }
            curr = self.integrator.step(
                curr, pred, times.to(step_dev), step, coord_vel=coord_vel
            )
            times = times + step

        return pred

    def _model_pred(
        self,
        curr: dict[str, torch.Tensor],
        times: torch.Tensor,
        cond_tokens: torch.Tensor | None,
        cond_mask: torch.Tensor | None,
        ada_latents: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Single network evaluation returning fp64 discrete probabilities."""
        dev = self.runtime_device
        step_dev = torch.device("cpu") if dev.type == "mps" else dev
        assert ada_latents is not None

        with torch.inference_mode():
            coords, type_logits, bond_logits = self(
                curr,
                ada_latents,
                times,
                cond_latents=cond_tokens,
                cond_mask=cond_mask,
                training=False,
            )
            coord_vel = coords - curr["coords"]
            type_probs = F.softmax(
                type_logits.to(step_dev).to(torch.float64), dim=-1
            )
            bond_probs = F.softmax(
                bond_logits.to(step_dev).to(torch.float64), dim=-1
            )
            return {
                "coords": coords.to(step_dev),
                "coord_vel": coord_vel.to(step_dev),
                "atomics": type_probs.to(step_dev),
                "bonds": bond_probs.to(step_dev),
                "mask": curr["mask"].to(step_dev),
            }

    @staticmethod
    def _create_step_sizes(n_steps: int, step_strategy: str) -> list[float]:
        if step_strategy == "constant":
            time_points = np.linspace(0, 0.999, n_steps + 1).tolist()
        elif step_strategy == "decay":
            time_points = (1 - np.geomspace(0.01, 0.999, n_steps + 1)).tolist()
            time_points.reverse()
        else:
            msg = f"Unknown ODE integration step size {step_strategy!r}"
            raise ValueError(msg)
        return [
            float(t1 - t0)
            for t0, t1 in zip(time_points[:-1], time_points[1:], strict=True)
        ]

    @staticmethod
    def _cfg_combine_continuous(
        cond_vel: torch.Tensor, null_vel: torch.Tensor, cfg_gamma: float
    ) -> torch.Tensor:
        return (cond_vel * cfg_gamma) + ((1 - cfg_gamma) * null_vel)

    @staticmethod
    def _cfg_combine_discrete(
        cond_pred: torch.Tensor, null_pred: torch.Tensor, cfg_gamma: float
    ) -> torch.Tensor:
        cond_pred_pow = torch.pow(cond_pred.clamp(min=1e-10), cfg_gamma)
        null_pred_pow = torch.pow(null_pred.clamp(min=1e-10), 1 - cfg_gamma)
        return cond_pred_pow * null_pred_pow
