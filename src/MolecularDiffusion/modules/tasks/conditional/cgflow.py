"""CGFlow / 3DSynthFlow task, factory, and pocket generator.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``). Three objects following
the platform layout (``docs/adding_new_models.md``):

* :class:`CGFlowTask` -- duck-typed Task (§2.1) around
  :class:`~MolecularDiffusion.modules.models.cgflow.PosePrediction`, supporting
  AR compositional flow-matching training (``ARMolecularCFM``), pose-prediction
  sampling (``mode="pose"``), and 3DSynthFlow synthesis co-design
  (``mode="synth"``).
* :class:`CGFlowTaskFactory` (aliased ``ModelTaskFactory``) -- Hydra target for
  ``configs/tasks/diffusion_cgflow.yaml`` (seams S1, S2 ``train_set``, S7
  ``generation_time_keys``, S20 ``model.T``).
* :class:`CGFlowPocketGenerator` -- thin :class:`PocketGenerator` subclass
  (seam S12): hooks only, **no ``run()`` loop**. Reads pockets from a converted
  ASE db (or CrossDocked2020 PDB + ``center_info.csv``) and writes ``.sdf``
  files preserving explicit bonds, formal charges, and ``synthesis_route``.
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from MolecularDiffusion.data.integrations.cgflow_data import (
    CGFlowDataset,
    cgflow_collate,
)
from MolecularDiffusion.modules.models.cgflow.inference import (
    CGFlowInference,
    SynthFlow3DInference,
)
from MolecularDiffusion.modules.models.cgflow.model import (
    LigandDecoderConfig,
    PosePrediction,
    calc_coord_loss,
    calc_distance_loss,
)
from MolecularDiffusion.modules.models.cgflow.pocket import (
    PocketEncoderConfig,
    load_pocket_from_pdb,
)
from MolecularDiffusion.modules.models.cgflow.reaction import (
    mols_from_batch,
)
from MolecularDiffusion.modules.models.cgflow.vocab import (
    ATOM_VOCAB,
    ATOMS,
    CHARGES,
    ConditionBatch,
    LigandBatch,
    LigandTensor,
    PocketBatch,
)
from MolecularDiffusion.modules.tasks.conditional.diffsbdd import (
    LigandPocketSizePrior,
)
from MolecularDiffusion.modules.tasks.conditional.pocket_generator import (
    PocketGenerator,
)

logger = logging.getLogger(__name__)


def _to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    return obj


class CGFlowTask(nn.Module):
    """Task contract (§2.1) around :class:`PosePrediction` + optional 3DSynthFlow."""

    def __init__(  # noqa: PLR0913
        self,
        model: PosePrediction,
        atom_vocab: list[str] | None = None,
        loss_fn: str = "huber",
        dist_loss_weight: float = 1.0,
        self_condition: bool = True,
        prior_std: float = 3.0,
        max_num_cuts: int = 2,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
        gfn_ckpt_path: str | None = None,
        env_dir: str | None = None,
        temperature: Sequence[float] = (16.0, 64.0),
        subsampling_ratio: float = 0.1,
        max_nodes: int = 40,
        use_predicted_pose: bool = True,
        ref_complexes: list[dict[str, Any]] | None = None,
        size_histogram: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        # Attribute name must remain `model` for seam S20 (model.T).
        self.model = model
        self.atom_vocab = list(atom_vocab) if atom_vocab else list(ATOMS)
        self.loss_fn = loss_fn
        self.dist_loss_weight = float(dist_loss_weight)
        self.self_condition = bool(self_condition)
        self.prior_std = float(prior_std)
        self.max_num_cuts = int(max_num_cuts)
        self.t_per_ar_action = float(t_per_ar_action)
        self.max_interp_time = float(max_interp_time)

        # Optional 3DSynthFlow inference configuration (lazy-initialized).
        self.gfn_ckpt_path = gfn_ckpt_path
        self.env_dir = env_dir
        self.temperature = (float(temperature[0]), float(temperature[1]))
        self.subsampling_ratio = float(subsampling_ratio)
        self.max_nodes = int(max_nodes)
        self.use_predicted_pose = bool(use_predicted_pose)
        self._synth_infer: SynthFlow3DInference | None = None

        self.prop_dist_model = None
        self.split = "train"
        self.ref_complexes = list(ref_complexes or [])
        self.last_rdmols: list[Any] = []
        self.last_routes: list[str] = []
        self._node_dist_override: LigandPocketSizePrior | None = None

        if size_histogram is None:
            size_histogram = torch.ones((61, 161), dtype=torch.float32)
        self.register_buffer("size_histogram", size_histogram)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        key = prefix + "size_histogram"
        if key in state_dict:
            incoming = state_dict[key]
            if (
                isinstance(incoming, torch.Tensor)
                and self.size_histogram.shape != incoming.shape
            ):
                self.size_histogram = torch.empty_like(
                    incoming,
                    device=self.size_histogram.device,
                    dtype=self.size_histogram.dtype,
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def node_dist_model(self) -> LigandPocketSizePrior:
        if self._node_dist_override is not None:
            return self._node_dist_override
        return LigandPocketSizePrior(self.size_histogram)

    @node_dist_model.setter
    def node_dist_model(self, value: Any) -> None:
        self._node_dist_override = value

    @property
    def n_node_dist(self) -> dict[int, float]:
        return self.node_dist_model.n_node_dist

    # -- training & evaluation ----------------------------------------- #

    def forward(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        device = self.device
        batch = _to_device(batch, device)

        pocket = PocketBatch(**batch["pocket_mol"])
        pocket_emb = self.model.encode(pocket)

        label_lig = LigandBatch(**batch["masked_ligand_mol"])
        interp_lig: LigandBatch = label_lig.copy_with(coords=batch["xt"])  # type: ignore[assignment]

        rel_times = batch["rel_times"]
        gen_times = batch["gen_times"]
        t_exp = batch["time"].unsqueeze(1).expand_as(rel_times)
        time_cond = torch.stack([t_exp, rel_times, gen_times], dim=-1)
        self_cond = torch.zeros_like(interp_lig.coords)
        condition = ConditionBatch(time_cond, self_cond, interp_lig.mask)

        if self.self_condition and self.training and torch.rand(1).item() > 0.5:
            with torch.no_grad():
                sc_coords = self.model.decode(
                    interp_lig, condition, pocket_embedding=pocket_emb
                )
            condition.self_cond = sc_coords

        pred_coords = self.model.decode(
            interp_lig, condition, pocket_embedding=pocket_emb
        )
        mask = label_lig.mask.bool()
        pred_pos = pred_coords[mask]
        true_pos = label_lig.coords[mask]

        finite = pred_pos.isfinite().all(-1)
        if not finite.all():
            if not finite.any():
                zero = (true_pos * 0.0).mean()
                return zero, {"loss": zero.detach(), "coord_loss": zero.detach()}
            pred_pos, true_pos = pred_pos[finite], true_pos[finite]

        coord_loss = calc_coord_loss(pred_pos, true_pos, loss_fn=self.loss_fn)
        stats: dict[str, torch.Tensor] = {"coord_loss": coord_loss.detach()}
        loss = coord_loss

        if self.dist_loss_weight > 0.0:
            dist_loss = calc_distance_loss(
                pred_coords,
                label_lig.coords,
                label_lig.adjacency,
                n_hops=3,
                loss_fn=self.loss_fn,
            )
            stats["dist_loss"] = dist_loss.detach()
            loss = loss + self.dist_loss_weight * dist_loss

        stats["loss"] = loss.detach()
        return loss, stats

    def predict_and_target(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss, _ = self.forward(batch)
        pred = loss.detach().reshape(1)
        return pred, torch.zeros_like(pred)

    def evaluate(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        return {"val_loss": pred.mean()}

    # -- sampling ------------------------------------------------------ #

    def _get_synth_infer(self) -> SynthFlow3DInference:
        if self._synth_infer is None:
            if not self.gfn_ckpt_path or not self.env_dir:
                raise ValueError(
                    "mode='synth' requires both tasks.gfn_ckpt_path and "
                    "tasks.env_dir (prepared building-block environment)."
                )
            self._synth_infer = SynthFlow3DInference(
                pose_model=self.model,
                gfn_ckpt_path=self.gfn_ckpt_path,
                env_dir=self.env_dir,
                prior_std=self.prior_std,
                max_num_cuts=self.max_num_cuts,
                t_per_ar_action=self.t_per_ar_action,
                max_interp_time=self.max_interp_time,
                subsampling_ratio=self.subsampling_ratio,
                max_nodes=self.max_nodes,
                use_predicted_pose=self.use_predicted_pose,
                temperature=self.temperature,
            )
        return self._synth_infer

    def _reference_batch(self, n: int) -> dict[str, Any]:
        if not self.ref_complexes:
            raise ValueError(
                "CGFlowTask.sample() needs a pocket batch (via "
                "gen_cgflow_pocket) or train_set reference complexes."
            )
        picked = [
            self.ref_complexes[i % len(self.ref_complexes)] for i in range(n)
        ]
        return cgflow_collate(picked)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int | None = None,
        nodesxsample: torch.Tensor | None = None,
        num_steps: int | None = None,
        batch: dict[str, Any] | None = None,
        mode: str | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample 3D ligands in ``mode='pose'`` or ``mode='synth'``."""
        run_mode = mode if mode in {"pose", "synth"} else "pose"
        if batch is None:
            n = batch_size or (
                len(nodesxsample) if nodesxsample is not None else 1
            )
            batch = self._reference_batch(int(n))

        device = self.device
        was_training = self.model.training
        self.model.eval()
        try:
            batch_dev = _to_device(batch, device)
            pocket = PocketBatch(**batch_dev["pocket_mol"])
            centers = batch_dev.get(
                "pocket_center",
                torch.zeros((pocket.batch_size, 3), device=device),
            )
            steps = (
                int(num_steps) if num_steps is not None else int(self.model.T)
            )

            if run_mode == "synth":
                synth = self._get_synth_infer()
                all_mols: list[Any] = []
                all_routes: list[str] = []
                # Group identical consecutive pockets or run per item.
                bsz = pocket.batch_size
                names = batch.get("name", [f"p{i}" for i in range(bsz)])
                if len(set(names)) == 1:
                    mols, routes = synth.sample_for_pocket(
                        pocket, n=bsz, center=centers[0], num_steps=steps
                    )
                    all_mols.extend(mols)
                    all_routes.extend(routes)
                else:
                    for i in range(bsz):
                        p_i = PocketBatch.from_tensors([pocket[i]])
                        mols, routes = synth.sample_for_pocket(
                            p_i, n=1, center=centers[i], num_steps=steps
                        )
                        all_mols.extend(mols)
                        all_routes.extend(routes)
                self.last_rdmols = all_mols
                self.last_routes = all_routes
                return self._pad_from_rdmols(all_mols, device)

            # mode == "pose"
            ligand = LigandBatch(**batch_dev["ligand_mol"])
            pose_infer = CGFlowInference(
                self.model,
                prior_std=self.prior_std,
                max_num_cuts=self.max_num_cuts,
                t_per_ar_action=self.t_per_ar_action,
                max_interp_time=self.max_interp_time,
            )
            gen_times = batch_dev.get("gen_times")
            if gen_times is not None and gen_times.shape != ligand.atoms.shape:
                gen_times = None
            pred_lig = pose_infer.sample_pose(
                pocket, ligand, gen_times=gen_times, num_steps=steps
            )
            # Shift coordinates back to input pocket frame.
            shifted_coords = pred_lig.coords + centers.unsqueeze(1)
            pred_shifted: LigandBatch = pred_lig.copy_with(coords=shifted_coords)  # type: ignore[assignment]
            self.last_rdmols = mols_from_batch(pred_shifted, sanitise=True)
            self.last_routes = [""] * len(self.last_rdmols)
            return self._pad_from_ligand_batch(pred_shifted, device)
        finally:
            self.model.train(was_training)

    def _pad_from_ligand_batch(
        self, batch: LigandBatch, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        one_hot = F.one_hot(
            batch.atoms.long().clamp(0, len(self.atom_vocab) - 1),
            num_classes=len(self.atom_vocab),
        ).float()
        charge_lut = torch.tensor(CHARGES, dtype=torch.float32, device=device)
        charges = charge_lut[batch.charges.long().clamp(0, len(CHARGES) - 1)]
        mask = batch.mask.float()
        one_hot = one_hot * mask.unsqueeze(-1)
        charges = charges * mask
        coords = batch.coords * mask.unsqueeze(-1)
        return one_hot, charges, coords, mask

    def _pad_from_rdmols(
        self, mols: list[Any], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = len(mols)
        max_n = max((m.GetNumAtoms() for m in mols), default=1)
        max_n = max(max_n, 1)
        n_cls = len(self.atom_vocab)
        unk = n_cls - 1
        one_hot = torch.zeros((bsz, max_n, n_cls), dtype=torch.float32)
        charges = torch.zeros((bsz, max_n), dtype=torch.float32)
        coords = torch.zeros((bsz, max_n, 3), dtype=torch.float32)
        mask = torch.zeros((bsz, max_n), dtype=torch.float32)
        for i, mol in enumerate(mols):
            n = mol.GetNumAtoms()
            conf = mol.GetConformer()
            pos = np.asarray(conf.GetPositions(), dtype=np.float32)
            for j, atom in enumerate(mol.GetAtoms()):
                idx = ATOM_VOCAB.get(atom.GetSymbol(), unk)
                one_hot[i, j, idx] = 1.0
                charges[i, j] = float(atom.GetFormalCharge())
            coords[i, :n] = torch.from_numpy(pos)
            mask[i, :n] = 1.0
        return (
            one_hot.to(device),
            charges.to(device),
            coords.to(device),
            mask.to(device),
        )


class CGFlowTaskFactory:
    """Hydra factory for ``configs/tasks/diffusion_cgflow.yaml``."""

    #: Seam S7: generate-time overrides merged into checkpoint build config.
    generation_time_keys = (
        "sampling_steps",
        "sdf_output_path",
        "gfn_ckpt_path",
        "env_dir",
        "temperature",
        "subsampling_ratio",
        "max_nodes",
        "use_predicted_pose",
    )

    def __init__(  # noqa: PLR0913
        self,
        task_type: str = "diffusion_cgflow",
        # --- Pocket encoder (ResidueEncoder) ---
        pocket_encoder_type: str = "ResidueEncoder",
        pocket_d_inv: int = 384,
        pocket_d_equi: int = 96,
        pocket_d_edge: int = 128,
        pocket_n_layers: int = 4,
        pocket_n_attn_heads: int = 64,
        pocket_d_message: int = 128,
        pocket_d_message_ff: int = 256,
        pocket_fixed_equi: bool = False,
        # --- Ligand decoder (LigandDecoderV3) ---
        ligand_d_inv: int = 384,
        ligand_d_equi: int = 96,
        ligand_d_edge: int = 128,
        ligand_n_layers: int = 8,
        ligand_n_attn_heads: int = 64,
        ligand_d_message: int = 128,
        ligand_d_message_ff: int = 256,
        time_cond_dim: int = 3,
        self_cond: bool = True,
        max_num_atoms: int | None = 60,
        eps: float = 1e-3,
        # --- Flow matching & objective ---
        loss_fn: str = "huber",
        dist_loss_weight: float = 1.0,
        prior_std: float = 3.0,
        max_num_cuts: int = 2,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
        sampling_steps: int = 50,
        diffusion_steps: int | None = None,
        # --- Optional 3DSynthFlow inference ---
        gfn_ckpt_path: str | None = None,
        env_dir: str | None = None,
        temperature: Sequence[float] = (16.0, 64.0),
        subsampling_ratio: float = 0.1,
        max_nodes: int = 40,
        use_predicted_pose: bool = True,
        sdf_output_path: str | None = None,  # noqa: ARG002
        # --- Training-time reference pockets & vocab ---
        n_ref_complexes: int = 8,
        atom_vocab: list[str] | None = None,
        train_set: Any = None,
        **kwargs: Any,  # noqa: ARG002 - node_feature* injected by cli/train.py
    ) -> None:
        self.task_type = task_type
        self.atom_vocab = list(atom_vocab) if atom_vocab else list(ATOMS)
        self.condition_names: list[str] = []
        self.train_set = train_set
        self.n_ref_complexes = int(n_ref_complexes)

        eff_steps = (
            int(diffusion_steps)
            if diffusion_steps is not None
            else int(sampling_steps)
        )
        self.pocket_encoder_type = pocket_encoder_type
        self.pocket_cfg = PocketEncoderConfig(
            d_equi=pocket_d_equi,
            d_inv=pocket_d_inv,
            d_edge=pocket_d_edge,
            n_layers=pocket_n_layers,
            n_attn_heads=pocket_n_attn_heads,
            d_message=pocket_d_message,
            d_message_ff=pocket_d_message_ff,
            fixed_equi=pocket_fixed_equi,
            eps=eps,
        )
        self.ligand_cfg = LigandDecoderConfig(
            d_equi=ligand_d_equi,
            d_inv=ligand_d_inv,
            d_edge=ligand_d_edge,
            n_layers=ligand_n_layers,
            n_attn_heads=ligand_n_attn_heads,
            d_message=ligand_d_message,
            d_message_ff=ligand_d_message_ff,
            d_pocket_inv=pocket_d_inv,
            d_pocket_equi=pocket_d_equi,
            time_cond_dim=time_cond_dim,
            self_cond=self_cond,
            max_num_atoms=max_num_atoms,
            eps=eps,
        )
        self.sampling_steps = eff_steps
        self.task_kwargs: dict[str, Any] = {
            "loss_fn": loss_fn,
            "dist_loss_weight": dist_loss_weight,
            "self_condition": self_cond,
            "prior_std": prior_std,
            "max_num_cuts": max_num_cuts,
            "t_per_ar_action": t_per_ar_action,
            "max_interp_time": max_interp_time,
            "gfn_ckpt_path": gfn_ckpt_path,
            "env_dir": env_dir,
            "temperature": temperature,
            "subsampling_ratio": subsampling_ratio,
            "max_nodes": max_nodes,
            "use_predicted_pose": use_predicted_pose,
        }
        self.task: CGFlowTask | None = None

    def build(self) -> CGFlowTask:
        model = PosePrediction.from_configs(
            self.pocket_cfg,
            self.ligand_cfg,
            pocket_encoder_type=self.pocket_encoder_type,
            sampling_steps=self.sampling_steps,
        )
        model.init_xavier()

        ref_complexes: list[dict[str, Any]] = []
        size_hist: torch.Tensor | None = None
        if self.train_set is not None and isinstance(
            self.train_set, CGFlowDataset
        ):
            n_ref = min(self.n_ref_complexes, len(self.train_set))
            ref_complexes = [self.train_set[i] for i in range(n_ref)]
            size_hist = self.train_set.size_histogram

        self.task = CGFlowTask(
            model=model,
            atom_vocab=self.atom_vocab,
            ref_complexes=ref_complexes,
            size_histogram=size_hist,
            **self.task_kwargs,
        )
        return self.task


ModelTaskFactory = CGFlowTaskFactory


def _mol_block(mol: Any) -> str:
    from rdkit import Chem  # noqa: PLC0415

    try:
        return Chem.MolToMolBlock(mol, kekulize=True)
    except Exception:  # noqa: BLE001
        return Chem.MolToMolBlock(mol, kekulize=False)


class CGFlowPocketGenerator(PocketGenerator):
    """Thin :class:`PocketGenerator` subclass (seam S12) for CGFlow / 3DSynthFlow.

    Supports ``mode="pose"`` (CGFlow 3D pose prediction for stored ligands) and
    ``mode="synth"`` (3DSynthFlow de novo synthesizable ligand + route design).
    Pockets may be supplied either as a converted ASE ``.db`` or as a
    CrossDocked2020 ``center_info.csv`` paired with ``protein_dir``.
    """

    tag = "cgflow"
    db_required_msg = (
        "interference.pocket_db is required: point it at a converted CGFlow "
        "ASE db (docs/model_integrations/cgflow/data/cgflow_smoke.db) or a "
        "CrossDocked2020 center_info CSV."
    )

    def __init__(  # noqa: PLR0913
        self,
        task: Any,
        pocket_db: str | None = None,
        protein_dir: str | None = None,
        pocket_index: int = 0,
        pocket_count: int = 1,
        num_generate: int = 20,
        batch_size: int = 4,
        num_steps: int | None = None,
        mol_size: list | None = None,
        mode: str = "pose",
        sdf_output_path: str | None = None,
        output_path: str = "generated_cgflow",
        seed: int = 42,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            task,
            pocket_db=pocket_db,
            pocket_index=pocket_index,
            num_generate=num_generate,
            batch_size=batch_size,
            num_steps=num_steps,
            mol_size=mol_size,
            output_path=output_path,
            seed=seed,
            device=device,
            **kwargs,
        )
        if mode not in {"pose", "synth"}:
            raise ValueError(f"mode must be 'pose' or 'synth', got {mode!r}")
        if batch_size < 1 or pocket_count < 1:
            raise ValueError("batch_size and pocket_count must be >= 1")
        if pocket_count > 1 and num_generate != pocket_count:
            raise ValueError(
                f"pocket_count={pocket_count} samples one ligand per pocket: "
                f"num_generate must equal it (got {num_generate})"
            )
        self.protein_dir = protein_dir
        self.pocket_count = pocket_count
        self.mode = mode
        self.sdf_output_path = sdf_output_path or output_path
        self._cursor = 0
        self._rows: list[int] = []
        self._per_target: dict[str, int] = {}
        self._failed: list[str] = []

    def _load_csv_pockets(self, csv_path: Path) -> list[dict[str, Any]]:
        """Load pockets from a CrossDocked2020 center_info CSV + protein_dir."""
        pdir = (
            Path(self.protein_dir)
            if self.protein_dir
            else csv_path.parent.parent / "protein" / "test"
        )
        rows_raw: list[dict[str, str]] = []
        with csv_path.open() as fh:
            for row in csv.DictReader(fh):
                rows_raw.append(row)
        stop = self.pocket_index + self.pocket_count
        if stop > len(rows_raw):
            raise ValueError(
                f"pocket rows [{self.pocket_index}, {stop}) exceed CSV "
                f"({len(rows_raw)} rows): {csv_path}"
            )
        items: list[dict[str, Any]] = []
        for r in rows_raw[self.pocket_index : stop]:
            key = r.get("key") or r.get("name") or r.get("pdb") or ""
            pdb_name = key if key.endswith(".pdb") else f"{key}.pdb"
            pdb_path = pdir / pdb_name
            if not pdb_path.is_file():
                # Try matching stem prefix.
                matches = list(pdir.glob(f"{Path(key).stem}*.pdb"))
                if not matches:
                    raise FileNotFoundError(f"Pocket PDB not found: {pdb_path}")
                pdb_path = matches[0]
            center = np.array(
                [float(r["x"]), float(r["y"]), float(r["z"])], dtype=np.float32
            )
            pk_tensor, center_arr = load_pocket_from_pdb(
                pdb_path, center=center, cutoff=15.0, extract=True
            )
            dummy_lig = LigandTensor(
                atoms=torch.zeros(1, dtype=torch.int64),
                charges=torch.zeros(1, dtype=torch.int64),
                attachments=torch.zeros(1, dtype=torch.bool),
                adjacency=torch.zeros((1, 1), dtype=torch.int64),
                coords=torch.zeros((1, 3), dtype=torch.float32),
            )
            items.append(
                {
                    "name": Path(pdb_path).stem,
                    "pocket_mol": pk_tensor,
                    "ligand_mol": dummy_lig,
                    "masked_ligand_mol": dummy_lig,
                    "x0": dummy_lig.coords.clone(),
                    "xt": dummy_lig.coords.clone(),
                    "time": 0.0,
                    "gen_times": torch.zeros(1, dtype=torch.float32),
                    "rel_times": torch.zeros(1, dtype=torch.float32),
                    "pocket_center": torch.from_numpy(center_arr),
                }
            )
        return items

    def _pocket(self) -> dict[str, Any]:
        self._cursor = 0
        self._per_target = {}
        self._failed = []
        assert self.pocket_db is not None
        p_path = Path(self.pocket_db)
        if p_path.suffix.lower() == ".csv":
            items = self._load_csv_pockets(p_path)
            return {"name": items[0]["name"], "items": items}

        ds = CGFlowDataset(
            self.pocket_db,
            stage="eval",
            rotate=False,
            zero_com="ligand",
            center_noise=0.0,
        )
        stop = self.pocket_index + self.pocket_count
        if stop > len(ds):
            raise ValueError(
                f"pocket rows [{self.pocket_index}, {stop}) exceed the db "
                f"({len(ds)} rows): {self.pocket_db}"
            )
        items = [ds[i] for i in range(self.pocket_index, stop)]
        return {"name": items[0]["name"], "items": items}

    def _repeat(self, item: dict[str, Any], n: int) -> dict[str, Any]:
        items = item["items"]
        self._rows = [(self._cursor + i) % len(items) for i in range(n)]
        self._cursor += n
        return cgflow_collate([items[r] for r in self._rows])

    def _pick_sizes(
        self, batch: dict[str, Any], n: int
    ) -> torch.Tensor | None:
        if self.mode == "pose":
            return batch["ligand_mol"]["mask"].sum(dim=-1).long()
        return self._sizes(n)

    def _sample_kwargs(self, item: dict[str, Any], n: int) -> dict[str, Any]:  # noqa: ARG002
        return {"mode": self.mode}

    def _after_batch(self, item: dict[str, Any], written: int, n: int) -> None:  # noqa: ARG002
        os.makedirs(self.sdf_output_path, exist_ok=True)
        routes = getattr(self.task, "last_routes", []) or [
            ""
        ] * len(self.task.last_rdmols)
        for row, mol, route in zip(
            self._rows, self.task.last_rdmols, routes, strict=False
        ):
            target = item["items"][row]["name"]
            k = self._per_target.get(target, 0)
            self._per_target[target] = k + 1
            stem = f"{target}_{k}"
            try:
                if mol is None or mol.GetNumAtoms() == 0:
                    raise ValueError("empty or unsanitizable molecule")
                block = _mol_block(mol)
                body = block.split("\n", 1)[1]
                prop_block = (
                    f">  <synthesis_route>\n{route}\n\n" if route else ""
                )
                with open(
                    os.path.join(self.sdf_output_path, f"{stem}.sdf"), "w"
                ) as fh:
                    fh.write(f"{stem}\n{body}{prop_block}$$$$\n")
            except Exception as exc:  # noqa: BLE001
                self._failed.append(f"{stem}\t{type(exc).__name__}: {exc}")
        if self._failed:
            with open(
                os.path.join(self.sdf_output_path, "failed.txt"), "w"
            ) as fh:
                fh.write("\n".join(self._failed) + "\n")

    def _start(self, item: dict[str, Any]) -> None:
        print(
            f"[{self.tag}] mode={self.mode}, {len(item['items'])} pocket(s) "
            f"from row {self.pocket_index} (first: '{item['name']}'), "
            f"generating {self.num_generate} ligands"
        )

    def _summary(self, written: int, attempts: int) -> None:  # noqa: ARG002
        print(
            f"[{self.tag}] wrote {written} ligands to {self.output_path} "
            f"(SDFs in {self.sdf_output_path})"
        )


__all__ = [
    "CGFlowPocketGenerator",
    "CGFlowTask",
    "CGFlowTaskFactory",
    "ModelTaskFactory",
]
