"""LDDM task: pocket-conditioned, mask-trained 3D ligand diffusion.

Ported from LPDI-EPFL/lddm @ b561661d (``lddm/model/lightning.py``). Three
objects, mirroring the platform's usual layout:

* :class:`LDDMTask` -- the duck-typed Task (docs/adding_new_models.md 2.1)
  around :class:`~MolecularDiffusion.modules.models.lddm.LDDMModel`.
* :class:`LDDMTaskFactory` -- the ``_target_`` of
  ``configs/tasks/diffusion_lddm.yaml`` (seams S1, S2 ``train_set``, S7
  ``generation_time_keys``, S20 step count). Exported as
  ``ModelTaskFactory`` so the platform's usual ``.ModelTaskFactory`` target
  also resolves.
* :class:`LDDMPocketGenerator` -- a thin :class:`PocketGenerator` subclass
  (seam S12): hooks only, **no ``run()``**. It also carries a *set* of
  pockets (``pocket_count > 1``): ``_pocket`` returns the rows, ``_repeat``
  hands out the next ``n`` of them as one mixed-pocket batch, so one launch
  samples one ligand for each of up to 48 different targets without
  reloading the checkpoint.

Deviations from the generic contract:

* ``sample()`` takes the collated ``(ligand, pocket)`` pair as
  ``batch={"ligand":..., "pocket":...}``. Without a batch (the in-training
  generative callback) it draws pockets from ``ref_pockets`` -- a few
  training pockets stored on the task -- and designs de novo.
* Sampled coordinates come back in the input pocket's own frame.
* ``atom_vocab`` is the 10-element heavy-atom list. LDDM's 14 atom states
  (``NH``, ``N+``, ``O-``, ``NOATOM``) are collapsed for the ``.xyz`` the base
  loop writes; the full-fidelity molecule (explicit bonds, charges, explicit
  H on ``NH``) is :attr:`LDDMTask.last_rdmols`, which the generator writes as
  ``.sdf``.

Out of scope (integration plan): iterative ProgrammableGeneration /
SynthesizableGeneration wrappers, trajectory export, ``project_final``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from MolecularDiffusion.data.integrations.lddm_constants import (
    ATOM_CHARGE,
    NOATOM_IDX,
    XYZ_VOCAB,
)
from MolecularDiffusion.data.integrations.lddm_data import LDDMDataset
from MolecularDiffusion.data.integrations.lddm_data_utils import (
    collate_entity,
    empty_ligand,
    extract_substructure,
)
from MolecularDiffusion.modules.models.lddm.model import LDDMModel
from MolecularDiffusion.modules.tasks.conditional.diffsbdd import (
    LigandPocketSizePrior,
)
from MolecularDiffusion.modules.tasks.conditional.pocket_generator import (
    PocketGenerator,
)

logger = logging.getLogger(__name__)

INT_TYPE = torch.int64
FLOAT_TYPE = torch.float32

#: 14 LDDM atom states -> 10 heavy-atom classes of ``atom_vocab`` (NH, N+ -> N;
#: O- -> O). ``NOATOM`` never reaches the output.
_TO_XYZ = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 1, 2, 0]


def _to_device(d: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in d.items()}


class LDDMTask(nn.Module):
    """Task contract around :class:`LDDMModel`."""

    def __init__(
        self,
        model: LDDMModel,
        atom_vocab: list[str] | None = None,
        ref_pockets: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        # attribute name must stay `model`: cli/generate.py reaches for
        # task.model when reconciling diffusion_steps (it carries `.T`).
        self.model = model
        self.atom_vocab = list(atom_vocab) if atom_vocab else list(XYZ_VOCAB)
        self.prop_dist_model = None
        self.split = "train"
        self.ref_pockets = list(ref_pockets or [])
        self.last_rdmols: list[Any] = []
        self._node_dist_override: LigandPocketSizePrior | None = None

    # -- contract properties ------------------------------------------- #
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def node_dist_model(self) -> LigandPocketSizePrior:
        if self._node_dist_override is not None:
            return self._node_dist_override
        return LigandPocketSizePrior(self.model.size_histogram)

    @node_dist_model.setter
    def node_dist_model(self, value: Any) -> None:
        self._node_dist_override = value

    @property
    def n_node_dist(self) -> dict[int, float]:
        return self.node_dist_model.n_node_dist

    # -- training ------------------------------------------------------ #
    def forward(
        self, batch: dict[str, dict[str, Any]]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # upstream validates with dynamics.train() ("necessary to make
        # self-conditioning work", lightning.py:814); dropout is 0 so it is
        # otherwise a no-op.
        dyn = self.model.dynamics
        was_training = dyn.training
        dyn.train()
        try:
            loss, info = self.model.compute_loss(
                _to_device(batch["ligand"], self.device),
                _to_device(batch["pocket"], self.device),
            )
        finally:
            dyn.train(was_training)
        return loss, {"loss": loss.detach(), **info}

    def predict_and_target(
        self, batch: dict[str, dict[str, Any]]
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

    # -- generation ---------------------------------------------------- #
    def _reference_batch(self, n: int) -> dict[str, dict[str, Any]]:
        """``n`` de novo problems on cycled reference pockets."""
        if not self.ref_pockets:
            raise ValueError(
                "LDDMTask.sample() needs a pocket: pass batch={'ligand':..., "
                "'pocket':...} (interference: gen_lddm_pocket does) or build "
                "the task with a train_set so it keeps reference pockets."
            )
        pockets = [
            self.ref_pockets[i % len(self.ref_pockets)] for i in range(n)
        ]
        return {
            "ligand": collate_entity([empty_ligand() for _ in range(n)]),
            "pocket": collate_entity(
                [
                    {
                        k: v.clone() if torch.is_tensor(v) else v
                        for k, v in p.items()
                    }
                    for p in pockets
                ]
            ),
        }

    @torch.no_grad()
    def sample(
        self,
        batch_size: int | None = None,
        nodesxsample: torch.Tensor | None = None,
        num_steps: int | None = None,
        batch: dict[str, dict[str, Any]] | None = None,
        append_virtual: bool = True,
        **kwargs: Any,  # noqa: ARG002 - mode/n_frames from generic callers
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One ligand per (ligand, pocket) pair of ``batch``.

        ``nodesxsample`` is the number of *real* atoms per sample (``None``
        => the pocket-conditioned size prior). Returns ``(one_hot, charges,
        coords, node_mask)`` padded to ``(B, N, .)``, in the input pocket's
        frame (``append_virtual=False``: no virtual nodes, docking); the RDKit
        molecules (virtual atoms removed, bonds kept) are
        left in :attr:`last_rdmols`.
        """
        if batch is None:
            n = batch_size or (
                len(nodesxsample) if nodesxsample is not None else 1
            )
            batch = self._reference_batch(int(n))
        device = self.device
        dyn = self.model.dynamics
        was_training = dyn.training
        dyn.eval()
        try:
            if torch.is_tensor(nodesxsample):
                nodesxsample = nodesxsample.to(device)
            res = self.model.sample(
                _to_device(batch["ligand"], device),
                _to_device(batch["pocket"], device),
                num_nodes=nodesxsample,
                timesteps=num_steps,
                append_virtual=append_virtual,
            )
        finally:
            dyn.train(was_training)
        self.last_rdmols = res["rdmols"]
        return self._pad(res, device)

    @staticmethod
    def _pad(
        res: dict[str, Any], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-sample lists -> padded contract tensors, virtual atoms dropped."""
        to_xyz = torch.tensor(_TO_XYZ)
        charge = torch.tensor(ATOM_CHARGE, dtype=FLOAT_TYPE)
        real = [t != NOATOM_IDX for t in res["atom_types"]]
        sizes = [int(r.sum()) for r in real]
        n_max = max(max(sizes), 1)
        bsz = len(sizes)
        one_hot = torch.zeros(bsz, n_max, len(XYZ_VOCAB))
        charges = torch.zeros(bsz, n_max)
        coords = torch.zeros(bsz, n_max, 3)
        node_mask = torch.zeros(bsz, n_max)
        for i, (r, n) in enumerate(zip(real, sizes)):
            types = res["atom_types"][i][r]
            one_hot[i, torch.arange(n), to_xyz[types]] = 1.0
            charges[i, :n] = charge[types]
            coords[i, :n] = res["x"][i][r]
            node_mask[i, :n] = 1
        return (
            one_hot.to(device),
            charges.to(device),
            coords.to(device),
            node_mask.to(device),
        )


class LDDMTaskFactory:
    """Hydra entry point for ``configs/tasks/diffusion_lddm.yaml``.

    Defaults are the released ``lddm.ckpt`` (``hetero_v1``); ``lddm_CDBB.ckpt``
    is ``dynamics_version: hetero_v2`` plus the v2 switches (see the config).
    ``train_set`` is declared so ``cli/train.py``'s seam S2 injects it: its
    ``lddm_stats`` (size / atom / bond histograms) fill the model's buffers,
    which then ride the checkpoint, so generation rebuilds with
    ``train_set=None``.
    """

    #: seam S7: generate-time keys merged into the build config.
    generation_time_keys = (
        "sampler",
        "sampling_noise",
        "n_steps",
        "step_spacing",
        "sdf_output_path",
    )

    def __init__(  # noqa: PLR0913
        self,
        task_type: str = "diffusion_lddm",
        dynamics_version: str = "hetero_v1",
        # --- backbone (GVP) ---
        n_layers: int = 5,
        node_h_dim: Sequence[int] = (128, 32),
        edge_h_dim: Sequence[int] = (128, 32),
        dropout: float = 0.0,
        vector_gate: bool = True,
        # --- graph / features ---
        num_rbf_time: int | None = 16,
        num_rbf: int | None = 16,
        d_max: float | None = 15.0,
        edge_cutoff_ligand: float | None = None,
        edge_cutoff_pocket: float | None = 10.0,
        edge_cutoff_interaction: float | None = 10.0,
        cycle_counts: bool = True,
        reflection_equivariant: bool = False,
        self_conditioning: bool = True,
        enable_masked_modeling: bool = True,
        predict_confidence: bool = True,
        uncertainty_act: str = "softplus",
        uncertainty_is_variance: bool = False,
        add_node_features_to_edges: bool = False,
        hide_uncertainty_sc: bool = True,
        # --- process ---
        train_steps: int = 5000,
        diffusion_steps: int = 500,
        prior_h: str = "marginal",
        prior_e: str = "uniform",
        prior_scale_x: float = 1.0,
        sigma_x: float | None = None,
        sampler: str = "ForwardEuler",
        sampling_noise: float | None = 5.0,
        step_spacing: str = "linear",
        n_steps: int | None = None,
        sdf_output_path: str | None = None,  # noqa: ARG002
        # --- loss ---
        discrete_loss: str = "VLB",
        coord_loss_type: str | None = "L1",
        lambda_x: float = 1.0,
        lambda_h: float = 0.1,
        lambda_e: float = 0.1,
        regularize_uncertainty: float | None = 10.0,
        # --- masking / size ---
        virtual_nodes: Sequence[int] | None = (0, 10),
        masking: dict[str, float] | None = None,
        max_n_lig: int = 107,
        max_n_pocket: int = 171,
        n_ref_pockets: int = 8,
        atom_vocab: list[str] | None = None,
        train_set: Any = None,
        **kwargs: Any,  # noqa: ARG002 - node_feature* injected by cli/train.py
    ) -> None:
        if step_spacing != "linear":
            raise ValueError("only step_spacing: linear is ported")
        if n_steps is not None:
            # upstream's --n_steps lands on the *training* step count and never
            # reaches the sampler (the effective count is eval_params
            # n_sampling_steps = diffusion_steps). Accepted, ignored.
            logger.warning(
                "n_steps is a no-op (as upstream); sampling steps are "
                "tasks.diffusion_steps / diffusion_steps=%d",
                diffusion_steps,
            )
        self.task_type = task_type
        self.atom_vocab = list(atom_vocab) if atom_vocab else list(XYZ_VOCAB)
        self.condition_names: list[str] = []
        self.train_set = train_set
        self.max_n_lig, self.max_n_pocket = max_n_lig, max_n_pocket
        self.n_ref_pockets = n_ref_pockets
        self.model_kwargs: dict[str, Any] = {
            "dynamics_version": dynamics_version,
            "backbone_params": {
                "n_layers": n_layers,
                "node_h_dim": list(node_h_dim),
                "edge_h_dim": list(edge_h_dim),
                "dropout": dropout,
                "vector_gate": vector_gate,
            },
            "num_rbf_time": num_rbf_time,
            "num_rbf": num_rbf,
            "d_max": d_max,
            "edge_cutoff_ligand": edge_cutoff_ligand,
            "edge_cutoff_pocket": edge_cutoff_pocket,
            "edge_cutoff_interaction": edge_cutoff_interaction,
            "cycle_counts": cycle_counts,
            "reflection_equivariant": reflection_equivariant,
            "self_conditioning": self_conditioning,
            "enable_masked_modeling": enable_masked_modeling,
            "predict_confidence": predict_confidence,
            "uncertainty_act": uncertainty_act,
            "uncertainty_is_variance": uncertainty_is_variance,
            "add_node_features_to_edges": add_node_features_to_edges,
            "hide_uncertainty_sc": hide_uncertainty_sc,
            "n_steps": train_steps,
            "n_sampling_steps": diffusion_steps,
            "prior_h": prior_h,
            "prior_e": prior_e,
            "prior_scale_x": prior_scale_x,
            "sigma_x": sigma_x,
            "noise_scale_x": sampling_noise,
            "sampler": sampler,
            "discrete_loss": discrete_loss,
            "coord_loss_type": coord_loss_type,
            "lambda_x": lambda_x,
            "lambda_h": lambda_h,
            "lambda_e": lambda_e,
            "regularize_uncertainty": regularize_uncertainty,
            "virtual_nodes": tuple(virtual_nodes) if virtual_nodes else None,
            "masking": masking,
            "max_n_lig": max_n_lig,
            "max_n_pocket": max_n_pocket,
        }
        self.task: LDDMTask | None = None

    def _load_stats(self, model: LDDMModel) -> list[dict[str, Any]]:
        """Fill the model's histogram buffers; return reference pockets."""
        ts = self.train_set
        if ts is None or not hasattr(ts, "lddm_stats"):
            return []
        stats = ts.lddm_stats
        size = torch.zeros(self.max_n_lig, self.max_n_pocket)
        h = stats["size_histogram"]
        n_lig = min(h.size(0), self.max_n_lig)
        n_pk = min(h.size(1), self.max_n_pocket)
        if h.size(0) > n_lig or h.size(1) > n_pk:
            logger.warning(
                "size histogram %s clipped to (%d, %d); raise tasks.max_n_lig "
                "/ max_n_pocket (changes the checkpoint buffer shape)",
                tuple(h.shape),
                self.max_n_lig,
                self.max_n_pocket,
            )
        size[:n_lig, :n_pk] = h[:n_lig, :n_pk]
        model.size_histogram.copy_(size)
        model.atom_type_histogram.copy_(stats["atom_type_histogram"])
        model.bond_type_histogram.copy_(stats["bond_type_histogram"])
        return [
            ts.raw_pocket(i) for i in range(min(self.n_ref_pockets, len(ts)))
        ]

    def build(self) -> LDDMTask:
        model = LDDMModel(**self.model_kwargs)
        ref = self._load_stats(model)
        self.task = LDDMTask(
            model, atom_vocab=self.atom_vocab, ref_pockets=ref
        )
        return self.task


#: the platform's conventional factory name (``...conditional.lddm.ModelTaskFactory``)
ModelTaskFactory = LDDMTaskFactory


def _mol_block(mol: Any) -> str:
    """Mol block as upstream's ``SDWriter`` path writes it.

    Kekulized (keeps the explicit H of aromatic ``NH``); only a molecule
    RDKit cannot kekulize is written with ``kekulize=False`` (upstream
    ``utils.add_mol_to_sdwriter``).
    """
    from rdkit import Chem  # noqa: PLC0415

    try:
        return Chem.MolToMolBlock(mol, kekulize=True)
    except (Chem.KekulizeException, Chem.AtomKekulizeException):
        return Chem.MolToMolBlock(mol, kekulize=False)


class LDDMPocketGenerator(PocketGenerator):
    """Sample ligands into one pocket, or one ligand into each of many.

    Pockets come from rows ``[pocket_index, pocket_index + pocket_count)`` of
    a converted ASE db (``docs/model_integrations/lddm/scripts/
    convert_dataset.py``). ``pocket_count == 1`` is the ordinary single-pocket
    run (the row is tiled ``batch_size`` times); ``pocket_count > 1`` needs
    ``num_generate == pocket_count`` and gives one ligand per target, so a
    whole benchmark slice is one launch with one checkpoint load.

    ``mode`` (the regime LDDM was trained on):

    * ``design`` -- nothing known. With ``fixed_atom_indices`` the listed
      atoms of the row's stored ligand are kept (positions, types, bonds) and
      grown/linked around (fragment-based design).
    * ``dock`` -- atom types and bonds of the stored ligand are known, its
      coordinates are not (``atoms_to_dock`` limits that to a subset, the rest
      keep their stored coordinates).

    Every sample also becomes ``<target>_<k>.sdf`` (RDKit mol, explicit bonds)
    in ``sdf_output_path`` (default ``output_path``). A molecule RDKit cannot
    write is listed in ``failed.txt`` there; it is never dropped through
    ``_accept`` (the base loop's partial-generation branch is broken).
    """

    tag = "lddm"
    db_required_msg = (
        "interference.pocket_db is required: LDDM is pocket-conditioned. "
        "Point it at a db from docs/model_integrations/lddm/scripts/"
        "convert_dataset.py."
    )

    def __init__(  # noqa: PLR0913
        self,
        task: Any,
        pocket_db: str | None = None,
        pocket_index: int = 0,
        pocket_count: int = 1,
        num_generate: int = 20,
        batch_size: int = 4,
        num_steps: int | None = None,
        mol_size: list | None = None,
        mode: str = "design",
        fixed_atom_indices: list | None = None,
        atoms_to_dock: list | None = None,
        sdf_output_path: str | None = None,
        output_path: str = "generated_lddm",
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
        if mode not in {"design", "dock"}:
            raise ValueError(f"mode must be design or dock, got {mode!r}")
        if batch_size < 1 or pocket_count < 1:
            raise ValueError("batch_size and pocket_count must be >= 1")
        if pocket_count > 1 and num_generate != pocket_count:
            raise ValueError(
                f"pocket_count={pocket_count} samples one ligand per pocket: "
                f"num_generate must equal it (got {num_generate})"
            )
        self.pocket_count = pocket_count
        self.mode = mode
        self.fixed_atom_indices = list(fixed_atom_indices or [])
        self.atoms_to_dock = list(atoms_to_dock or [])
        self.sdf_output_path = sdf_output_path or output_path
        self._cursor = 0
        self._rows: list[int] = []
        self._per_target: dict[str, int] = {}
        self._failed: list[str] = []

    # --- hooks ----------------------------------------------------------

    def _prepare(self, raw: dict[str, Any]) -> dict[str, Any]:
        """One db row -> a (ligand, pocket) item in this run's regime."""
        ligand, pocket = raw["ligand"], raw["pocket"]
        if self.mode == "dock":
            ligand["known_h"] = torch.ones_like(ligand["known_h"])
            ligand["known_e"] = torch.ones_like(ligand["known_e"])
            known_x = torch.zeros_like(ligand["known_x"])
            if self.atoms_to_dock:
                known_x[:] = True
                known_x[torch.tensor(self.atoms_to_dock)] = False
            ligand["known_x"] = known_x
        elif self.fixed_atom_indices:
            keep = torch.zeros(ligand["size"], dtype=torch.bool)
            keep[torch.tensor(self.fixed_atom_indices)] = True
            ligand = extract_substructure(ligand, keep)
            ligand["known_x"] = torch.ones_like(ligand["mask"]).bool()
            ligand["known_h"] = torch.ones_like(ligand["mask"]).bool()
            ligand["known_e"] = torch.ones(
                len(ligand["bond_mask"]), dtype=torch.bool
            )
        else:
            ligand = empty_ligand(name=pocket["name"])
        ligand["name"] = pocket["name"]
        return {"ligand": ligand, "pocket": pocket}

    def _pocket(self) -> dict[str, Any]:
        self._cursor = 0
        self._per_target = {}
        self._failed = []
        ds = LDDMDataset(self.pocket_db, stage="eval", virtual_nodes=None)
        stop = self.pocket_index + self.pocket_count
        if stop > len(ds):
            raise ValueError(
                f"pocket rows [{self.pocket_index}, {stop}) exceed the db "
                f"({len(ds)} rows): {self.pocket_db}"
            )
        rows = [ds.raw_item(i) for i in range(self.pocket_index, stop)]
        return {
            "name": rows[0]["pocket"]["name"],
            "items": [self._prepare(r) for r in rows],
        }

    def _repeat(self, item: dict[str, Any], n: int) -> dict[str, Any]:
        items = item["items"]
        self._rows = [(self._cursor + i) % len(items) for i in range(n)]
        self._cursor += n
        picked = [
            {
                part: {
                    k: v.clone() if torch.is_tensor(v) else v
                    for k, v in items[r][part].items()
                }
                for part in ("ligand", "pocket")
            }
            for r in self._rows
        ]
        return {
            "ligand": collate_entity([p["ligand"] for p in picked]),
            "pocket": collate_entity([p["pocket"] for p in picked]),
        }

    def _pick_sizes(
        self, batch: dict[str, Any], n: int
    ) -> torch.Tensor | None:
        if self.mode == "dock":  # the row's own ligand
            return batch["ligand"]["size"].clone()
        # design: explicit list, else the size prior given each row's pocket
        return self._sizes(n)

    def _sample_kwargs(self, item: dict[str, Any], n: int) -> dict[str, Any]:  # noqa: ARG002
        # upstream docking (scripts/sample.py) adds no virtual nodes: the
        # stored ligand's size is exact. Passed per call, so the model's
        # ``virtual_nodes`` is never mutated (design keeps them).
        return {"append_virtual": self.mode != "dock"}

    def _after_batch(self, item: dict[str, Any], written: int, n: int) -> None:  # noqa: ARG002
        from rdkit import Chem  # noqa: PLC0415

        os.makedirs(self.sdf_output_path, exist_ok=True)
        for row, mol in zip(self._rows, self.task.last_rdmols):
            target = item["items"][row]["pocket"]["name"]
            k = self._per_target.get(target, 0)
            self._per_target[target] = k + 1
            stem = f"{target}_{k}"
            try:
                if mol.GetNumAtoms() == 0:
                    raise ValueError("empty molecule")
                block = _mol_block(mol)
                with open(
                    os.path.join(self.sdf_output_path, f"{stem}.sdf"), "w"
                ) as fh:
                    fh.write(f"{stem}\n{block.split(chr(10), 1)[1]}$$$$\n")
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
