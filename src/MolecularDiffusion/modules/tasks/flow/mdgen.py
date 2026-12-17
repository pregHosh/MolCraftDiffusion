"""MDGen task: a trajectory of a peptide or protein as one flow sample.

MDGen (Jing, Stärk, Jaakkola, Berger, arXiv:2409.17808; github.com/bjing2016/
mdgen @ 81482a4, MIT) generates a whole molecular dynamics trajectory of a
backbone-plus-torsion description at once: one token per (frame, residue),
a flow-matching velocity network over all tokens, and conditioning on chosen
frames. The network lives in ``modules/models/mdgen`` (notices in its
``LICENSE``). This module binds it to the platform's task contract. One
checkpoint is one task:

======================  ===================================  ===========
mode                    conditioned frames                   sampler
======================  ===================================  ===========
``sim``                 frame 0 (forward simulation)         dopri5
``upsampling``          every ``cond_interval``-th frame     dopri5
``tps``                 frames 0 and -1 (transition path)    dopri5
``design``              residues 0 and 3, all frames         Euler
======================  ===================================  ===========

The mode follows from the flags (``MDGenConfig``). The windows of the
released checkpoints are 1000, 100, 1000, 100 and 250 frames; every
``sample()`` call integrates one or more whole windows.

Generation goes through ``interference: gen_unconditional_flowmatching`` and
the factory's PDB writer: the start structure is ``tasks.sample_input`` (a
PDB; a multi-model file is a trajectory), the *rows* of a call are *frames*
(``interference.batch_size``) and sizes are ignored. Frames of one call come
from one correlated window, so ``num_generate`` counts frames, not
independent samples. Each row is written as ``molecule_NNN.xyz`` and
``structure_NNN.pdb`` (residue-labelled), in the coordinate system of the
input's first frame.

Checkpoint keys (``hyper_parameters.model_config``): the 31 arguments the
upstream wrapper stored, the 13 flags it defaults to false, ``rope_layout``
and ``task_type``; see :class:`ModelTaskFactory`. Weights are
``task.net.*``, upstream's ``model.*`` with the attention channels permuted
for the rotary layout (``rope_layout: interleaved_permuted``).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import nn
from torch.nn import functional

from MolecularDiffusion.data.integrations.mdgen_residues import (
    ATOM14_NAMES,
    ELEMENT_Z,
    RESNAMES,
    Item,
    frame_item,
)
from MolecularDiffusion.modules.models.edm.en_diffusion import (
    DistributionNodes,
)
from MolecularDiffusion.modules.models.mdgen.attention import (
    ROPE_MAX_SEQ_LEN,
)
from MolecularDiffusion.modules.models.mdgen.dirichlet import NUM_CLASSES
from MolecularDiffusion.modules.models.mdgen.model import (
    LatentMDGenModel,
    MDGenConfig,
)
from MolecularDiffusion.modules.models.mdgen.pdb_io import read_pdb
from MolecularDiffusion.modules.models.mdgen.tokens import (
    decode_tokens,
    design_window,
    encode_tokens,
    select_frames,
    sim_window,
    to_batch,
    tps_window,
    upsampling_windows,
)
from MolecularDiffusion.modules.models.mdgen.transport import (
    sample_dopri5,
    sample_euler,
    training_losses,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Elements of the 20 standard residues, in the one-hot order of the task.
ATOM_VOCAB = ("C", "N", "O", "S")
#: Upstream's Euler grid: ``linspace(0, 1, 50)`` (49 steps).
DEFAULT_EULER_POINTS = 50
#: Flags of upstream's wrapper that no released checkpoint switches on.
UNSUPPORTED_FLAGS = (
    "hyena",
    "mpnn",
    "dynamic_mpnn",
    "no_frames",
    "no_offsets",
    "design_key_frames",
    "no_design_torsion",
    "supervise_all_torsions",
    "supervise_no_torsions",
    "oracle",
    "abs_time_emb",
    "interleave_ipa",
)
ROPE_LAYOUTS = ("interleaved", "interleaved_permuted")
_BACKBONE_NAMES = ("N", "CA", "C")


class _Layout(NamedTuple):
    """Atoms of one output row, in file order."""

    residue: torch.Tensor
    slot: torch.Tensor
    names: list[str]
    numbers: torch.Tensor
    one_hot: torch.Tensor


def _layout(seqres: torch.Tensor, *, backbone_only: bool) -> _Layout:
    """Heavy atoms of a sequence as (residue, atom14 slot, name, element).

    Args:
        seqres: ``(L,)`` residue types in ``0..19``.
        backbone_only: Only N, CA and C of each residue (design).

    Returns:
        The atom list; residue indices are 0-based.
    """
    residue, slot, names = [], [], []
    for i, kind in enumerate(seqres.tolist()):
        atoms = (
            _BACKBONE_NAMES if backbone_only else ATOM14_NAMES[RESNAMES[kind]]
        )
        for s, name in enumerate(atoms):
            residue.append(i)
            slot.append(s)
            names.append(name)
    elements = [name[0] for name in names]
    return _Layout(
        torch.tensor(residue),
        torch.tensor(slot),
        names,
        torch.tensor([ELEMENT_Z[e] for e in elements]),
        functional.one_hot(
            torch.tensor([ATOM_VOCAB.index(e) for e in elements]),
            num_classes=len(ATOM_VOCAB),
        ).float(),
    )


class MDGenTask(nn.Module):
    """Platform task around the MDGen latent network.

    Args:
        net: The network.
        cfg: Its flags (architecture and mode).
        task_type: Checkpoint tag.
        num_frames: Frames of one window.
        sampling_method: ``dopri5`` (adaptive) or ``euler``.
        num_steps: Euler grid points, or ``None`` for upstream's 50.
        discrete_loss_weight: Weight of the sequence loss (design).
        rope_layout: Channel layout of the attention weights.
        atom_vocab: Element symbols of the one-hot (always C, N, O, S).
    """

    prop_dist_model = None

    def __init__(  # noqa: PLR0913 - the checkpoint keys
        self,
        net: LatentMDGenModel,
        cfg: MDGenConfig,
        *,
        task_type: str,
        num_frames: int,
        sampling_method: str,
        num_steps: int | None,
        discrete_loss_weight: float,
        rope_layout: str,
        atom_vocab: Sequence[str] = ATOM_VOCAB,
    ) -> None:
        """Wrap the network; the arguments are described on the class."""
        super().__init__()
        self.net = net
        self.cfg = cfg
        self.task_type = task_type
        self.num_frames = int(num_frames)
        self.sampling_method = sampling_method
        self._steps_given = num_steps is not None
        self.num_steps = (
            DEFAULT_EULER_POINTS if num_steps is None else int(num_steps)
        )
        self.discrete_loss_weight = float(discrete_loss_weight)
        self.rope_layout = rope_layout
        self.atom_vocab = list(atom_vocab)
        self._pool: list[Item] = []
        self._input: Item | None = None
        self.node_dist_model: DistributionNodes | None = None
        self.n_node_dist: dict[int, int] = {}
        self.last_residues: dict[str, Any] | None = None

    # -- contract plumbing ---------------------------------------------------

    @property
    def model(self) -> MDGenTask:
        """The task itself (``task.model.T`` is the S20 step override)."""
        return self

    @property
    def device(self) -> torch.device:
        """Device of the parameters."""
        return next(self.parameters()).device

    @property
    def T(self) -> int:  # noqa: N802 - the platform's step-count name
        """Euler grid points; the adaptive sampler has no step count."""
        return self.num_steps

    @T.setter
    def T(self, steps: int) -> None:  # noqa: N802
        self.num_steps = int(steps)
        self._steps_given = True

    def _set_sizes(self, sizes: Sequence[int]) -> None:
        """Atom-count histogram of the rows this task can write."""
        counts: dict[int, int] = {}
        for size in sizes:
            counts[size] = counts.get(size, 0) + 1
        self.n_node_dist = dict(sorted(counts.items()))
        self.node_dist_model = DistributionNodes(self.n_node_dist)

    def set_pool(self, pool: Sequence[Item]) -> None:
        """Keep training windows for the training-time analysis."""
        self._pool = list(pool)
        if self._pool and self._input is None:
            self._set_sizes(
                [len(self._row_layout(w).names) for w in self._pool]
            )

    def set_input(self, path: str) -> None:
        """Read the start structure of generation from a PDB file.

        Args:
            path: PDB file; a multi-model file is a trajectory.

        Raises:
            ValueError: The structure does not fit this checkpoint (residue
                count, number of models) or the file is not a heavy-atom
                single-chain PDB of standard residues.
        """
        cfg = self.cfg
        pdb = read_pdb(path, backbone_only=cfg.design)
        n_res, n_models = len(pdb.resnames), pdb.atom14.shape[0]
        if cfg.abs_pos_emb and n_res != cfg.crop:
            msg = (
                f"{path} has {n_res} residues, but this checkpoint carries "
                f"a positional embedding of exactly {cfg.crop} residues (it "
                "was trained on tetrapeptides) and cannot take another "
                "length"
            )
            raise ValueError(msg)
        if n_res + 1 > ROPE_MAX_SEQ_LEN:
            msg = (
                f"{path} has {n_res} residues; the limit is "
                f"{ROPE_MAX_SEQ_LEN - 1}"
            )
            raise ValueError(msg)
        need = {
            "sim": 1,
            "tps": 2,
            "upsampling": self.num_frames // max(cfg.cond_interval, 1),
            "design": self.num_frames,
        }[cfg.mode]
        if n_models < need:
            msg = (
                f"mode {cfg.mode!r} needs at least {need} models in the "
                f"input PDB, {path} has {n_models}"
            )
            raise ValueError(msg)
        item = frame_item(
            torch.from_numpy(pdb.atom14), torch.from_numpy(pdb.seqres)
        )
        self._input = item
        self._set_sizes([len(self._row_layout(item).names)])
        logger.info(
            "MDGen input %s: %d residues, %d model(s), mode %s",
            path,
            n_res,
            n_models,
            cfg.mode,
        )

    def _row_layout(self, item: Item) -> _Layout:
        """Atoms of one output row for an item's sequence."""
        return _layout(item["seqres"], backbone_only=self.cfg.design)

    # -- training ------------------------------------------------------------

    def forward(self, batch: Item) -> tuple[torch.Tensor, dict[str, Any]]:
        """Flow-matching loss of one batch of trajectory windows.

        ``t ~ U(0, 1)`` per window, ``x_t = sin(pi t / 2) x_1 + cos(pi t / 2)
        x_0``, the target is its time derivative and the loss the masked mean
        of the squared error. Design adds the cross-entropy of the sequence
        logits, weighted ``discrete_loss_weight`` (``wrapper.py:367-403``).

        Args:
            batch: ``trans``, ``rots``, ``torsions``, ``torsion_mask``,
                ``seqres`` and ``mask`` with a leading batch axis.

        Returns:
            The loss and the values to log.
        """
        prep = encode_tokens(batch, self.cfg)
        out = training_losses(
            self.net,
            prep.latents,
            prep.loss_mask,
            prep.model_kwargs,
            aatype1=batch["seqres"] if self.cfg.design else None,
            design=self.cfg.design,
            alpha_max=self.cfg.alpha_max,
            discrete_loss_weight=self.discrete_loss_weight,
        )
        loss = out["loss"].mean()
        stats: dict[str, Any] = {"loss": loss.detach()}
        if self.cfg.design:
            recovered = out["logits"].argmax(-1) == batch["seqres"][
                :, None, :
            ].expand(-1, out["logits"].shape[1], -1)
            stats["loss_continuous"] = out["loss_continuous"].mean().detach()
            stats["loss_discrete"] = out["loss_discrete"].detach()
            stats["design_aa_recovery"] = recovered[:, :, 1:-1].float().mean()
            stats["cond_aa_recovery"] = (
                torch.cat([recovered[:, :, :1], recovered[:, :, -1:]], 2)
                .float()
                .mean()
            )
        return loss, stats

    def predict_and_target(
        self, batch: Item
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The loss as a prediction against zero (a flow has no target)."""
        pred = self.forward(batch)[0].detach().unsqueeze(0)
        return pred, torch.zeros_like(pred)

    def criterion(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Keep ``val/loss`` the loss itself (the default would square it)."""
        return (pred - target).mean()

    def evaluate(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Validation loss."""
        return {"val_loss": self.criterion(pred, target)}

    # -- sampling ------------------------------------------------------------

    def _infer(
        self, window: Item, num_steps: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One window from noise: atom14 ``(1, T, L, 14, 3)`` and types."""
        cfg = self.cfg
        batch = {k: v.to(self.device) for k, v in to_batch(window).items()}
        prep = encode_tokens(batch, cfg)
        b, t, n_res = prep.rigids.shape
        noise = torch.randn(b, t, n_res, cfg.cond_dim, device=self.device)
        if cfg.design:
            simplex = torch.distributions.Dirichlet(
                torch.ones(b, n_res, NUM_CLASSES, device=self.device)
            ).sample()
            noise = torch.cat(
                [noise, simplex[:, None].expand(-1, t, -1, -1)], dim=-1
            )

        def velocity(time: Any, x: torch.Tensor) -> torch.Tensor:
            t_batch = torch.ones(b, device=x.device, dtype=x.dtype) * time
            return self.net.forward_inference(x, t_batch, **prep.model_kwargs)

        if self.sampling_method == "euler":
            samples = sample_euler(velocity, noise, num_steps)
        else:
            samples = sample_dopri5(velocity, noise)
        return decode_tokens(samples, prep.rigids, batch["seqres"], cfg)

    def _windows(self, source: Item) -> list[Item]:
        """The conditioning windows of an input, as the inference scripts."""
        mode, frames = self.cfg.mode, self.num_frames
        if mode == "sim":
            return [sim_window(source, frames)]
        if mode == "tps":
            return [tps_window(source, frames)]
        if mode == "design":
            return [design_window(source, frames)]
        return upsampling_windows(source, frames, self.cfg.cond_interval)

    def _frames(
        self, source: Item, rows: int, num_steps: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``rows`` generated frames: atom14 ``(rows, L, 14, 3)`` and types.

        Windows are ``ceil(rows / num_frames)``. Forward simulation chains
        them (the next one starts from the last frame of the previous one,
        re-derived through atoms as ``sim_inference.py:61-98``); upsampling
        takes consecutive input windows; transition path and design repeat
        the input with new noise.
        """
        mode = self.cfg.mode
        windows = self._windows(source)
        n_win = math.ceil(rows / self.num_frames)
        if mode == "upsampling" and n_win > len(windows):
            msg = (
                f"{rows} frames need {n_win} windows, the input holds "
                f"{len(windows)} ({len(windows) * self.num_frames} frames): "
                "lower interference.batch_size or give more coarse frames"
            )
            raise ValueError(msg)
        atoms, types = [], []
        chain: Item | None = None
        for k in range(n_win):
            window = windows[k if mode == "upsampling" else 0]
            if chain is not None:
                window = sim_window(chain, self.num_frames)
            atom14, kinds = self._infer(window, num_steps)
            atoms.append(atom14[0])
            types.append(kinds[0])
            if mode == "sim":
                chain = frame_item(atom14[0, -1:].cpu(), source["seqres"])
        return torch.cat(atoms)[:rows], torch.cat(types)[:rows]

    def _pick(self, size: int) -> Item:
        """The pool window with the nearest atom count (random among ties)."""
        counts = torch.tensor(
            [len(self._row_layout(w).names) for w in self._pool]
        )
        near = (counts - size).abs()
        ties = (near == near.min()).nonzero().flatten()
        window = self._pool[int(ties[torch.randint(len(ties), (1,))])]
        if self.cfg.mode == "upsampling":
            return select_frames(
                window, slice(None, None, self.cfg.cond_interval)
            )
        return window

    @torch.no_grad()
    def sample(
        self,
        batch_size: int | None = None,
        nodesxsample: Any = None,
        num_steps: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate frames of a trajectory of the input structure.

        Rows are frames: ``len(nodesxsample)`` of them (sizes are ignored;
        see the module docstring). At generation time the input is
        ``tasks.sample_input``; during training it is a window kept from the
        training set (one window per call, the first frames returned).

        Args:
            batch_size: Rows when ``nodesxsample`` is not given.
            nodesxsample: One entry per requested frame.
            num_steps: Euler grid points (design); ignored by the adaptive
                sampler.
            **kwargs: ``mode`` from the generator, unused; ``n_frames``
                must be 0.

        Returns:
            ``(one_hot (R, N, 4), charges (R, N, 1) atomic numbers, coords
            (R, N, 3) in Angstrom, node_mask (R, N, 1))`` on the CPU. The
            residue labels of the rows are left on ``last_residues``.

        Raises:
            ValueError: ``n_frames`` is positive.
            RuntimeError: The task holds no input structure.
        """
        if kwargs.get("n_frames", 0):
            msg = (
                "MDGen has no denoising trajectories: set "
                "interference.n_frames to 0"
            )
            raise ValueError(msg)
        rows = (
            int(torch.as_tensor(nodesxsample).numel())
            if nodesxsample is not None
            else int(batch_size or 1)
        )
        if self._input is not None:
            source = self._input
        elif self._pool:
            size = (
                int(torch.as_tensor(nodesxsample).reshape(-1)[0])
                if nodesxsample is not None
                else next(iter(self.n_node_dist))
            )
            source = self._pick(size)
        else:
            msg = (
                "MDGen generates from a start structure: set "
                "tasks.sample_input to a PDB file (a checkpoint trained "
                "here also keeps training windows, a converted one does "
                "not)"
            )
            raise RuntimeError(msg)
        if self.sampling_method == "dopri5" and self._steps_given:
            logger.warning(
                "num_steps is ignored by the adaptive dopri5 sampler"
            )
        steps = self.num_steps if num_steps is None else int(num_steps)
        atom14, kinds = self._frames(source, rows, steps)
        layout = self._row_layout(source)
        atom14, kinds = atom14.cpu(), kinds.cpu()
        coords = atom14[:, layout.residue, layout.slot]
        n_atoms = len(layout.names)
        residue = layout.residue.tolist()
        if self.cfg.design:
            labels = [
                [RESNAMES[kind[i]] for i in residue] for kind in kinds.tolist()
            ]
        else:
            seq = [RESNAMES[k] for k in source["seqres"].tolist()]
            labels = [[seq[i] for i in residue]] * rows
        self.last_residues = {
            "residuenames": labels,
            "residuenumbers": (layout.residue + 1).expand(rows, n_atoms),
            "atomtypes": [layout.names] * rows,
        }
        return (
            layout.one_hot.expand(rows, n_atoms, len(ATOM_VOCAB)).clone(),
            layout.numbers.expand(rows, n_atoms).unsqueeze(-1).clone(),
            coords,
            torch.ones(rows, n_atoms, 1, dtype=torch.long),
        )


class ModelTaskFactory:
    """Hydra entry point (``configs/tasks/diffusion_mdgen.yaml``).

    The argument names are upstream's training flags, so a converted
    checkpoint's ``model_config`` is this signature. The defaults are the
    forward-simulation recipe on tetrapeptides; the other checkpoints set:

    * ``tps_condition`` instead of ``sim_condition``: transition path
      sampling (``num_frames`` 100);
    * ``sim_condition`` with ``cond_interval: 100``: upsampling;
    * ``inpainting`` and ``design`` with ``no_aa_emb``, ``no_torsion``,
      ``sampling_method: euler`` and ``num_frames`` 100: design;
    * ``sim_condition`` with ``crop: 256``, ``abs_pos_emb: false`` and
      ``num_frames`` 250: proteins.

    Args:
        task_type: Checkpoint tag.
        embed_dim: Token width.
        num_layers: Space-time layers (and IPA layers).
        mha_heads: Attention heads of the space-time layers.
        ipa_heads: Invariant point attention heads.
        ipa_head_dim: Channels per IPA head.
        ipa_qk: Query/key points per IPA head.
        ipa_v: Value points per IPA head.
        prepend_ipa: Must be true (the key frames enter through IPA layers).
        dropout: Attention dropout.
        time_multiplier: Factor on the flow time before its embedding.
        no_rope: Disable rotary positions.
        abs_pos_emb: Add a learned-length sinusoidal position (``crop``).
        crop: Residues of the positional embedding and of an ATLAS crop.
        grad_checkpointing: Recompute the space-time layers in the backward.
        path_type: Must be ``GVP``.
        prediction: Must be ``velocity``.
        discrete_loss_weight: Weight of the sequence loss (design).
        dirichlet_flow_temp: Temperature of the Dirichlet flow (design).
        alpha_max: Dirichlet concentration at ``t = 1`` (design).
        allow_nan_cfactor: Keep a non-finite Dirichlet factor (design).
        sim_condition: Condition on frame 0.
        tps_condition: Condition on frames 0 and -1.
        inpainting: Condition residues 0 and 3 on all frames (design).
        design: Design residues 1 and 2 (adds the 20 simplex channels).
        no_aa_emb: The network never sees residue types.
        no_torsion: Torsion tokens are zero (design).
        cond_interval: Condition every n-th frame (upsampling).
        num_frames: Frames of one window.
        sampling_method: ``dopri5`` or ``euler``.
        num_steps: Euler grid points (generation-time key); ``null`` is 50.
        ema: Must be false; use ``trainer.ema_decay``.
        scale_factor: Must be 1.
        frame_interval: Informational (the data module strides the data).
        rope_layout: ``interleaved`` for a model trained here,
            ``interleaved_permuted`` for converted upstream weights.
        sample_input: PDB file of the start structure (generation-time key).
        sample_pool_limit: Training windows kept for the training analysis.
        atom_vocab: Must be C, N, O, S.
        train_set: The training dataset (seam S2).
        **kwargs: The 12 flags of ``UNSUPPORTED_FLAGS`` (refused when set)
            and platform overrides (seam S1), ignored.
    """

    generation_time_keys = ("sample_input", "num_steps")

    def __init__(  # noqa: PLR0913 - the Hydra key surface
        self,
        task_type: str = "diffusion_mdgen",
        embed_dim: int = 384,
        num_layers: int = 5,
        mha_heads: int = 16,
        ipa_heads: int = 4,
        ipa_head_dim: int = 32,
        ipa_qk: int = 8,
        ipa_v: int = 8,
        prepend_ipa: bool = True,  # noqa: FBT001, FBT002
        dropout: float = 0.0,
        time_multiplier: float = 100.0,
        no_rope: bool = False,  # noqa: FBT001, FBT002
        abs_pos_emb: bool = True,  # noqa: FBT001, FBT002
        crop: int = 4,
        grad_checkpointing: bool = False,  # noqa: FBT001, FBT002
        path_type: str = "GVP",
        prediction: str = "velocity",
        discrete_loss_weight: float = 0.5,
        dirichlet_flow_temp: float = 1.0,
        alpha_max: float = 8.0,
        allow_nan_cfactor: bool = False,  # noqa: FBT001, FBT002
        sim_condition: bool = True,  # noqa: FBT001, FBT002
        tps_condition: bool = False,  # noqa: FBT001, FBT002
        inpainting: bool = False,  # noqa: FBT001, FBT002
        design: bool = False,  # noqa: FBT001, FBT002
        no_aa_emb: bool = False,  # noqa: FBT001, FBT002
        no_torsion: bool = False,  # noqa: FBT001, FBT002
        cond_interval: int = 0,
        num_frames: int = 1000,
        sampling_method: str = "dopri5",
        num_steps: int | None = None,
        ema: bool = False,  # noqa: FBT001, FBT002
        scale_factor: float = 1.0,
        frame_interval: int = 0,  # noqa: ARG002 - informational
        rope_layout: str = "interleaved",
        sample_input: str | None = None,
        sample_pool_limit: int = 8,
        atom_vocab: Sequence[str] | None = None,
        train_set: Any = None,  # seam S2
        **kwargs: Any,
    ) -> None:
        """Store the settings; the arguments are described on the class."""
        bad = [k for k in UNSUPPORTED_FLAGS if kwargs.get(k)]
        fixed = {
            "prepend_ipa": (prepend_ipa, True),
            "path_type": (path_type, "GVP"),
            "prediction": (prediction, "velocity"),
            "ema": (ema, False),
            "scale_factor": (scale_factor, 1.0),
        }
        bad += [f"{k}={v!r}" for k, (v, ok) in fixed.items() if v != ok]
        if bad:
            msg = (
                "the MDGen port covers the five released checkpoints; "
                f"unsupported setting(s): {bad}"
            )
            raise ValueError(msg)
        if sampling_method not in ("dopri5", "euler"):
            msg = (
                "sampling_method must be dopri5 or euler, got "
                f"{sampling_method!r}"
            )
            raise ValueError(msg)
        if rope_layout not in ROPE_LAYOUTS:
            msg = (
                f"rope_layout must be one of {ROPE_LAYOUTS}, got "
                f"{rope_layout!r} (raw upstream weights need the converter)"
            )
            raise ValueError(msg)
        if atom_vocab is not None and tuple(atom_vocab) != ATOM_VOCAB:
            msg = (
                f"atom_vocab must be {list(ATOM_VOCAB)}, got "
                f"{list(atom_vocab)}"
            )
            raise ValueError(msg)
        if cond_interval and num_frames % cond_interval:
            msg = "num_frames must be a multiple of cond_interval"
            raise ValueError(msg)
        self.task_type = task_type
        self.cfg = MDGenConfig(
            embed_dim=embed_dim,
            num_layers=num_layers,
            mha_heads=mha_heads,
            ipa_heads=ipa_heads,
            ipa_head_dim=ipa_head_dim,
            ipa_qk=ipa_qk,
            ipa_v=ipa_v,
            dropout=dropout,
            time_multiplier=time_multiplier,
            crop=crop,
            abs_pos_emb=abs_pos_emb,
            no_rope=no_rope,
            sim_condition=sim_condition,
            tps_condition=tps_condition,
            inpainting=inpainting,
            design=design,
            no_aa_emb=no_aa_emb,
            grad_checkpointing=grad_checkpointing,
            dirichlet_flow_temp=dirichlet_flow_temp,
            alpha_max=alpha_max,
            allow_nan_cfactor=allow_nan_cfactor,
            no_torsion=no_torsion,
            cond_interval=cond_interval,
        )
        self.num_frames = num_frames
        self.sampling_method = sampling_method
        self.num_steps = num_steps
        self.discrete_loss_weight = discrete_loss_weight
        self.rope_layout = rope_layout
        self.sample_input = sample_input
        self.sample_pool_limit = sample_pool_limit
        # "_" keeps the dataset out of the hyper-parameter log.
        self._train_set = train_set
        self.task: MDGenTask | None = None

    def build(self) -> MDGenTask:
        """Build the task; keep training windows and the generation input."""
        task = MDGenTask(
            LatentMDGenModel(self.cfg),
            self.cfg,
            task_type=self.task_type,
            num_frames=self.num_frames,
            sampling_method=self.sampling_method,
            num_steps=self.num_steps,
            discrete_loss_weight=self.discrete_loss_weight,
            rope_layout=self.rope_layout,
        )
        start_pool = getattr(self._train_set, "start_pool", None)
        if start_pool is not None:
            task.set_pool(start_pool(self.sample_pool_limit))
        if self.sample_input:
            task.set_input(str(self.sample_input))
        self.task = task
        return task
