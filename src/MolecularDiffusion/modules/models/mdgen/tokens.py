"""MDGen tokens: backbone frames and torsions to SE(3)-invariant tokens.

Ported from ``mdgen/wrapper.py`` (``prep_batch``, lines 283-365, and the tail
of ``inference``, lines 456-484), ``mdgen/utils.py:get_offsets`` and the
window construction of ``sim_inference.py``, ``tps_inference.py`` and
``upsampling_inference.py`` (MIT; notice in ``LICENSE``).

A *frame item* is a dict of one trajectory, upstream's batch layout without
the batch axis (built by
:func:`~MolecularDiffusion.data.integrations.mdgen_residues.frame_item`):

``trans (F, L, 3)``, ``rots (F, L, 3, 3)``, ``torsions (F, L, 7, 2)``
(pre-omega, phi, psi, chi1-chi4 as sine and cosine), ``torsion_mask (L, 7)``,
``seqres (L,)`` and ``mask (L,)``. A *batch* adds a leading axis ``B``.

One token per (frame, residue) holds the offsets of the residue's backbone
frame relative to the same residue in the first frame (a unit quaternion with
non-negative real part, then the translation) and its 7 torsions: 21 values,
or 28 when the offsets relative to the last frame are appended (transition
path sampling, design). Design adds the 20 simplex channels in the loss and
sampler, not here. A rigid motion of the whole structure leaves every token
unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from MolecularDiffusion.data.integrations.mdgen_residues import (
    FRAME_KEYS,
    UNK_RESTYPE,
    Item,
    frames_torsions_to_atom14,
)
from MolecularDiffusion.data.integrations.mdgen_rigid import Rigid
from MolecularDiffusion.modules.models.mdgen.dirichlet import NUM_CLASSES

if TYPE_CHECKING:
    from MolecularDiffusion.modules.models.mdgen.model import MDGenConfig

#: Residues whose identity the design checkpoint hides and predicts.
DESIGN_IDX = (1, 2)
#: Residues conditioned at every frame (design).
COND_IDX = (0, 3)

_OFFSET_DIM = 7
_TORSION_DIM = 14
_TINY = 1e-30


class TokenBatch(NamedTuple):
    """What the network and the loss take, from one batch."""

    rigids: Rigid
    latents: torch.Tensor
    loss_mask: torch.Tensor
    model_kwargs: dict[str, Any]


def get_offsets(ref: Rigid, rigids: Rigid) -> torch.Tensor:
    """Frames expressed in a reference frame, as 7 numbers.

    Args:
        ref: ``(B, 1, L)`` reference frames.
        rigids: ``(B, T, L)`` frames.

    Returns:
        ``(B, T, L, 7)``: quaternion (real part non-negative) then
        translation of ``ref^-1 * rigids``.
    """
    return ref.invert().compose(rigids).to_tensor_7_canonical()


def to_batch(item: Item) -> Item:
    """A frame item as a batch of one."""
    return {k: v[None] for k, v in item.items()}


def encode_tokens(batch: Item, cfg: MDGenConfig) -> TokenBatch:
    """Tokens, loss mask and conditioning of a batch (``prep_batch``).

    Args:
        batch: Frame items stacked on a leading axis.
        cfg: The checkpoint's flags.

    Returns:
        The frames, the ``(B, T, L, D)`` tokens with ``D`` 21 or 28, the
        loss mask of the same shape and the network's conditioning
        arguments.
    """
    rigids = Rigid(rots=batch["rots"], trans=batch["trans"])
    b, t, n_res = rigids.shape
    offsets = get_offsets(rigids[:, 0:1], rigids)
    frame_loss_mask = batch["mask"].unsqueeze(-1).expand(-1, -1, 7)
    torsion_loss_mask = (
        batch["torsion_mask"]
        .unsqueeze(-1)
        .expand(-1, -1, -1, 2)
        .reshape(b, n_res, _TORSION_DIM)
    )
    if cfg.end_frame:
        offsets = torch.cat(
            [offsets, get_offsets(rigids[:, -1:], rigids)], dim=-1
        )
        frame_loss_mask = torch.cat([frame_loss_mask, frame_loss_mask], -1)
    torsions = batch["torsions"].reshape(b, t, n_res, _TORSION_DIM)
    if cfg.no_torsion:
        torsions = torch.zeros_like(torsions)
    latents = torch.cat([offsets, torsions], dim=-1)
    loss_mask = torch.cat([frame_loss_mask, torsion_loss_mask], dim=-1)
    loss_mask = loss_mask.unsqueeze(1).expand(-1, t, -1, -1)

    cond_mask = torch.zeros(
        b, t, n_res, dtype=torch.long, device=latents.device
    )
    if cfg.sim_condition:
        cond_mask[:, 0] = 1
    if cfg.tps_condition:
        cond_mask[:, 0] = cond_mask[:, -1] = 1
    if cfg.cond_interval:
        cond_mask[:, :: cfg.cond_interval] = 1
    if cfg.inpainting:
        cond_mask[:, :, list(COND_IDX)] = 1
    aatype = batch["seqres"]
    if cfg.design:
        aatype = aatype.clone()
        aatype[:, list(DESIGN_IDX)] = UNK_RESTYPE
    return TokenBatch(
        rigids,
        latents,
        loss_mask,
        {
            "start_frames": rigids[:, 0],
            "end_frames": rigids[:, -1],
            "mask": batch["mask"].unsqueeze(1).expand(-1, t, -1),
            "aatype": aatype,
            "x_cond": torch.where(
                cond_mask.unsqueeze(-1).bool(), latents, 0.0
            ),
            "x_cond_mask": cond_mask,
        },
    )


def decode_tokens(
    samples: torch.Tensor,
    rigids: Rigid,
    seqres: torch.Tensor,
    cfg: MDGenConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sampled tokens to atoms (the tail of ``inference``).

    Frames are composed onto the first frame of ``rigids``, so the output
    sits in the coordinate system of the input structure.

    Args:
        samples: ``(B, T, L, D)`` tokens at ``t = 1`` (design: with the
            simplex channels last).
        rigids: ``(B, T, L)`` frames of the batch; only frame 0 is read.
        seqres: ``(B, L)`` residue types used to place the atoms.
        cfg: The checkpoint's flags.

    Returns:
        ``(atom14 (B, T, L, 14, 3), residue types (B, T, L))``; the types
        are the argmax of the simplex under design, ``seqres`` otherwise.
    """
    b, t, n_res, _ = samples.shape
    offsets = samples[..., :_OFFSET_DIM]
    lo = 2 * _OFFSET_DIM if cfg.end_frame else _OFFSET_DIM
    torsions = samples[..., lo : lo + _TORSION_DIM].reshape(b, t, n_res, 7, 2)
    norm = torch.linalg.norm(torsions, dim=-1, keepdim=True)
    frames = rigids[:, 0:1].compose(
        Rigid.from_tensor_7(offsets, normalize_quats=True)
    )
    types = seqres[:, None].expand(b, t, n_res)
    atom14 = frames_torsions_to_atom14(
        frames, torsions / norm.clamp_min(_TINY), types
    )
    if cfg.design:
        types = torch.argmax(samples[..., -NUM_CLASSES:], dim=-1)
    return atom14, types


def select_frames(item: Item, index: Any) -> Item:
    """Some frames of an item (``index`` a slice, list or int)."""
    out = dict(item)
    for key in FRAME_KEYS:
        out[key] = item[key][index]
    return out


def sim_window(source: Item, num_frames: int) -> Item:
    """Forward simulation and ATLAS: frame 0 repeated over the window.

    Only frame 0 reaches the network; the repetition is upstream's way to
    give the batch its frame axis (``sim_inference.py:72-79``).

    Args:
        source: Item whose first frame is the start structure.
        num_frames: Frames of the checkpoint's window.

    Returns:
        The window item.
    """
    first = select_frames(source, slice(0, 1))
    out = dict(first)
    for key in FRAME_KEYS:
        out[key] = first[key].expand(num_frames, *first[key].shape[1:]).clone()
    return out


def tps_window(source: Item, num_frames: int) -> Item:
    """Transition path sampling: start repeated, last frame the end state.

    Args:
        source: Item whose first frame is the start and last frame the end
            (``tps_inference.py:59-66``).
        num_frames: Frames of the checkpoint's window.

    Returns:
        The window item.
    """
    out = sim_window(source, num_frames)
    for key in FRAME_KEYS:
        out[key][-1] = source[key][-1]
    return out


def design_window(source: Item, num_frames: int) -> Item:
    """Design: the first ``num_frames`` frames of the input.

    Args:
        source: Item with at least ``num_frames`` frames.
        num_frames: Frames of the checkpoint's window.

    Returns:
        The window item.

    Raises:
        ValueError: If the input has fewer frames than the window.
    """
    if source["trans"].shape[0] < num_frames:
        msg = (
            f"the design checkpoint conditions on a {num_frames}-frame "
            f"window, but the input has {source['trans'].shape[0]} frames"
        )
        raise ValueError(msg)
    return select_frames(source, slice(0, num_frames))


def upsampling_windows(
    source: Item, num_frames: int, cond_interval: int
) -> list[Item]:
    """Upsampling: coarse frames every ``cond_interval``, identity between.

    Each window takes ``num_frames / cond_interval`` consecutive coarse
    frames; a remainder is dropped (``upsampling_inference.py:47-66``).

    Args:
        source: Item whose frames are the coarse trajectory.
        num_frames: Frames of the checkpoint's window.
        cond_interval: Fine frames between two coarse frames.

    Returns:
        One window item per full group of coarse frames.

    Raises:
        ValueError: If there are fewer coarse frames than one window needs.
    """
    per_window = num_frames // cond_interval
    n_windows = source["trans"].shape[0] // per_window
    if n_windows < 1:
        msg = (
            f"upsampling needs at least {per_window} coarse frames per "
            f"window, the input has {source['trans'].shape[0]}"
        )
        raise ValueError(msg)
    n_res = source["seqres"].shape[0]
    windows = []
    for k in range(n_windows):
        coarse = select_frames(
            source, slice(k * per_window, (k + 1) * per_window)
        )
        win = dict(coarse)
        win["trans"] = source["trans"].new_zeros(num_frames, n_res, 3)
        win["rots"] = (
            torch.eye(3, dtype=source["rots"].dtype)
            .expand(num_frames, n_res, 3, 3)
            .clone()
        )
        win["torsions"] = source["torsions"].new_zeros(num_frames, n_res, 7, 2)
        for key in FRAME_KEYS:
            win[key][::cond_interval] = coarse[key]
        windows.append(win)
    return windows
