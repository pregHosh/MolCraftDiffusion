"""MDGen data: windows of molecular dynamics trajectories of peptides.

Nothing in the platform's dataset classes holds a trajectory of a backbone,
so this ``data._target_`` DataModule (seam S14) builds the windows itself,
following upstream's ``MDGenDataset`` (``mdgen/dataset.py``, MIT). The layout
on disk is upstream's (written by the dataset converter of the integration;
no MD toolkit in package code):

* ``<root>/<name><suffix>.npy``: float32 ``(frames, residues, 14, 3)`` heavy
  atom coordinates in Angstrom (atom14 slots, zeros where a residue has no
  atom), opened with ``mmap_mode="r"``. ATLAS proteins have three replicates,
  ``<name>_R1`` to ``<name>_R3``.
* a split csv with columns ``name`` and ``seqres`` (one-letter sequence).

An item is a window of ``num_frames`` consecutive frames at a random start,
as the frame items of :mod:`MolecularDiffusion.modules.models.mdgen.tokens`:
``trans``, ``rots``, ``torsions``, ``torsion_mask``, ``seqres`` and ``mask``.
Frames and torsions are computed on the full chain first and ATLAS proteins
are cropped (or padded) afterwards, because the torsions at the edge of a
crop depend on the neighbour the crop removes (``dataset.py:50-89``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from torch.utils.data import Dataset, default_collate

from MolecularDiffusion.data.integrations.mdgen_residues import (
    RESTYPE_ORDER,
    Item,
    frame_item,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Entries of an item that carry the residue axis first / second.
_PER_RESIDUE = ("torsion_mask", "seqres", "mask")
_PER_FRAME_RESIDUE = ("trans", "rots", "torsions")


def crop_or_pad(item: Item, crop: int, start: int) -> Item:
    """Fit an item to ``crop`` residues (ATLAS): a window or zero padding.

    Args:
        item: Full-chain frame item.
        crop: Residues of the result.
        start: First residue of the window when the chain is longer.

    Returns:
        The cropped item, or the padded one (identity frames, zero torsions,
        residue type 0 and mask 0 on the padding).
    """
    n_res = item["seqres"].shape[0]
    if n_res > crop:
        window = slice(start, start + crop)
        return {
            **{k: item[k][:, window] for k in _PER_FRAME_RESIDUE},
            **{k: item[k][window] for k in _PER_RESIDUE},
        }
    if n_res < crop:
        pad, n_frames = crop - n_res, item["trans"].shape[0]
        eye = torch.eye(3, dtype=item["rots"].dtype).expand(
            n_frames, pad, 3, 3
        )
        out = dict(item)
        out["trans"] = torch.cat(
            [item["trans"], item["trans"].new_zeros(n_frames, pad, 3)], 1
        )
        out["rots"] = torch.cat([item["rots"], eye], 1)
        out["torsions"] = torch.cat(
            [
                item["torsions"],
                item["torsions"].new_zeros(n_frames, pad, 7, 2),
            ],
            1,
        )
        for key in _PER_RESIDUE:
            out[key] = torch.cat(
                [item[key], item[key].new_zeros((pad, *item[key].shape[1:]))]
            )
        return out
    return item


class MDGenDataset(Dataset[Item]):
    """Random windows of the trajectories listed in a split csv.

    Args:
        root: Directory of the ``<name><suffix>.npy`` arrays.
        split: Csv with columns ``name`` and ``seqres``.
        num_frames: Frames of a window.
        suffix: Appended to the name to find the array (``_i100`` ...).
        frame_interval: Take every n-th frame first (0 or 1: all).
        atlas: ATLAS proteins: pick one of three replicates at random and
            crop or pad to ``crop`` residues.
        crop: Residues of an ATLAS item.
        repeat: Times the split is repeated per epoch.
    """

    def __init__(  # noqa: PLR0913 - upstream's dataset arguments
        self,
        root: str | Path,
        split: str | Path,
        *,
        num_frames: int,
        suffix: str = "",
        frame_interval: int = 0,
        atlas: bool = False,
        crop: int = 256,
        repeat: int = 1,
    ) -> None:
        """Index the split's trajectories; arguments are described above."""
        self.root = Path(root)
        table = pd.read_csv(split, index_col="name")
        self.names = [str(n) for n in table.index]
        self.seqres = {str(n): str(s) for n, s in table["seqres"].items()}
        self.num_frames = int(num_frames)
        self.suffix = suffix
        self.frame_interval = int(frame_interval)
        self.atlas = atlas
        self.crop = int(crop)
        self.repeat = int(repeat)
        self._maps: dict[str, np.ndarray] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop the memory maps: a worker reopens them (pickling copies)."""
        return {**self.__dict__, "_maps": {}}

    def __len__(self) -> int:
        """Windows per epoch: the split, ``repeat`` times."""
        return self.repeat * len(self.names)

    def _array(self, name: str) -> np.ndarray:
        """The trajectory of ``name``, memory-mapped on first use."""
        if name not in self._maps:
            path = self.root / f"{name}{self.suffix}.npy"
            arr = np.load(path, mmap_mode="r")
            self._maps[name] = (
                arr[:: self.frame_interval] if self.frame_interval else arr
            )
        return self._maps[name]

    def _window(
        self,
        name: str,
        replicate: int | None,
        start: int | None,
        crop_at: int | None,
        *,
        pad: bool = True,
    ) -> Item:
        """One window of one trajectory (``None``: draw from the torch RNG)."""
        full = f"{name}_R{replicate}" if self.atlas else name
        arr = self._array(full)
        n_frames = arr.shape[0]
        if n_frames <= self.num_frames:
            msg = (
                f"{full}{self.suffix}.npy has {n_frames} frames (after "
                "frame_interval), a window needs more than "
                f"{self.num_frames}"
            )
            raise ValueError(msg)
        if start is None:
            # Upstream's np.random.choice(arange(n - num_frames)): the last
            # valid start is never drawn.
            start = int(torch.randint(0, n_frames - self.num_frames, (1,)))
        window = torch.from_numpy(
            np.array(arr[start : start + self.num_frames], dtype=np.float32)
        )
        seqres = torch.tensor([RESTYPE_ORDER[c] for c in self.seqres[name]])
        item = frame_item(window, seqres)
        n_res = seqres.shape[0]
        if self.atlas and (n_res > self.crop or (pad and n_res < self.crop)):
            if crop_at is None:
                crop_at = int(
                    torch.randint(0, max(n_res - self.crop, 0) + 1, (1,))
                )
            item = crop_or_pad(item, self.crop, crop_at)
        return item

    def __getitem__(self, idx: int) -> Item:
        """A random window of trajectory ``idx`` (modulo the split)."""
        name = self.names[idx % len(self.names)]
        replicate = int(torch.randint(1, 4, (1,))) if self.atlas else None
        return self._window(name, replicate, None, None)

    def start_pool(self, limit: int, seed: int = 0) -> list[Item]:
        """One seeded window per trajectory, up to ``limit``, never padded.

        The task keeps these for the training-time analysis (``sample()``),
        which needs start windows of the training set's peptides.
        """
        gen = torch.Generator().manual_seed(seed)
        pool = []
        for name in self.names[:limit]:
            arr = self._array(f"{name}_R1" if self.atlas else name)
            start = int(
                torch.randint(
                    0, arr.shape[0] - self.num_frames, (1,), generator=gen
                )
            )
            n_res = len(self.seqres[name])
            crop_at = int(
                torch.randint(
                    0, max(n_res - self.crop, 0) + 1, (1,), generator=gen
                )
            )
            pool.append(
                self._window(
                    name, 1 if self.atlas else None, start, crop_at, pad=False
                )
            )
        return pool


class MDGenDataModule:
    """DataModule contract: ``load()`` and the three split attributes.

    Args:
        root: Directory of the ``.npy`` trajectories.
        train_split: Csv of the training peptides.
        val_split: Csv of the validation peptides (``None``: the training
            split, which is only fit for a smoke run).
        test_split: Csv of the test peptides (``None``: the validation one).
        suffix: Appended to a name to find its array.
        num_frames: Frames of a window (set it to ``${tasks.num_frames}``).
        crop: ATLAS crop (set it to ``${tasks.crop}``).
        frame_interval: Take every n-th frame first.
        atlas: ATLAS proteins (replicates, crop and pad).
        val_repeat: Times the validation split is repeated.
        atom_vocab: Element symbols of the task's one-hot (read by
            ``cli/train.py``).
        batch_size: Windows per batch.
        num_workers: Kept for the config; the engine's own
            ``engine.num_workers`` sets the loader workers.
        task_type: Passed by ``cli/train.py``, unused.
        **kwargs: Other bundled-config keys (``data_type`` ...), unused.
    """

    def __init__(  # noqa: PLR0913 - the Hydra key surface
        self,
        root: str,
        train_split: str,
        val_split: str | None = None,
        test_split: str | None = None,
        suffix: str = "",
        num_frames: int = 1000,
        crop: int = 4,
        frame_interval: int = 0,
        atlas: bool = False,  # noqa: FBT001, FBT002
        val_repeat: int = 1,
        atom_vocab: Sequence[str] = ("C", "N", "O", "S"),
        batch_size: int = 8,
        num_workers: int = 0,
        task_type: str = "diffusion_mdgen",
        **kwargs: Any,
    ) -> None:
        """Store the data settings; the arguments are described above."""
        self.root = Path(root)
        self.splits = (train_split, val_split, test_split)
        self.suffix = suffix
        self.num_frames = num_frames
        self.crop = crop
        self.frame_interval = frame_interval
        self.atlas = atlas
        self.val_repeat = val_repeat
        self.atom_vocab = list(atom_vocab)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.task_type = task_type
        self.kwargs = kwargs
        self.train_set: MDGenDataset | None = None
        self.valid_set: MDGenDataset | None = None
        self.test_set: MDGenDataset | None = None
        self.collate_fn = default_collate

    def _csv(self, name: str) -> Path:
        """A split csv as given, or relative to ``root``."""
        path = Path(name)
        return path if path.exists() else self.root / name

    def load(self) -> None:
        """Build the three splits.

        Raises:
            FileNotFoundError: A split csv or ``root`` is missing.
        """
        train, val, test = self.splits
        if not self.root.is_dir():
            msg = f"data.root {self.root} is not a directory"
            raise FileNotFoundError(msg)
        if val is None:
            logger.warning(
                "no val_split: validating on the training split "
                "(smoke use only)"
            )
        common: dict[str, Any] = {
            "num_frames": self.num_frames,
            "suffix": self.suffix,
            "frame_interval": self.frame_interval,
            "atlas": self.atlas,
            "crop": self.crop,
        }
        self.train_set = MDGenDataset(self.root, self._csv(train), **common)
        self.valid_set = MDGenDataset(
            self.root,
            self._csv(val or train),
            repeat=self.val_repeat,
            **common,
        )
        self.test_set = MDGenDataset(
            self.root, self._csv(test or val or train), **common
        )
        logger.info(
            "MDGen windows: train=%d valid=%d test=%d",
            len(self.train_set),
            len(self.valid_set),
            len(self.test_set),
        )
