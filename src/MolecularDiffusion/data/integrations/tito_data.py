"""TITO data: two frames of one molecule and the lag between them.

TITO learns ``p(x(t + lag) | x(t))`` from molecular dynamics trajectories.
Nothing in the platform's dataset classes holds a trajectory, so this
``data._target_`` DataModule (seam S14) builds the pairs itself. The layout
on disk (written by the dataset converter, no HDF5 in package code):

* ``<root>/topology.db``: a graph3d ASE db with one row per trajectory (the
  molecule's atoms, bonds and formal charges, written by
  ``runmodes/data/graph3d_import.write_graph3d_db``). The extras
  ``traj_id`` and ``dt_ps`` (frame spacing in ps) and the stored ``split``
  (``train`` / ``val`` / ``test``) ride along.
* ``<root>/traj_<traj_id:06d>.npy``: float32 ``(frames, atoms, 3)`` in
  Angstrom, opened with ``mmap_mode="r"``.

Each item is a graph3d ``Data`` of the *target* frame plus ``pos_cond`` (the
start frame), ``x_base`` (unit-std noise, centred, rotated onto the target:
upstream's noise coupling, ``datasets.py:53-66``) and ``lag_ps``. The lag is
uniform in whole frames up to ``max_lag_ps``, drawn per item from the torch
RNG. ``x`` stays the atom one-hot because ``cli/train.py`` reads the node
feature width from ``train_set[0].x``. No item key contains ``index`` except
``bond_index`` (PyG would increment it).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from MolecularDiffusion.data.dataloader import graph_collate
from MolecularDiffusion.utils.metrics.geom_metrics import kabsch_align

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

SPLIT_ALIASES = {
    "train": ("train",),
    "valid": ("val", "valid", "validation"),
    "test": ("test",),
}


def _centred(frame: np.ndarray) -> torch.Tensor:
    """A frame copied out of the memory map, centred on its mean."""
    x = torch.from_numpy(np.array(frame, dtype=np.float32))
    return x - x.mean(0, keepdim=True)


class TitoDataset(Dataset[Data]):
    """Every start frame of a set of trajectories, with a random lag each.

    Args:
        graphs: per trajectory, the graph3d ``Data`` of its molecule.
        paths: per trajectory, its ``traj_<id>.npy``.
        dt_ps: per trajectory, the frame spacing in ps.
        max_lag_ps: largest lag in ps. A trajectory's start frames are those
            with a real frame ``max_lag_ps`` later, as upstream
            (``datasets.py:84-96``).
        starts_per_trajectory: keep at most this many, evenly spaced start
            frames per trajectory (``None`` keeps all). Bounds a smoke run.
    """

    def __init__(  # noqa: D107
        self,
        graphs: Sequence[Data],
        paths: Sequence[Path],
        dt_ps: Sequence[float],
        max_lag_ps: float,
        starts_per_trajectory: int | None = None,
    ) -> None:
        self.graphs = list(graphs)
        self.paths = list(paths)
        self.dt_ps = [float(d) for d in dt_ps]
        self.max_steps = [int(max(max_lag_ps / d, 1)) for d in self.dt_ps]
        self._maps: dict[int, np.ndarray] = {}
        self._n_starts = []
        traj_of, start_of = [], []
        for k, steps in enumerate(self.max_steps):
            n_frames = self._traj(k).shape[0]
            n_valid = max(0, n_frames - steps)
            starts = np.arange(n_valid)
            if starts_per_trajectory and n_valid > starts_per_trajectory:
                starts = np.unique(
                    np.linspace(0, n_valid - 1, starts_per_trajectory).round()
                ).astype(int)
            if not len(starts):
                logger.warning(
                    "%s has %d frames, none with %g ps after it: no items",
                    self.paths[k].name,
                    n_frames,
                    max_lag_ps,
                )
            self._n_starts.append(n_valid)
            traj_of.append(np.full(len(starts), k))
            start_of.append(starts)
        self._traj_of = (
            np.concatenate(traj_of) if traj_of else np.zeros(0, int)
        )
        self._start_of = (
            np.concatenate(start_of) if start_of else np.zeros(0, int)
        )

    def __getstate__(self) -> dict[str, Any]:
        """Drop the memory maps: a worker reopens them (pickling copies)."""
        return {**self.__dict__, "_maps": {}}

    def _traj(self, k: int) -> np.ndarray:
        """Trajectory ``k``, memory-mapped on first use."""
        if k not in self._maps:
            self._maps[k] = np.load(self.paths[k], mmap_mode="r")
        return self._maps[k]

    def __len__(self) -> int:
        """Number of start frames."""
        return len(self._start_of)

    def __getitem__(self, i: int) -> Data:
        """A start frame, a random lag later frame, and rotated noise."""
        k, start = int(self._traj_of[i]), int(self._start_of[i])
        graph = self.graphs[k]
        steps = int(torch.randint(1, self.max_steps[k] + 1, (1,)))
        traj = self._traj(k)
        pos_cond = _centred(traj[start])
        pos = _centred(traj[start + steps])
        # Noise and target are both centred, so kabsch_align only rotates.
        noise = torch.randn_like(pos)
        noise -= noise.mean(0, keepdim=True)
        x_base = torch.from_numpy(
            kabsch_align(noise.numpy(), pos.numpy()).astype(np.float32)
        )
        return Data(
            x=graph.x,
            pos=pos,
            pos_cond=pos_cond,
            x_base=x_base - x_base.mean(0, keepdim=True),
            lag_ps=torch.tensor([steps * self.dt_ps[k]]),
            z=graph.z,
            atom_idx=graph.atom_idx,
            bond_index=graph.bond_index,
            bond_type=graph.bond_type,
            n_nodes=graph.n_nodes,
            num_nodes=int(graph.n_nodes),
        )

    def start_pool(self, limit: int, seed: int = 0) -> list[Data]:
        """One seeded random start frame per molecule, up to ``limit``.

        The task keeps these for the training-time analysis (``sample()``),
        which needs start frames of molecules like the training set's.
        """
        rng = np.random.default_rng(seed)
        pool = []
        for k in range(min(limit, len(self.graphs))):
            if not self._n_starts[k]:
                continue
            graph = self.graphs[k]
            frame = int(rng.integers(0, self._n_starts[k]))
            pool.append(
                Data(
                    pos=_centred(self._traj(k)[frame]),
                    z=graph.z,
                    atom_idx=graph.atom_idx,
                    fc=graph.fc,
                    bond_index=graph.bond_index,
                    bond_type=graph.bond_type,
                    n_nodes=graph.n_nodes,
                    num_nodes=int(graph.n_nodes),
                )
            )
        return pool


class TitoDataModule:
    """DataModule contract: ``load()`` and the three split attributes.

    Args:
        root: directory with ``topology.db`` and the ``traj_*.npy`` files.
        atom_vocab: element symbols, in the one-hot order of the data.
        batch_size: molecules per batch.
        num_workers: kept for the config; the engine's own
            ``engine.num_workers`` sets the loader workers.
        max_lag_ps: largest lag in ps (set it to ``${tasks.max_lag}``).
        starts_per_trajectory: cap on start frames per trajectory.
        task_type: passed by ``cli/train.py``, unused.
        **kwargs: other bundled-config keys (``data_type`` ...), unused.
    """

    def __init__(  # noqa: D107, PLR0913
        self,
        root: str,
        atom_vocab: Sequence[str],
        batch_size: int = 32,
        num_workers: int = 0,
        max_lag_ps: float = 5000.0,
        starts_per_trajectory: int | None = None,
        task_type: str = "diffusion_tito",
        **kwargs: Any,
    ) -> None:
        self.root = Path(root)
        self.atom_vocab = list(atom_vocab)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_lag_ps = float(max_lag_ps)
        self.starts_per_trajectory = starts_per_trajectory
        self.task_type = task_type
        self.kwargs = kwargs
        self.train_set: TitoDataset | None = None
        self.valid_set: TitoDataset | None = None
        self.test_set: TitoDataset | None = None
        self.collate_fn = graph_collate

    def load(self) -> None:
        """Read the topology db and build the three splits.

        Raises:
            FileNotFoundError: ``root`` has no ``topology.db``.
            ValueError: the db has no training molecule.
        """
        # Lazy: graph3d_dataset must not be the first import of a process.
        from MolecularDiffusion.data.datasets.graph3d_dataset import (  # noqa: PLC0415
            Graph3DDataset,
        )

        db = self.root / "topology.db"
        if not db.exists():
            msg = (
                f"{db} not found: data.root must hold topology.db + traj_*.npy"
            )
            raise FileNotFoundError(msg)
        # __new__ + load_db: the dataset's own constructor would also write a
        # processed pickle next to the data, and this db is small.
        topology = Graph3DDataset.__new__(Graph3DDataset)
        topology.load_db(
            str(db),
            atom_vocab=self.atom_vocab,
            target_fields=["traj_id", "dt_ps"],
            compute_stats=False,
            kekulize=False,
        )
        sets = {}
        for name, aliases in SPLIT_ALIASES.items():
            rows = [i for i, s in enumerate(topology.splits) if s in aliases]
            sets[name] = TitoDataset(
                [topology.graph_data_list[i] for i in rows],
                [
                    self.root
                    / f"traj_{int(topology.targets['traj_id'][i]):06d}.npy"
                    for i in rows
                ],
                [topology.targets["dt_ps"][i] for i in rows],
                self.max_lag_ps,
                self.starts_per_trajectory,
            )
        if not len(sets["train"]):
            msg = f"{db} has no usable training frames (split 'train')"
            raise ValueError(msg)
        self.train_set = sets["train"]
        self.valid_set = sets["valid"]
        self.test_set = sets["test"]
        logger.info(
            "TITO frames: train=%d valid=%d test=%d (%d molecules)",
            len(self.train_set),
            len(self.valid_set),
            len(self.test_set),
            len(topology.graph_data_list),
        )
