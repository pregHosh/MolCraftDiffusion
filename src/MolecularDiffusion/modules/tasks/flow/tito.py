"""TITO task: a molecule one time step ahead (arXiv:2510.07589).

The network lives in ``modules/models/tito`` (MIT, see its ``LICENSE``). This
module binds it to the platform's task contract for ``data_type: graph3d``
batches that carry two frames of one molecule (see
``data/integrations/tito_data.py``).

What differs from the other flow tasks:

* The generated object is a *conditional* distribution: the next structure
  given the current one and the lag in ps. Atoms and bonds are inputs; only
  coordinates are sampled.
* Coordinates are divided by ``coord_scale`` (Angstrom) inside the task, so
  the network sees unit-scale numbers, and samples are multiplied back.
  ``coord_scale``, ``max_lag`` and ``default_steps`` are properties of the
  training data and travel with the weights as factory keys.
* Users generate through the conformer mode
  (``interference: gen_conformer``, ``runmodes/generate/tasks_conformer.py``):
  ``generate_conformers(items, lag_ps=...)`` returns one structure per input
  item, or, with ``rollout``, the next frames of one chain. ``sample()``
  exists only for the training-time analysis: it propagates start frames kept
  from the training set.
* Bond types reach the network as RDKit ``BondType`` integers, so aromaticity
  must be RDKit-perceived, not kekulized. The conformer pool kekulizes
  ``.sdf`` and SMILES input, so aromaticity is perceived again per molecule
  (:func:`perceive_bond_classes`).

Checkpoint keys (``hyper_parameters.model_config``): ``task_type``,
``n_features``, ``embedding_layers``, ``model_layers``, ``length_scale``,
``max_lag``, ``coord_scale``, ``default_steps`` and ``atom_vocab``. Weights
are ``task.score.*``, upstream's ``score.*`` without its 12 scalar
``device_tracker`` parameters.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812
from ase.data import atomic_numbers
from torch import nn
from torch_geometric.data import Batch, Data

from MolecularDiffusion.modules.models.edm.en_diffusion import (
    DistributionNodes,
)
from MolecularDiffusion.modules.models.goflow.flow import (
    euler_integrate as _euler_on_grid,
)
from MolecularDiffusion.modules.models.tito.graph import (
    Condition,
    bond_edges,
)
from MolecularDiffusion.modules.models.tito.velocity import PainnCondVelocity
from MolecularDiffusion.utils.chem.molgraph_utils import remove_mean_pyG

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)

#: Std of the noise added to the interpolant (``models/model.py:15``).
INTERPOLANT_SIGMA = 0.001
#: Where the user sets the lag, for error messages.
LAG_KEY = "interference.sampler_kwargs.lag_ps"


def euler_integrate(
    velocity_fn: Callable[[float, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    num_steps: int,
) -> torch.Tensor:
    """Forward (left) Euler from ``t = 0`` to ``t = 1`` in equal steps.

    Upstream's sampler (``models/model.py:75-87``): ``t_i = i / steps`` and
    ``x += dt * v(t_i, x)`` for ``i = 0 .. steps - 1``. The loop is the
    platform's (:func:`goflow.flow.euler_integrate`); this only sets the grid.

    Args:
        velocity_fn: ``v(t, x)``, the velocity at ODE time ``t`` (a 0-d
            tensor).
        x0: the starting point (noise).
        num_steps: number of Euler steps.

    Returns:
        The state at ``t = 1``.

    Raises:
        ValueError: ``num_steps`` is below one.
    """
    if num_steps < 1:
        msg = f"num_steps must be at least 1, got {num_steps}"
        raise ValueError(msg)
    grid = torch.arange(num_steps + 1, dtype=torch.float64, device=x0.device)
    return _euler_on_grid(velocity_fn, x0, grid / num_steps)


def perceive_bond_classes(item: Data) -> torch.Tensor:
    """Bond classes of ``item`` after RDKit re-perceives aromaticity.

    The released weights were trained on RDKit-perceived aromatic bonds
    (class 4), but the conformer pool kekulizes ``.sdf`` and SMILES input
    (alternating single and double). Rebuilding the molecule sanitizes it,
    which perceives aromaticity again; the bond orders are read back in the
    order of ``item.bond_index``.

    Args:
        item: graph3d item with ``z``, ``bond_index``, ``bond_type``, ``fc``.

    Returns:
        ``(E,)`` platform bond classes (1 single .. 4 aromatic).

    Raises:
        ValueError: RDKit reports a bond order the platform has no class for.
    """
    # Lazy: graph3d_dataset must not be the first import of a fresh process.
    from MolecularDiffusion.data.datasets.graph3d_dataset import (  # noqa: PLC0415
        BOND_ORDER_TO_CLASS,
        build_rdkit_mol,
    )

    mol = build_rdkit_mol(
        item.z.cpu().numpy(),
        item.bond_index.cpu().numpy(),
        item.bond_type.cpu().numpy(),
        formal_charge=item.fc.cpu().numpy(),
    )
    classes = []
    for i, j in item.bond_index.t().tolist():
        order = float(mol.GetBondBetweenAtoms(i, j).GetBondTypeAsDouble())
        if order not in BOND_ORDER_TO_CLASS:
            msg = f"bond {i}-{j} has order {order}, which has no bond class"
            raise ValueError(msg)
        classes.append(BOND_ORDER_TO_CLASS[order])
    return torch.tensor(classes, dtype=torch.long)


class TitoTask(nn.Module):
    """Platform task around the TITO velocity network.

    Args:
        score: the velocity network.
        atom_vocab: element symbols, in the one-hot order of the data.
        task_type: checkpoint tag.
        max_lag: largest lag in ps the weights were trained on.
        coord_scale: Angstrom per network length unit.
        default_steps: Euler steps when a call does not say.
    """

    prop_dist_model = None

    def __init__(  # noqa: D107, PLR0913 - the sidecar keys
        self,
        score: PainnCondVelocity,
        *,
        atom_vocab: Sequence[str],
        task_type: str,
        max_lag: float,
        coord_scale: float,
        default_steps: int,
    ) -> None:
        super().__init__()
        self.score = score
        self.atom_vocab = list(atom_vocab)
        self.task_type = task_type
        self.max_lag = float(max_lag)
        self.coord_scale = float(coord_scale)
        self.default_steps = int(default_steps)
        self._pool: list[Data] = []
        # Both assignable (Lightning restores them from a checkpoint).
        self.node_dist_model: DistributionNodes | None = None
        self.n_node_dist: dict[int, int] = {}

    # -- contract plumbing ---------------------------------------------------

    @property
    def model(self) -> TitoTask:
        """The task itself (``task.model.T`` is the S20 step override)."""
        return self

    @property
    def device(self) -> torch.device:
        """Device of the parameters."""
        return next(self.parameters()).device

    @property
    def T(self) -> int:  # noqa: N802 - the platform's step-count name
        """Euler steps used when a call does not give ``num_steps``."""
        return self.default_steps

    @T.setter
    def T(self, steps: int) -> None:  # noqa: N802
        self.default_steps = int(steps)

    def set_pool(self, pool: Sequence[Data]) -> None:
        """Keep start frames for ``sample()`` and set the size histogram."""
        self._pool = list(pool)
        counts: dict[int, int] = {}
        for item in self._pool:
            n = int(item.n_nodes)
            counts[n] = counts.get(n, 0) + 1
        self.n_node_dist = dict(sorted(counts.items()))
        self.node_dist_model = (
            DistributionNodes(self.n_node_dist) if counts else None
        )

    # -- training ------------------------------------------------------------

    def forward(self, batch: Batch) -> tuple[torch.Tensor, dict[str, Any]]:
        """Conditional flow-matching loss of one batch of frame pairs.

        ``T ~ U(0, 1)`` per molecule; ``x_T = T x1 + (1 - T) x0 + 0.001 eps``
        with ``eps`` centred per molecule; the target velocity is ``x1 - x0``
        and the loss the mean over atoms of the squared error
        (``models/model.py:43-64``).

        Args:
            batch: PyG batch with ``pos`` (target frame), ``pos_cond`` (start
                frame), ``x_base`` (noise already in network units), ``lag_ps``
                ``(B,)``, ``z``, ``bond_index`` and ``bond_type``.

        Returns:
            The loss and ``{"loss": loss}`` for logging.
        """
        x1 = batch.pos / self.coord_scale
        x0 = batch.x_base
        t = torch.rand(batch.num_graphs, device=x1.device, dtype=x1.dtype)
        t_node = t[batch.batch].unsqueeze(-1)
        eps = remove_mean_pyG(torch.randn_like(x1), batch.batch)
        x_t = t_node * x1 + (1 - t_node) * x0 + INTERPOLANT_SIGMA * eps
        bond_index, bond_type = bond_edges(batch.bond_index, batch.bond_type)
        cond = Condition(
            x=batch.pos_cond / self.coord_scale,
            node_type=batch.z,
            batch=batch.batch,
            bond_index=bond_index,
            bond_type=bond_type,
            lag=batch.lag_ps,
        )
        velocity = self.score(t, x_t, cond)
        loss = (velocity - (x1 - x0)).square().sum(-1).mean()
        return loss, {"loss": loss.detach()}

    def predict_and_target(
        self, batch: Batch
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

    def _check_lag(self, lag_ps: float | None) -> float:
        """The lag in ps, or an error that names the key to set."""
        if lag_ps is None:
            msg = (
                f"TITO samples the structure a time lag ahead: set {LAG_KEY} "
                f"(ps, 0 < lag <= {self.max_lag:g})."
            )
            raise ValueError(msg)
        lag = float(lag_ps)
        if not 0.0 < lag <= self.max_lag:
            msg = (
                f"{LAG_KEY}={lag:g} ps is outside (0, {self.max_lag:g}], the "
                "lags this model was trained on."
            )
            raise ValueError(msg)
        return lag

    def _batch(self, items: Sequence[Data]) -> Batch:
        """Items as one device batch, with aromaticity perceived once each."""
        seen: dict[int, Data] = {}
        graphs = []
        for item in items:
            if id(item) not in seen:
                seen[id(item)] = Data(
                    pos=item.pos.float(),
                    z=item.z.long(),
                    bond_index=item.bond_index.long(),
                    bond_type=perceive_bond_classes(item),
                    num_nodes=int(item.pos.shape[0]),
                )
            graphs.append(seen[id(item)])
        return Batch.from_data_list(graphs).to(self.device)

    def _flow(
        self,
        graph: Batch,
        x_start: torch.Tensor,
        lag: torch.Tensor,
        steps: int,
        base_std: float,
    ) -> torch.Tensor:
        """One lag step from ``x_start`` (network units): Euler from noise."""
        bond_index, bond_type = bond_edges(graph.bond_index, graph.bond_type)
        cond = Condition(
            x=x_start,
            node_type=graph.z,
            batch=graph.batch,
            bond_index=bond_index,
            bond_type=bond_type,
            lag=lag,
        )
        x0 = remove_mean_pyG(torch.randn_like(x_start) * base_std, graph.batch)

        def velocity(t: float, x: torch.Tensor) -> torch.Tensor:
            t_graph = x.new_full((graph.num_graphs,), float(t))
            return self.score(t_graph, x, cond)

        return euler_integrate(velocity, x0, steps)

    @torch.no_grad()
    def generate_conformers(
        self,
        items: Sequence[Data],
        *,
        lag_ps: float | None = None,
        num_steps: int | None = None,
        rollout: bool = False,
        base_std: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Structures a time lag after the start frame of each item.

        The entry point of the conformer mode. Each item is a graph3d
        ``Data`` whose ``pos`` is the start frame (Angstrom).

        Args:
            items: start structures, one output graph per item.
            lag_ps: time lag in ps, ``0 < lag_ps <= max_lag`` (required; no
                default, because a lag is a physical choice).
            num_steps: Euler steps (default ``default_steps``).
            rollout: if true, ``items`` are ``n`` copies of one molecule and
                the ``n`` outputs are consecutive frames of one chain: frame
                ``k`` (0-based) is ``(k + 1) * lag_ps`` after the start and
                each frame is the next start. If false, the outputs are ``n``
                independent samples one lag after the start.
            base_std: std of the noise the flow starts from, in network
                units (the paper widens it for longer peptides).

        Returns:
            ``(positions (sum n_atoms, 3) in Angstrom, graph index of each
            row, None)``, on the CPU, every graph centred.

        Raises:
            ValueError: the lag is missing or outside ``(0, max_lag]``, or
                ``rollout`` was asked for different molecules.
        """
        lag = self._check_lag(lag_ps)
        steps = self.default_steps if num_steps is None else int(num_steps)
        if rollout:
            if any(item is not items[0] for item in items):
                msg = "rollout propagates one molecule: pass n copies of it"
                raise ValueError(msg)
            logger.info(
                "TITO rollout: one chain of %d frames, %g ps apart",
                len(items),
                lag,
            )
            graph = self._batch(items[:1])
            x = remove_mean_pyG(graph.pos / self.coord_scale, graph.batch)
            lag_vec = x.new_full((1,), lag)
            frames = []
            for _ in items:
                x = self._flow(graph, x, lag_vec, steps, base_std)
                frames.append(x)
            n_atoms = x.shape[0]
            positions = torch.cat(frames)
            segments = torch.arange(len(items)).repeat_interleave(n_atoms)
        else:
            graph = self._batch(items)
            x_start = remove_mean_pyG(
                graph.pos / self.coord_scale, graph.batch
            )
            lag_vec = x_start.new_full((graph.num_graphs,), lag)
            positions = self._flow(graph, x_start, lag_vec, steps, base_std)
            segments = graph.batch.cpu()
        return (positions * self.coord_scale).cpu(), segments, None

    def _pick(self, sizes: torch.Tensor) -> list[Data]:
        """A start frame of the pool for each size (nearest size)."""
        pool_sizes = torch.tensor([int(g.n_nodes) for g in self._pool])
        picked = []
        for n in sizes.tolist():
            nearest = pool_sizes[(pool_sizes - int(n)).abs().argmin()]
            rows = (pool_sizes == nearest).nonzero().flatten()
            picked.append(
                self._pool[int(rows[torch.randint(len(rows), (1,))])]
            )
        return picked

    @torch.no_grad()
    def sample(
        self,
        batch_size: int | None = None,
        nodesxsample: Any = None,
        num_steps: int | None = None,
        **kwargs: Any,  # noqa: ARG002 - mode / n_frames, unused
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propagate start frames of the training set (training-time analysis).

        Draws a start frame of each requested size from the pool kept at
        build time and moves it one step at a lag uniform on
        ``(0, max_lag]``. For generation use ``generate_conformers``.

        Args:
            batch_size: used when ``nodesxsample`` is not given.
            nodesxsample: atom counts; one molecule is returned per entry.
            num_steps: Euler steps (default ``default_steps``).
            **kwargs: ``mode`` / ``n_frames`` from the generator, unused.

        Returns:
            ``(one_hot (B, N, len(atom_vocab)), charges (B, N) atomic numbers,
            coords (B, N, 3), node_mask (B, N))`` on the CPU, padded to the
            largest molecule.

        Raises:
            RuntimeError: the task holds no start frames.
        """
        if not self._pool or self.node_dist_model is None:
            msg = (
                "TITO's sample() propagates start frames kept from the "
                "training set, and this task has none. To generate from a "
                "checkpoint use interference: gen_conformer with "
                f"sample_input and {LAG_KEY}."
            )
            raise RuntimeError(msg)
        if nodesxsample is None:
            nodesxsample = self.node_dist_model.sample(batch_size or 1)
        picked = self._pick(torch.as_tensor(nodesxsample).long().reshape(-1))
        graph = self._batch(picked)
        steps = self.default_steps if num_steps is None else int(num_steps)
        lag = self.max_lag * (1 - torch.rand(len(picked), device=self.device))
        x_start = remove_mean_pyG(graph.pos / self.coord_scale, graph.batch)
        flow = self._flow(graph, x_start, lag, steps, 1.0)
        coords = (
            (flow * self.coord_scale)
            .cpu()
            .split([int(item.pos.shape[0]) for item in picked])
        )
        return self._pack(picked, coords)

    def _pack(
        self, items: Sequence[Data], coords: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad molecules into the platform's ``(one_hot, Z, xyz, mask)``."""
        k = len(self.atom_vocab)
        b, n_max = len(items), max(len(x) for x in coords)
        one_hot = torch.zeros(b, n_max, k)
        charges = torch.zeros(b, n_max, dtype=torch.long)
        xyz = torch.zeros(b, n_max, 3)
        node_mask = torch.zeros(b, n_max)
        for i, (item, x) in enumerate(zip(items, coords, strict=True)):
            n = len(x)
            one_hot[i, :n] = F.one_hot(item.atom_idx.long().cpu(), k).float()
            charges[i, :n] = item.z.long().cpu()
            xyz[i, :n] = x
            node_mask[i, :n] = 1.0
        return one_hot, charges, xyz, node_mask


class ModelTaskFactory:
    """Hydra entry point (``configs/tasks/diffusion_tito.yaml``).

    The defaults are the released Timewarp recipe; the MDQM9 weights use
    ``max_lag: 1000``, ``coord_scale: 2.0754094`` and ``default_steps: 20``.
    ``train_set`` (seam S2) supplies the start frames for the training-time
    analysis. The four ``cutoff`` .. ``temperature`` keys exist only to refuse
    a network the port does not implement: both released checkpoints use the
    values below.

    Args:
        task_type: checkpoint tag.
        n_features: channels of every feature.
        embedding_layers: message-update pairs reading the start frame.
        model_layers: message-update pairs predicting the velocity.
        length_scale: edge-length scale of the start-frame stack.
        max_lag: largest lag in ps the weights were trained on.
        coord_scale: Angstrom per network length unit.
        default_steps: Euler steps when a call does not say.
        cutoff: radius cutoff; only ``None`` (fully connected) is ported.
        virtual_node: only ``False`` is ported.
        n_reduced_features: only ``0`` is ported.
        temperature: only ``False`` is ported.
        sample_pool_limit: start frames kept for ``sample()``.
        atom_vocab: element symbols, in the one-hot order of the data.
        train_set: the training dataset (seam S2).
        **kwargs: platform overrides (seam S1), unused.
    """

    def __init__(  # noqa: D107, PLR0913 - the Hydra key surface
        self,
        task_type: str = "diffusion_tito",
        n_features: int = 64,
        embedding_layers: int = 2,
        model_layers: int = 5,
        length_scale: float = 10.0,
        max_lag: float = 5000.0,
        coord_scale: float = 2.77,
        default_steps: int = 40,
        cutoff: float | None = None,
        virtual_node: bool = False,  # noqa: FBT001, FBT002
        n_reduced_features: int = 0,
        temperature: bool = False,  # noqa: FBT001, FBT002
        sample_pool_limit: int = 2000,
        atom_vocab: Sequence[str] | None = None,
        train_set: Any = None,  # seam S2
        **kwargs: Any,  # noqa: ARG002 - platform overrides (seam S1)
    ) -> None:
        unported = {
            "cutoff": cutoff,
            "virtual_node": virtual_node,
            "n_reduced_features": n_reduced_features,
            "temperature": temperature,
        }
        wrong = {
            k: v for k, v in unported.items() if v not in (None, False, 0)
        }
        if wrong:
            msg = (
                f"the TITO port covers the fully connected network of the "
                f"released checkpoints only; unsupported: {wrong}"
            )
            raise ValueError(msg)
        self.task_type = task_type
        self.network_options: dict[str, Any] = {
            "n_features": n_features,
            "embedding_layers": embedding_layers,
            "model_layers": model_layers,
            "max_lag": max_lag,
            "length_scale": length_scale,
        }
        self.max_lag = max_lag
        self.coord_scale = coord_scale
        self.default_steps = default_steps
        self.sample_pool_limit = sample_pool_limit
        self.atom_vocab = None if atom_vocab is None else list(atom_vocab)
        # "_" keeps the dataset out of the hyper-parameter log.
        self._train_set = train_set
        self.task: TitoTask | None = None

    def build(self) -> TitoTask:
        """Build the task; with a train set, keep its start frames.

        Raises:
            ValueError: no ``atom_vocab``, or an element it cannot embed.
        """
        if not self.atom_vocab:
            msg = (
                "TITO needs atom_vocab, in the data's one-hot order "
                "(MolCraftDiff train injects data.atom_vocab; checkpoints "
                "store it)."
            )
            raise ValueError(msg)
        unknown = [s for s in self.atom_vocab if s not in atomic_numbers]
        if unknown:
            msg = f"atom_vocab has unknown element symbols: {unknown}"
            raise ValueError(msg)
        self.task = TitoTask(
            PainnCondVelocity(**self.network_options),
            atom_vocab=self.atom_vocab,
            task_type=self.task_type,
            max_lag=self.max_lag,
            coord_scale=self.coord_scale,
            default_steps=self.default_steps,
        )
        start_pool = getattr(self._train_set, "start_pool", None)
        if start_pool is not None:
            self.task.set_pool(start_pool(self.sample_pool_limit))
        return self.task
