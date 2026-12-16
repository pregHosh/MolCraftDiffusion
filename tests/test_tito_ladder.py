"""Correctness ladder for the TITO port (arXiv:2510.07589).

The model is a port with no parent in the platform, so the rungs are:

* L0, analytic invariants of the network, the interpolant and the loss;
* L1, an exact toy problem for the sampler (Gaussian target, known velocity);
* L2, n/a: no parent (skipped test below, so the report says so);
* L3, one-batch overfit of the real task.

Everything runs on the CPU in seconds with synthetic molecules. The
network's vector features are random on every call (as upstream's), so every
comparison either fixes them through ``vec_noise`` or replaces the network
by a stub.
"""

# ruff: noqa: PLR2004 - the tests compare against expected numbers
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch import nn
from torch_geometric.data import Batch, Data

# Import order: graph3d_dataset must not be the first import of a process.
import MolecularDiffusion.data.dataset  # noqa: F401
from MolecularDiffusion.data.dataloader import graph_collate
from MolecularDiffusion.data.integrations.tito_data import (
    TitoDataModule,
    TitoDataset,
)
from MolecularDiffusion.modules.models.tito.embedding import PositionalEncoder
from MolecularDiffusion.modules.models.tito.graph import (
    Condition,
    bond_edges,
    fully_connected_edges,
    typed_edges,
)
from MolecularDiffusion.modules.models.tito.velocity import PainnCondVelocity
from MolecularDiffusion.modules.tasks.flow.tito import (
    ModelTaskFactory,
    TitoTask,
    euler_integrate,
    perceive_bond_classes,
)
from MolecularDiffusion.runmodes.data.graph3d_import import write_graph3d_db
from MolecularDiffusion.utils.chem.molgraph_utils import remove_mean_pyG

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

VOCAB = ["H", "C", "N", "O", "F", "S"]
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O"}
SCALE = 2.0

#: Methanol, and benzene in its Kekule form (the form the conformer pool
#: hands the task); bonds are upper-triangular (i < j) with platform classes.
METHANOL = {
    "z": [6, 8, 1, 1, 1, 1],
    "bonds": [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)],
    "cls": [1, 1, 1, 1, 1],
}
BENZENE = {
    "z": [6] * 6 + [1] * 6,
    "bonds": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)]
    + [(i, i + 6) for i in range(6)],
    "cls": [1, 2, 1, 2, 1, 2] + [1] * 6,
}


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _centred(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(0, keepdim=True)


def _item(mol: dict[str, Any], seed: int, *, aromatic: bool = False) -> Data:
    """A pool-style graph3d item with random coordinates (Angstrom)."""
    g = torch.Generator().manual_seed(seed)
    n = len(mol["z"])
    cls = list(mol["cls"])
    if aromatic:
        cls = [4 if c in (1, 2) and k < 6 else c for k, c in enumerate(cls)]
    atom_idx = torch.tensor([VOCAB.index(SYMBOL[z]) for z in mol["z"]])
    return Data(
        x=torch.nn.functional.one_hot(atom_idx, len(VOCAB)).float(),
        pos=_centred(torch.randn(n, 3, generator=g) * 1.2),
        z=torch.tensor(mol["z"]),
        atom_idx=atom_idx,
        fc=torch.zeros(n, dtype=torch.long),
        bond_index=torch.tensor(mol["bonds"]).t().contiguous(),
        bond_type=torch.tensor(cls),
        n_nodes=n,
        num_nodes=n,
    )


def _pair_batch(lags: tuple[float, float] = (10.0, 30.0)) -> Batch:
    """Two frame pairs in the layout ``TitoDataset`` produces."""
    items = []
    for k, mol in enumerate((METHANOL, BENZENE)):
        base = _item(mol, 10 + k)
        start = _item(mol, 20 + k)
        g = torch.Generator().manual_seed(30 + k)
        items.append(
            Data(
                pos=base.pos,
                pos_cond=start.pos,
                x_base=_centred(torch.randn(base.num_nodes, 3, generator=g)),
                lag_ps=torch.tensor([lags[k]]),
                z=base.z,
                bond_index=base.bond_index,
                bond_type=base.bond_type,
                num_nodes=base.num_nodes,
            )
        )
    return Batch.from_data_list(items)


class _Stub(nn.Module):
    """Stands in for the velocity network and records its calls."""

    def __init__(self, fn: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.fn = fn
        self.calls: list[tuple[torch.Tensor, torch.Tensor, Condition]] = []

    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        cond: Condition,
        vec_noise: torch.Tensor | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        self.calls.append((t.clone(), x_t.clone(), cond))
        return self.fn(t, x_t, cond)


def _task(score: nn.Module, **kwargs: Any) -> TitoTask:
    options = {
        "atom_vocab": VOCAB,
        "task_type": "diffusion_tito",
        "max_lag": 100.0,
        "coord_scale": SCALE,
        "default_steps": 4,
    }
    return TitoTask(score, **{**options, **kwargs})  # type: ignore[arg-type]


def _toward(target: Callable[[Condition], torch.Tensor]) -> Callable[..., Any]:
    """Exact velocity of the linear path to a fixed point ``target(cond)``."""

    def velocity(
        t: torch.Tensor, x_t: torch.Tensor, cond: Condition
    ) -> torch.Tensor:
        gap = (1 - t[cond.batch]).unsqueeze(-1)
        return (target(cond) - x_t) / gap

    return velocity


def _small_net() -> PainnCondVelocity:
    return PainnCondVelocity(
        n_features=16, embedding_layers=1, model_layers=2, max_lag=100.0
    ).eval()


def _network_inputs() -> tuple[
    Condition, torch.Tensor, torch.Tensor, torch.Tensor
]:
    data = Batch.from_data_list(
        [_item(METHANOL, 1), _item(BENZENE, 2, aromatic=True)]
    )
    bond_index, bond_type = bond_edges(data.bond_index, data.bond_type)
    cond = Condition(
        x=data.pos,
        node_type=data.z,
        batch=data.batch,
        bond_index=bond_index,
        bond_type=bond_type,
        lag=torch.tensor([20.0, 70.0]),
    )
    g = torch.Generator().manual_seed(3)
    n = data.num_nodes
    x_t = remove_mean_pyG(torch.randn(n, 3, generator=g), data.batch)
    return (
        cond,
        x_t,
        torch.tensor([0.3, 0.8]),
        torch.randn(n, 16, 3, generator=g),
    )


def _rotation() -> torch.Tensor:
    g = torch.Generator().manual_seed(5)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


# ----------------------------------------------------------------------- L0


def test_l0_released_network_size() -> None:
    """258 tensors and 735,554 weights, as in the released checkpoints."""
    net = PainnCondVelocity(
        n_features=64, embedding_layers=2, model_layers=5, max_lag=5000.0
    )
    state = net.state_dict()
    assert len(state) == 258
    assert sum(v.numel() for v in state.values()) == 735_554
    assert state["embed.1.embedding.weight"].shape == (167, 64)
    assert state["embed.2.embedding.weight"].shape == (13, 64)


def test_l0_positional_encoder_values() -> None:
    enc = PositionalEncoder(dim=8, max_length=10.0)
    x = torch.tensor([0.0, 10.0, 2.5])
    angle = x[:, None] / 10.0 * torch.arange(1, 5) * math.pi
    expected = torch.stack((angle.cos(), angle.sin()), -1).flatten(-2)
    assert torch.allclose(enc(x), expected, atol=1e-6)


def test_l0_fully_connected_edges_match_brute_force() -> None:
    batch = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2])
    got = fully_connected_edges(batch).t().tolist()
    want = [
        [i, j]
        for g in range(3)
        for i in (batch == g).nonzero().flatten().tolist()
        for j in (batch == g).nonzero().flatten().tolist()
        if i != j
    ]
    assert got == want


def test_l0_typed_adjacency_is_symmetric_and_typed() -> None:
    data = Batch.from_data_list(
        [_item(METHANOL, 1), _item(BENZENE, 2, aromatic=True)]
    )
    bond_index, bond_type = bond_edges(data.bond_index, data.bond_type)
    edge_index, edge_type = typed_edges(data.batch, bond_index, bond_type)
    n = data.num_nodes
    adj = torch.full((n, n), -1)
    adj[edge_index[0], edge_index[1]] = edge_type
    assert (adj == adj.T).all()
    same = data.batch[:, None] == data.batch[None, :]
    assert ((adj >= 0) == (same & ~torch.eye(n, dtype=torch.bool))).all()
    expect = torch.zeros(n, n, dtype=torch.long)
    for (i, j), c in zip(
        data.bond_index.t().tolist(), data.bond_type.tolist(), strict=True
    ):
        expect[i, j] = expect[j, i] = (0, 1, 2, 3, 12)[c]
    assert (adj.clamp(min=0) == expect).all()
    assert 12 in edge_type.tolist()


def test_l0_rotation_and_translation_equivariance() -> None:
    net = _small_net()
    cond, x_t, t, vec = _network_inputs()
    out = net(t, x_t, cond, vec)
    rot = _rotation()
    moved = cond._replace(x=cond.x @ rot.T + torch.tensor([1.5, -2.0, 0.7]))
    shifted = x_t @ rot.T + torch.tensor([-3.0, 0.4, 2.2])
    out_moved = net(t, shifted, moved, vec @ rot.T)
    assert torch.allclose(out_moved, out @ rot.T, atol=2e-4)


def test_l0_permutation_equivariance() -> None:
    net = _small_net()
    cond, x_t, t, vec = _network_inputs()
    out = net(t, x_t, cond, vec)
    g = torch.Generator().manual_seed(9)
    perm = torch.cat(
        [torch.randperm(6, generator=g), 6 + torch.randperm(12, generator=g)]
    )
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm))
    permuted = cond._replace(
        x=cond.x[perm],
        node_type=cond.node_type[perm],
        bond_index=inv[cond.bond_index],
    )
    out_perm = net(t, x_t[perm], permuted, vec[perm])
    assert torch.allclose(out_perm, out[perm], atol=2e-4)


def test_l0_output_is_centred_per_molecule() -> None:
    cond, x_t, t, vec = _network_inputs()
    out = _small_net()(t, x_t, cond, vec)
    total = torch.zeros(2, 3).index_add_(0, cond.batch, out)
    assert total.abs().max() < 1e-5


def test_l0_network_tells_mirror_images_apart() -> None:
    """The cross product makes the network SE(3), not E(3), equivariant.

    A mirror image is not mapped to the mirrored output. Dropping the cross
    product from the message (or using the wrong operand) would make the
    network reflection-equivariant and fail here.
    """
    net = _small_net()
    cond, x_t, t, vec = _network_inputs()
    out = net(t, x_t, cond, vec)
    mirror = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    out_mirror = net(
        t, x_t @ mirror.T, cond._replace(x=cond.x @ mirror.T), vec @ mirror.T
    )
    assert (out_mirror - out @ mirror.T).abs().max() > 1e-3


@pytest.mark.parametrize("t_value", [0.0, 1.0])
def test_l0_interpolant_endpoints(
    monkeypatch: pytest.MonkeyPatch, t_value: float
) -> None:
    stub = _Stub(lambda _t, x, _c: torch.zeros_like(x))
    task = _task(stub)
    batch = _pair_batch()
    monkeypatch.setattr(
        torch, "rand", lambda n, **kw: torch.full((n,), t_value, **kw)
    )
    monkeypatch.setattr(
        torch, "randn_like", lambda x, **_: torch.zeros_like(x)
    )
    task(batch)
    x_t = stub.calls[0][1]
    expected = batch.pos / SCALE if t_value == 1.0 else batch.x_base
    assert torch.allclose(x_t, expected, atol=1e-6)


def test_l0_oracle_velocity_has_zero_loss() -> None:
    batch = _pair_batch()
    target = batch.pos / SCALE - batch.x_base
    oracle = _task(_Stub(lambda _t, _x, _c: target))
    loss, stats = oracle(batch)
    assert loss.abs() < 1e-10
    assert stats["loss"].abs() < 1e-10
    pred, tgt = oracle.predict_and_target(batch)
    assert pred.shape == tgt.shape
    assert oracle.evaluate(pred, tgt)["val_loss"].abs() < 1e-10
    # Zero velocity: the loss is the mean over atoms of the squared norm.
    zero = _task(_Stub(lambda _t, x, _c: torch.zeros_like(x)))
    expected = target.square().sum(-1).mean()
    assert torch.allclose(zero(batch)[0], expected)


def test_l0_coordinate_scale_round_trip() -> None:
    """A velocity to the start frame returns it (scale, centring, grid)."""
    stub = _Stub(_toward(lambda c: c.x))
    task = _task(stub, coord_scale=2.77)
    item = _item(BENZENE, 4)
    positions, segments, extra = task.generate_conformers(
        [item, item], lag_ps=40.0
    )
    assert extra is None
    assert segments.tolist() == [0] * 12 + [1] * 12
    for k in range(2):
        assert torch.allclose(positions[segments == k], item.pos, atol=1e-4)
    # the lag reaches the network in ps, unscaled
    assert all(torch.all(c.lag == 40.0) for _, _, c in stub.calls)


@pytest.mark.parametrize("lag", [None, 0.0, -1.0, 100.5])
def test_l0_lag_guard_names_the_config_key(lag: float | None) -> None:
    task = _task(_Stub(_toward(lambda c: c.x)))
    with pytest.raises(
        ValueError, match=r"interference\.sampler_kwargs\.lag_ps"
    ):
        task.generate_conformers([_item(METHANOL, 1)], lag_ps=lag)
    task.generate_conformers([_item(METHANOL, 1)], lag_ps=100.0)


def test_l0_step_override_reaches_the_sampler() -> None:
    stub = _Stub(_toward(lambda c: c.x))
    task = _task(stub, default_steps=40)
    item = _item(METHANOL, 1)
    task.model.T = 5  # what cli/generate.py's total_step override sets
    task.generate_conformers([item], lag_ps=10.0)
    assert len(stub.calls) == 5
    task.generate_conformers([item], lag_ps=10.0, num_steps=3)
    assert len(stub.calls) == 8


def test_l0_rollout_feeds_each_frame_back_as_the_next_start() -> None:
    stub = _Stub(_toward(lambda c: 2 * c.x))
    task = _task(stub)
    item = _item(METHANOL, 6)
    positions, segments, _ = task.generate_conformers(
        [item] * 3, lag_ps=25.0, rollout=True, num_steps=5
    )
    for k in range(3):
        frame = positions[segments == k]
        assert torch.allclose(frame, item.pos * 2 ** (k + 1), atol=1e-4)
    assert len(stub.calls) == 15
    with pytest.raises(ValueError, match="one molecule"):
        task.generate_conformers(
            [item, _item(METHANOL, 7)], lag_ps=25.0, rollout=True
        )


def test_l0_aromaticity_is_perceived_again() -> None:
    """Kekule input (what the conformer pool gives) turns aromatic (4)."""
    item = _item(BENZENE, 1)
    assert item.bond_type.tolist() == [1, 2, 1, 2, 1, 2] + [1] * 6
    assert perceive_bond_classes(item).tolist() == [4] * 6 + [1] * 6


def test_l0_factory_refuses_what_it_does_not_port() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        ModelTaskFactory(atom_vocab=VOCAB, virtual_node=True)
    with pytest.raises(ValueError, match="unsupported"):
        ModelTaskFactory(atom_vocab=VOCAB, cutoff=5.0)
    with pytest.raises(ValueError, match="atom_vocab"):
        ModelTaskFactory().build()
    with pytest.raises(ValueError, match="unknown element"):
        ModelTaskFactory(atom_vocab=["H", "Xx"]).build()


def test_l0_sample_pads_and_needs_a_pool() -> None:
    task = ModelTaskFactory(
        atom_vocab=VOCAB, n_features=16, embedding_layers=1, model_layers=1
    ).build()
    with pytest.raises(RuntimeError, match="gen_conformer"):
        task.sample(nodesxsample=torch.tensor([6]))
    pool = [_item(METHANOL, 1), _item(BENZENE, 2)]
    task.set_pool(pool)
    assert task.n_node_dist == {6: 1, 12: 1}
    assert task.node_dist_model is not None
    assert task.prop_dist_model is None
    one_hot, charges, xyz, mask = task.sample(
        nodesxsample=torch.tensor([6, 12, 6]), num_steps=2
    )
    assert one_hot.shape == (3, 12, len(VOCAB))
    assert charges.shape == (3, 12)
    assert xyz.shape == (3, 12, 3)
    assert mask.sum(1).tolist() == [6, 12, 6]
    assert xyz[0, 6:].abs().sum() == 0
    assert torch.isfinite(xyz).all()


# ----------------------------------------------------------------------- L1


def _gaussian_velocity(mu: float, sigma: float) -> Callable[..., Any]:
    """Marginal velocity of the linear path from N(0, 1) to N(mu, sigma^2)."""

    def velocity(t: float, x: torch.Tensor) -> torch.Tensor:
        var = t * t * sigma**2 + (1 - t) ** 2
        return mu + (t * sigma**2 - (1 - t)) / var * (x - t * mu)

    return velocity


def test_l1_euler_converges_to_the_gaussian_target() -> None:
    mu, sigma = 2.0, 0.5
    x0 = torch.linspace(-3, 3, 25, dtype=torch.float64)
    exact = mu + sigma * x0  # the flow map of the ODE
    velocity = _gaussian_velocity(mu, sigma)
    err = {
        n: (euler_integrate(velocity, x0, n) - exact).abs().max().item()
        for n in (10, 20, 40, 80, 1000)
    }
    assert err[1000] < 5e-3
    assert 1.7 < err[20] / err[40] < 2.3  # first order in the step size
    assert 1.7 < err[40] / err[80] < 2.3


def test_l1_euler_time_grid_is_the_left_grid() -> None:
    times: list[float] = []

    def record(t: float, x: torch.Tensor) -> torch.Tensor:
        times.append(float(t))
        return torch.zeros_like(x)

    euler_integrate(record, torch.zeros(1), 4)
    assert times == [0.0, 0.25, 0.5, 0.75]
    with pytest.raises(ValueError, match="at least 1"):
        euler_integrate(record, torch.zeros(1), 0)


@pytest.mark.parametrize("steps", [1, 7, 40])
def test_l1_a_point_target_is_hit_exactly(steps: int) -> None:
    target = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)

    def velocity(t: float, x: torch.Tensor) -> torch.Tensor:
        return (target - x) / (1 - t)

    x0 = torch.tensor([3.0, 3.0, 3.0], dtype=torch.float64)
    assert torch.allclose(
        euler_integrate(velocity, x0, steps), target, atol=1e-12
    )


# ----------------------------------------------------------------------- L2


@pytest.mark.skip(reason="n/a: no parent")
def test_l2_reduction_to_parent() -> None:
    """TITO has no parent model in the platform."""


# ----------------------------------------------------------------------- L3


def test_l3_one_batch_overfit() -> None:
    task = ModelTaskFactory(
        atom_vocab=VOCAB,
        n_features=24,
        embedding_layers=1,
        model_layers=2,
        max_lag=100.0,
        coord_scale=SCALE,
    ).build()
    batch = _pair_batch()
    opt = torch.optim.Adam(task.parameters(), lr=3e-3)
    losses = []
    for _ in range(100):
        opt.zero_grad()
        loss, _ = task(batch)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert np.isfinite(losses).all()
    assert np.mean(losses[-10:]) < 0.7 * np.mean(losses[:10])


# ------------------------------------------------------------ data pipeline


def _write_trajectory(path: Path, n_atoms: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(30, n_atoms, 3)).astype(np.float32) * 0.05
    traj = np.cumsum(steps, axis=0) + rng.normal(size=(1, n_atoms, 3)).astype(
        np.float32
    )
    np.save(path, traj)
    return traj


def test_data_items_follow_the_training_recipe(tmp_path: Path) -> None:
    traj = _write_trajectory(tmp_path / "traj_000000.npy", 6, 0)
    ds = TitoDataset(
        [_item(METHANOL, 1)],
        [tmp_path / "traj_000000.npy"],
        [5.0],
        max_lag_ps=50.0,
    )
    assert len(ds) == 30 - 10  # starts with a real frame max_lag later
    torch.manual_seed(7)
    item = ds[3]
    torch.manual_seed(7)
    steps = int(torch.randint(1, 11, (1,)))
    noise = _centred(torch.randn(6, 3))
    start = int(ds._start_of[3])  # noqa: SLF001
    assert item.lag_ps.item() == steps * 5.0
    assert torch.allclose(
        item.pos, _centred(torch.from_numpy(traj[start + steps]))
    )
    assert torch.allclose(
        item.pos_cond, _centred(torch.from_numpy(traj[start]))
    )
    # x_base: the noise, rotated (norm kept), centred, optimally aligned
    # onto the target (symmetric cross-covariance).
    assert item.x_base.mean(0).abs().max() < 1e-5
    assert torch.allclose(item.x_base.norm(), noise.norm(), atol=1e-4)
    cov = item.x_base.T @ item.pos
    assert torch.allclose(cov, cov.T, atol=1e-3 * cov.abs().max())
    capped = TitoDataset(
        [_item(METHANOL, 1)],
        [tmp_path / "traj_000000.npy"],
        [5.0],
        max_lag_ps=50.0,
        starts_per_trajectory=5,
    )
    assert len(capped) == 5


def test_data_module_batches_train_the_task(tmp_path: Path) -> None:
    rows = []
    for k, (smiles, split) in enumerate(
        [("CO", "train"), ("c1ccccc1", "train"), ("CCO", "val")]
    ):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=7)
        rows.append((mol, split, {"traj_id": k, "dt_ps": 5.0}))
        _write_trajectory(tmp_path / f"traj_{k:06d}.npy", mol.GetNumAtoms(), k)
    counts = write_graph3d_db(
        iter(rows), str(tmp_path / "topology.db"), source="test", verbose=False
    )
    assert counts["written"] == 3
    data = TitoDataModule(
        root=str(tmp_path), atom_vocab=VOCAB, batch_size=2, max_lag_ps=50.0
    )
    data.load()
    assert (len(data.train_set), len(data.valid_set), len(data.test_set)) == (
        40,
        20,
        0,
    )
    assert data.collate_fn is graph_collate
    batch = data.collate_fn([data.train_set[0], data.train_set[25]])
    assert batch.pos.shape == batch.pos_cond.shape == batch.x_base.shape
    assert batch.lag_ps.shape == (2,)
    assert int(batch.bond_index.max()) < batch.num_nodes
    task = ModelTaskFactory(
        atom_vocab=VOCAB,
        n_features=16,
        embedding_layers=1,
        model_layers=1,
        max_lag=50.0,
        train_set=data.train_set,
    ).build()
    assert task.n_node_dist  # the pool of start frames came from train_set
    loss, _ = task(batch)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in task.parameters() if p.grad is not None]
    assert grads  # (the last start-frame layer's vector update has none)
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
