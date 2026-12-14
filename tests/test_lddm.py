"""LDDM port checks (CPU, seconds, no data download).

LDDM has no parent model in the platform and the source is a repo port, so
there is no L2 here. Covered: L0 invariants (E(3) equivariance of the network,
node permutation, schedule endpoints, oracle loss is zero), L1 (an oracle
predictor drives the sampler to its target exactly), L3 (one batch is
overfitted), and the contract of the hook-only multi-pocket generator.
"""

# ruff: noqa: PLR2004, SLF001, ANN001, PLR0913

from __future__ import annotations

import math
import random

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from rdkit import Chem

from MolecularDiffusion.data.integrations.lddm_constants import ATOM_DECODER
from MolecularDiffusion.data.integrations.lddm_data_utils import (
    Mask,
    Residues,
    collate_entity,
    empty_ligand,
)
from MolecularDiffusion.modules.models.lddm.model import LDDMModel
from MolecularDiffusion.modules.models.lddm.samplers import ForwardEuler
from MolecularDiffusion.modules.tasks.conditional.lddm import (
    LDDMPocketGenerator,
    LDDMTask,
)

N_ATOM = len(ATOM_DECODER)
SMALL = {
    "n_layers": 2,
    "node_h_dim": [24, 8],
    "edge_h_dim": [24, 8],
    "dropout": 0.0,
    "vector_gate": True,
}


def _item(seed: int, n_lig: int = 6, n_pk: int = 12):
    g = torch.Generator().manual_seed(seed)
    pk_x = torch.randn(n_pk, 3, generator=g) * 4
    lig_x = torch.randn(n_lig, 3, generator=g) * 2 + pk_x.mean(0)
    bi = torch.stack([torch.arange(n_lig - 1), torch.arange(1, n_lig)])
    bonds = torch.triu_indices(n_lig, n_lig, offset=1)
    types = torch.zeros(n_lig, n_lig, dtype=torch.long)
    types[bi[0], bi[1]] = 1
    types = types[bonds[0], bonds[1]]
    ligand = {
        "x": lig_x,
        "one_hot": F.one_hot(
            torch.randint(0, 6, (n_lig,), generator=g), N_ATOM
        ).float(),
        "mask": torch.zeros(n_lig, dtype=torch.long),
        "bonds": bonds,
        "bond_one_hot": F.one_hot(types, 5).float(),
        "bond_mask": torch.zeros(bonds.size(1), dtype=torch.long),
        "size": n_lig,
        "n_bonds": bonds.size(1),
        "fragments": torch.arange(n_lig) // 3,
        "known_x": torch.zeros(n_lig, dtype=torch.bool),
        "known_h": torch.zeros(n_lig, dtype=torch.bool),
        "known_e": torch.zeros(bonds.size(1), dtype=torch.bool),
        "name": f"t{seed}",
        "smiles": "",
    }
    pk_bonds = torch.stack([torch.arange(n_pk - 1), torch.arange(1, n_pk)])
    pocket = {
        "x": pk_x,
        "one_hot": F.one_hot(
            torch.randint(0, 20, (n_pk,), generator=g), 20
        ).float(),
        "mask": torch.zeros(n_pk, dtype=torch.long),
        "bonds": pk_bonds,
        "bond_one_hot": F.one_hot(
            torch.zeros(n_pk - 1, dtype=torch.long), 3
        ).float(),
        "bond_mask": torch.zeros(n_pk - 1, dtype=torch.long),
        "size": n_pk,
        "n_bonds": n_pk - 1,
        "v": torch.randn(n_pk, 14, 3, generator=g),
        "atom_mask": torch.ones(n_pk, 14, dtype=torch.bool),
        "name": f"t{seed}",
    }
    return {"ligand": ligand, "pocket": pocket}


def _batch(n: int = 3, mask: bool = True):
    items = [_item(i, 6 + i, 10 + i) for i in range(n)]
    if mask:
        m = Mask({"design": 1, "docking": 1, "context": 1})
        for it in items:
            m(it["ligand"])
    return (
        collate_entity([i["ligand"] for i in items]),
        collate_entity([i["pocket"] for i in items]),
    )


def _small(**kw) -> LDDMModel:
    torch.manual_seed(0)
    return LDDMModel(backbone_params=SMALL, virtual_nodes=None, **kw).eval()


def _rot(seed: int = 0) -> torch.Tensor:
    q, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=torch.Generator().manual_seed(seed))
    )
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _forward(model, ligand, pocket, x, p_x, p_v, t):
    # self-conditioning needs a previous prediction at t > 0; train mode draws
    # it in-line (a coin flip, fixed by the seed so both calls agree)
    model.dynamics.train()
    random.seed(0)
    pk = Residues(**{**pocket, "x": p_x, "v": p_v})
    pred, _ = model.dynamics(
        x, ligand["one_hot"], ligand["mask"], pk, t,
        bonds_ligand=(ligand["bonds"], ligand["bond_one_hot"]),
        sc_transform=None,
        known_x=ligand["known_x"], known_h=ligand["known_h"],
        known_e=ligand["known_e"],
    )  # fmt: skip
    return pred


# --------------------------------------------------------------------- L0 ---
# The cross-product edge feature (reflection_equivariant=False, the released
# setting) is built for self edges too, where v x v is a pure FMA rounding
# residue that normalize() scales up; upstream has the same quirk, which shows
# as ~1e-2 output noise in fp32 (an unequivariant net is off by O(1)), hence the looser tolerance. With
# reflection_equivariant=True the network is exact.
@pytest.mark.parametrize(("refl", "atol"), [(True, 1e-5), (False, 5e-2)])
def test_se3_equivariance_of_the_network(refl, atol):
    model = _small(reflection_equivariant=refl)
    ligand, pocket = _batch()
    t = torch.full((3, 1), 0.4)
    base = _forward(
        model, ligand, pocket, ligand["x"], pocket["x"], pocket["v"], t
    )
    r, shift = _rot(1), torch.tensor([3.0, -2.0, 5.0])
    moved = _forward(
        model, ligand, pocket, ligand["x"] @ r.T + shift,
        pocket["x"] @ r.T + shift, pocket["v"] @ r.T, t,
    )  # fmt: skip
    assert torch.allclose(moved["vel"], base["vel"] @ r.T, atol=atol)
    assert torch.allclose(moved["logits_h"], base["logits_h"], atol=atol)
    assert torch.allclose(moved["logits_e"], base["logits_e"], atol=atol)


def test_ligand_node_permutation_equivariance():
    model = _small(reflection_equivariant=True)  # exact; see the note above
    item = collate_entity([_item(0, 7, 10)["ligand"]])
    pocket = collate_entity([_item(0, 7, 10)["pocket"]])
    t = torch.full((1, 1), 0.5)
    base = _forward(
        model, item, pocket, item["x"], pocket["x"], pocket["v"], t
    )
    perm = torch.randperm(7, generator=torch.Generator().manual_seed(3))
    inv = torch.argsort(perm)
    # relabel atoms: permute nodes, remap bond endpoints (pairs stay all-pairs)
    n = 7
    new_bonds = torch.triu_indices(n, n, offset=1)
    full = torch.zeros(n, n, 5)
    full[item["bonds"][0], item["bonds"][1]] = item["bond_one_hot"]
    full = full + full.transpose(0, 1)
    full = full[perm][:, perm]
    p = {
        **item,
        "x": item["x"][perm],
        "one_hot": item["one_hot"][perm],
        "bonds": new_bonds,
        "bond_one_hot": full[new_bonds[0], new_bonds[1]],
    }
    out = _forward(model, p, pocket, p["x"], pocket["x"], pocket["v"], t)
    assert torch.allclose(out["vel"][inv], base["vel"], atol=1e-5)
    assert torch.allclose(out["logits_h"][inv], base["logits_h"], atol=1e-5)


def test_schedule_endpoints():
    model = _small()
    model._bridges()
    z0, z1 = torch.randn(5, 3), torch.randn(5, 3)
    mask = torch.zeros(5, dtype=torch.long)
    for t, want in ((0.0, z0), (1.0, z1)):
        zt = model.module_x.sample_zt(z0, z1, torch.tensor([[t]]), mask)
        assert torch.allclose(zt, want, atol=1e-6)
    h1 = F.one_hot(torch.arange(5) % N_ATOM, N_ATOM).float()
    h0 = model.module_h.sample_z0(mask)
    assert torch.equal(
        model.module_h.sample_zt(h0, h1, torch.tensor([[1.0]]), mask), h1
    )
    assert torch.equal(
        model.module_h.sample_zt(h0, h1, torch.tensor([[0.0]]), mask), h0
    )


def test_oracle_predictor_has_zero_loss():
    model = _small()
    model._bridges()
    z1 = torch.randn(6, 3)
    zt = torch.randn(6, 3)
    t = torch.tensor([[0.3]])
    mask = torch.zeros(6, dtype=torch.long)
    target = model.module_x.target_vector_field(zt, t, z1, mask)
    loss = model.module_x.compute_loss(target, z1, zt, t, mask, batch_size=1)
    assert float(loss) < 1e-6
    h1 = F.one_hot(torch.arange(6) % N_ATOM, N_ATOM).float()
    zs = model.module_h.sample_zt(
        model.module_h.sample_z0(mask), h1, torch.tensor([[0.3]]), mask
    )
    s, t2 = torch.tensor([[0.3]]), torch.tensor([[0.4]])
    kl = model.module_h.compute_loss(
        h1 * 80, zs, h1, mask, s, t2, batch_size=1
    )
    assert float(kl) < 1e-3


# --------------------------------------------------------------------- L1 ---
class _Oracle(torch.nn.Module):
    """Predicts the exact velocity / one-hot logits of a fixed target."""

    self_conditioning = False

    def __init__(self, model, z1_x, z1_h, z1_e):
        super().__init__()
        self.m, self.x1, self.h1, self.e1 = model, z1_x, z1_h, z1_e

    def forward(self, x, h, mask, pocket, t, bonds_ligand, **kw):  # noqa: ARG002
        tt = t[mask]
        vel = (
            (self.x1 - x)
            / torch.clamp(1 - tt, min=1e-8)
            / self.m.module_x.scale
        )
        return {
            "vel": vel,
            "logits_h": self.h1 * 80,
            "logits_e": self.e1 * 80,
        }, {}


def test_oracle_sampler_recovers_target_exactly():
    model = _small(predict_confidence=False)
    model._bridges()
    ligand, pocket = _batch(2, mask=False)
    pocket = Residues(**pocket)
    n = torch.bincount(ligand["mask"])
    z0 = model.init_ligand(n, pocket)
    z1_x = torch.randn_like(z0["x"]) * 3
    z1_h = F.one_hot(torch.randint(0, N_ATOM, (len(z0["x"]),)), N_ATOM).float()
    z1_e = F.one_hot(torch.randint(0, 5, (len(z0["e"]),)), 5).float()
    model.dynamics = _Oracle(model, z1_x, z1_h, z1_e)
    none = torch.zeros(len(z0["x"]), dtype=torch.bool)
    out = ForwardEuler(model)(
        z0, pocket, 25, none, none, torch.zeros(len(z0["e"]), dtype=torch.bool)
    )
    assert torch.allclose(out["x"], z1_x, atol=1e-3)
    assert torch.equal(out["h"], z1_h)
    assert torch.equal(out["e"], z1_e)


def test_known_values_survive_sampling():
    model = _small(predict_confidence=False)
    ligand, pocket = _batch(2)
    ligand["known_h"][:] = True
    ligand["known_x"][:] = True
    ligand["known_e"][:] = True
    res = model.sample(
        dict(ligand), dict(pocket), num_nodes="ground_truth", timesteps=3
    )
    assert all(
        m.GetNumAtoms() == len(x) for m, x in zip(res["rdmols"], res["x"])
    )
    for i in range(2):
        atoms = res["x"][i][: int(ligand["size"][i])]
        want = ligand["x"][ligand["mask"] == i]
        assert torch.allclose(atoms, want, atol=1e-4)


# --------------------------------------------------------------------- L3 ---
def test_one_batch_overfit():
    torch.manual_seed(0)
    random.seed(0)
    model = LDDMModel(backbone_params=SMALL, virtual_nodes=None)
    model.train()
    ligand, pocket = _batch(2)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    def avg(k: int) -> float:
        vals = []
        for _ in range(k):
            loss, _ = model.compute_loss(dict(ligand), dict(pocket))
            vals.append(float(loss))
        return sum(vals) / k

    before = avg(8)
    for _ in range(60):
        opt.zero_grad()
        loss, _ = model.compute_loss(dict(ligand), dict(pocket))
        loss.backward()
        opt.step()
    after = avg(8)
    assert math.isfinite(after) and after < 0.8 * before


# ------------------------------------------------------- generator contract ---
def _generator(**kw):
    task = LDDMTask(_small())
    g = LDDMPocketGenerator(task, pocket_db="unused.db", device="cpu", **kw)
    items = [
        {"ligand": empty_ligand(), "pocket": _item(i)["pocket"]}
        for i in range(3)
    ]
    return g, {"name": "t0", "items": items}


def test_pocket_count_needs_matching_num_generate():
    with pytest.raises(ValueError, match="num_generate"):
        LDDMPocketGenerator(
            None, pocket_db="x.db", pocket_count=4, num_generate=3
        )
    with pytest.raises(ValueError, match="mode"):
        LDDMPocketGenerator(None, pocket_db="x.db", mode="bogus")


def test_repeat_walks_the_pocket_set_in_order():
    g, item = _generator(pocket_count=3, num_generate=3, batch_size=2)
    g._cursor = 0
    b1 = g._repeat(item, 2)
    assert g._rows == [0, 1]
    assert b1["pocket"]["size"].tolist() == [12, 12]
    g._repeat(item, 2)
    assert g._rows == [2, 0]  # wraps; pocket_count=1 is the same path (tiling)


def test_single_pocket_run_tiles_one_row():
    g, item = _generator(pocket_count=1, num_generate=4, batch_size=4)
    item["items"] = item["items"][:1]
    g._repeat(item, 4)
    assert g._rows == [0, 0, 0, 0]


def test_dock_sizes_come_from_the_row_ligand():
    g, item = _generator(
        mode="dock", pocket_count=3, num_generate=3, batch_size=3
    )
    batch = {
        "ligand": collate_entity(
            [_item(i, 5 + i)["ligand"] for i in range(3)]
        ),
        "pocket": {},
    }
    assert g._pick_sizes(batch, 3).tolist() == [5, 6, 7]


def test_task_samples_without_a_batch_from_reference_pockets():
    task = LDDMTask(_small(), ref_pockets=[_item(0)["pocket"]])
    oh, ch, co, nm = task.sample(
        nodesxsample=torch.tensor([5, 6]), num_steps=2
    )
    assert oh.shape[0] == 2 and oh.size(-1) == 10 and co.size(-1) == 3
    assert len(task.last_rdmols) == 2
    assert torch.all(nm.sum(1) >= 1)


# ------------------------------------------- virtual nodes: dock vs design ---
def _node_counts(task, g, item, n, monkeypatch) -> tuple[list, list]:
    """Nodes per sample the model really builds for one generator batch."""
    seen = []
    init = task.model.init_ligand

    def spy(num_nodes, pocket):  # noqa: ANN202
        seen.append(num_nodes.tolist())
        return init(num_nodes, pocket)

    monkeypatch.setattr(task.model, "init_ligand", spy)
    batch = g._repeat(item, n)
    sizes = g._pick_sizes(batch, n)
    task.sample(
        batch=batch,
        nodesxsample=sizes,
        num_steps=2,
        **g._sample_kwargs(item, n),
    )
    return seen[0], sizes.tolist()


@pytest.mark.parametrize(("mode", "extra"), [("dock", 0), ("design", 10)])
def test_virtual_nodes_follow_upstream_per_mode(mode, extra, monkeypatch):
    # upstream scripts/sample.py: dock sets virtual_nodes=None (exact size),
    # design keeps the model's (0, 10)
    task = LDDMTask(
        LDDMModel(
            backbone_params=SMALL, virtual_nodes=(0, 10), max_n_lig=20
        ).eval()
    )
    g = LDDMPocketGenerator(
        task,
        pocket_db="unused.db",
        device="cpu",
        mode=mode,
        mol_size=[6],  # design only; dock reads the row's own ligand
        pocket_count=3,
        num_generate=3,
        batch_size=3,
    )
    items = [g._prepare(_item(i, 5 + i)) for i in range(3)]
    item = {"name": "t0", "items": items}
    counts, sizes = _node_counts(task, g, item, 3, monkeypatch)
    assert counts == [z + extra for z in sizes]
    assert sizes == ([5, 6, 7] if mode == "dock" else [6, 6, 6])
    if mode == "dock":  # exactly the stored ligand's atom count comes out
        assert [m.GetNumAtoms() for m in task.last_rdmols] == [5, 6, 7]
    assert task.model.virtual_nodes == (0, 10)


def test_virtual_nodes_attribute_never_touched_even_on_error(monkeypatch):
    model = LDDMModel(backbone_params=SMALL, virtual_nodes=(0, 10)).eval()
    task = LDDMTask(model)
    g, item = _generator(mode="dock", pocket_count=3, num_generate=3)
    assert g._sample_kwargs(item, 3) == {"append_virtual": False}

    def boom(*_a: object, **_k: object) -> None:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(model, "init_ligand", boom)
    batch = {
        "ligand": collate_entity([_item(i, 5)["ligand"] for i in range(2)]),
        "pocket": collate_entity([_item(i)["pocket"] for i in range(2)]),
    }
    with pytest.raises(RuntimeError, match="boom"):
        task.sample(batch=batch, num_steps=2, append_virtual=False)
    assert model.virtual_nodes == (0, 10)


# ------------------------------------------------------------ SDF writer ---
def _write_sdfs(tmp_path, mols):
    g, item = _generator(pocket_count=1, num_generate=len(mols))
    g.sdf_output_path = str(tmp_path)
    g._rows = [0] * len(mols)
    g.task.last_rdmols = mols
    g._after_batch(item, 0, len(mols))
    return g


def test_sdf_writer_keeps_aromatic_nh(tmp_path):
    mol = Chem.MolFromSmiles("c1cc[nH]c1")
    # the old kekulize=False block drops the aromatic N-H and cannot be read
    old = Chem.MolToMolBlock(mol, kekulize=False)
    assert Chem.MolFromMolBlock(old, sanitize=True) is None
    _write_sdfs(tmp_path, [mol])
    back = Chem.MolFromMolFile(str(tmp_path / "t0_0.sdf"), sanitize=True)
    assert back is not None
    assert Chem.MolToSmiles(back) == "c1cc[nH]c1"


def test_sdf_writer_falls_back_when_kekulize_fails(tmp_path):
    bad = Chem.MolFromSmiles("c1ccnc1", sanitize=False)  # aromatic, no NH
    for obj in (*bad.GetAtoms(), *bad.GetBonds()):
        obj.SetIsAromatic(True)  # noqa: FBT003
    with pytest.raises(Chem.KekulizeException):
        Chem.MolToMolBlock(bad, kekulize=True)
    g = _write_sdfs(tmp_path, [bad])
    assert (tmp_path / "t0_0.sdf").read_text().endswith("$$$$\n")
    assert g._failed == []  # written, not dropped


def test_sdf_writer_matches_upstream_sdwriter(tmp_path):
    mol = Chem.MolFromSmiles("Cc1ccccc1C(=O)[O-]")
    _write_sdfs(tmp_path, [mol])
    ours = (tmp_path / "t0_0.sdf").read_text()
    ref = tmp_path / "ref.sdf"
    with Chem.SDWriter(str(ref)) as w:
        w.write(mol)
    # identical except the title line (upstream's is the mol's _Name)
    assert ours.split("\n", 1)[1] == ref.read_text().split("\n", 1)[1]
    assert ours.split("\n", 1)[0] == "t0_0"
