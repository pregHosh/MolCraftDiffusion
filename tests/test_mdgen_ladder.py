"""Correctness ladder for the MDGen port (arXiv:2409.17808).

MDGen has no parent in the platform and parity with upstream is skipped, so
these tests carry the correctness evidence:

* L0, analytic invariants: the residue tables against the arrays upstream's
  own constructors build, atom14 <-> frames and torsions, SE(3) invariance of
  the tokens and of the network, padding invariance, token layouts and
  condition masks, the state dict of every released checkpoint and the zero
  initial output of the network built from its ``model_config``, rotary
  positions against a half-split reference, the flow path, the Dirichlet
  flow, the task contract, the PDB reader and the data module (node
  permutation does not apply: positions enter through rotary and absolute
  embeddings);
* L1, exact toy problems for the samplers (a Gaussian target with a known
  velocity field, analytic ODEs);
* L2, n/a: no parent (a skipped test, so the report says so);
* L3, one-window overfit of the real task.

Everything runs on the CPU in seconds with synthetic structures and tiny
networks, except the tests that build the released-size network.
"""

# ruff: noqa: PLR2004 - the tests compare against expected numbers
from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import hydra
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import write as ase_write
from omegaconf import OmegaConf
from scipy.integrate import solve_ivp

# Import order: the data package first, as the other ladder tests do.
import MolecularDiffusion.data.dataset  # noqa: F401
import MolecularDiffusion.modules.models.mdgen.model as mdgen_model
from MolecularDiffusion.core.checkpoint import apply_total_step_override
from MolecularDiffusion.data.integrations.mdgen_data import (
    MDGenDataModule,
    MDGenDataset,
)
from MolecularDiffusion.data.integrations.mdgen_residues import (
    ATOM14_NAMES,
    RESNAMES,
    TABLES,
    atom14_to_atom37,
    frame_item,
    frames_torsions_to_atom14,
)
from MolecularDiffusion.data.integrations.mdgen_rigid import (
    Rigid,
    quat_to_rot,
    rot_to_quat,
)
from MolecularDiffusion.modules.models.ldm.denoisers.dit import (
    TimestepEmbedder,
)
from MolecularDiffusion.modules.models.mdgen.attention import (
    MultiheadAttention,
    rope_channel_permutation,
    rope_inv_freq,
)
from MolecularDiffusion.modules.models.mdgen.dirichlet import (
    DirichletConditionalFlow,
    dirichlet_flow,
    simplex_proj,
)
from MolecularDiffusion.modules.models.mdgen.model import (
    LatentMDGenModel,
    MDGenConfig,
)
from MolecularDiffusion.modules.models.mdgen.pdb_io import read_pdb
from MolecularDiffusion.modules.models.mdgen.rope import (
    RotaryPositionalEmbeddings,
)
from MolecularDiffusion.modules.models.mdgen.tokens import (
    COND_IDX,
    DESIGN_IDX,
    decode_tokens,
    encode_tokens,
    get_offsets,
    sim_window,
    to_batch,
    tps_window,
    upsampling_windows,
)
from MolecularDiffusion.modules.models.mdgen.transport import (
    gvp_path,
    sample_dopri5,
    sample_euler,
    training_losses,
)
from MolecularDiffusion.modules.tasks.flow.mdgen import (
    MDGenTask,
    ModelTaskFactory,
)
from MolecularDiffusion.runmodes.generate.tasks_generate import (
    GenerativeFactory,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from MolecularDiffusion.data.integrations.mdgen_residues import Item

TINY: dict[str, Any] = {
    "embed_dim": 32,
    "num_layers": 1,
    "mha_heads": 4,
    "ipa_heads": 2,
    "ipa_head_dim": 8,
    "ipa_qk": 2,
    "ipa_v": 2,
}
#: The flags of the four modes (the fifth checkpoint is "sim" at crop 256).
MODES: dict[str, dict[str, Any]] = {
    "sim": {"sim_condition": True},
    "upsampling": {"sim_condition": True, "cond_interval": 4},
    "tps": {"tps_condition": True, "sim_condition": False},
    "design": {
        "sim_condition": False,
        "inpainting": True,
        "design": True,
        "no_aa_emb": True,
        "no_torsion": True,
        "sampling_method": "euler",
        # random networks can give a NaN flow factor, which upstream's own
        # flag turns into zero (the Dirichlet test below runs without it)
        "allow_nan_cfactor": True,
    },
}
FLRH = [RESNAMES.index(n) for n in ("PHE", "LEU", "ARG", "HIS")]
#: sha256(np.ascontiguousarray(table).tobytes()) of the nine residue tables,
#: dtype as listed, computed by running upstream's own constructors
#: (``residue_constants.py``, filtered to its table code).
TABLE_DIGESTS = {
    "atom37_to_atom14": (
        "int64",
        "70e1bfb5e42d0e26d5b0750cc86af12d9bc846df080616660cb2f97a99bafd5a",
    ),
    "atom14_to_atom37": (
        "int64",
        "62bcc794d22240bd384972e63a868c47a7203d885c6cc64bcde383c31eb9a51e",
    ),
    "atom37_mask": (
        "float32",
        "d7c0a13ed0d71eed0e62f05bca8e25d5f24783fa4f0e9f8ddbac95e8196eb02c",
    ),
    "atom14_mask": (
        "float32",
        "f1ffccda032b4c2de854cbb301eee08f3a998db9fb4001c347058ff420412f2c",
    ),
    "atom14_to_rigid_group": (
        "int64",
        "b32989953c84a40b2027f279e244ba4f742df027fed12753204f2f3347b4c7b9",
    ),
    "atom14_rigid_group_positions": (
        "float32",
        "8c13de1f9ea7571ed701d4555a35c8a4e8565b43c9b0eb0fa35f4f2cca18b14d",
    ),
    "rigid_group_default_frame": (
        "float32",
        "32af9d822699114a6e0391f699d28a11daaa4543fbf1e6913d891d596a9a2a49",
    ),
    "chi_atom_indices": (
        "int64",
        "ce324a319dd1b5702dd852e6d40b93b2e63b524c202de02a04c85bde5c7368b6",
    ),
    "chi_angles_mask": (
        "float32",
        "9cf3017a4813798d4e11640a4cc0f2049ff2778cfab329899c0f6dfe40d7fae1",
    ),
}

# The ``model_config`` of the five released checkpoints as the weight
# converter writes it: the 22 arguments every checkpoint stored, the 9 that
# differ, the 13 flags the upstream wrapper defaults to false (``inpainting``
# and ``no_aa_emb`` are set from the weight shapes, ``cond_interval`` and
# ``no_torsion`` from the README), and the platform's two extra keys.
_COMMON = {
    "embed_dim": 384,
    "num_layers": 5,
    "mha_heads": 16,
    "ipa_heads": 4,
    "ipa_head_dim": 32,
    "ipa_qk": 8,
    "ipa_v": 8,
    "prepend_ipa": True,
    "path_type": "GVP",
    "prediction": "velocity",
    "time_multiplier": 100.0,
    "dropout": 0.0,
    "ema": False,
    "no_rope": False,
    "abs_time_emb": False,
    "interleave_ipa": False,
    "oracle": False,
    "grad_checkpointing": False,
    "scale_factor": 1.0,
    "dirichlet_flow_temp": 1.0,
    "discrete_loss_weight": 0.5,
    "allow_nan_cfactor": False,
}
_OFF = dict.fromkeys(
    (
        "inpainting",
        "no_torsion",
        "hyena",
        "no_aa_emb",
        "supervise_all_torsions",
        "supervise_no_torsions",
        "design_key_frames",
        "no_design_torsion",
        "mpnn",
        "dynamic_mpnn",
        "no_offsets",
        "no_frames",
    ),
    False,
) | {"cond_interval": 0}
_SIM = {
    "sim_condition": True,
    "tps_condition": False,
    "design": False,
    "num_frames": 1000,
    "crop": 4,
    "abs_pos_emb": True,
    "sampling_method": "dopri5",
    "alpha_max": 8,
    "frame_interval": None,
}
_PER_CHECKPOINT: dict[str, dict[str, Any]] = {
    "sim": {**_SIM, "alpha_max": 11},
    "tps": {
        **_SIM,
        "sim_condition": False,
        "tps_condition": True,
        "num_frames": 100,
    },
    "upsampling": {**_SIM, "cond_interval": 100},
    "design": {
        **_SIM,
        "sim_condition": False,
        "design": True,
        "inpainting": True,
        "no_aa_emb": True,
        "no_torsion": True,
        "num_frames": 100,
        "sampling_method": "euler",
        "frame_interval": 10,
    },
    "protein": {
        **_SIM,
        "num_frames": 250,
        "crop": 256,
        "abs_pos_emb": False,
    },
}
#: (state-dict keys, elements) of the in-tree network: the planner's totals
#: of the five released files (``verify_ckpt.out``: 305 / 309 / 305 / 318 /
#: 304 keys, 34,154,237 / 34,168,452 / 34,154,237 / 34,635,052 /
#: 34,152,701 elements) minus the 15 ``inv_freq`` buffers of 12 elements.
RELEASED_SIZE = {
    "sim": (290, 34_154_057),
    "tps": (294, 34_168_272),
    "upsampling": (290, 34_154_057),
    "design": (303, 34_634_872),
    "protein": (289, 34_152_521),
}
#: ESM's half-split rotation of the rows of ``GOLDEN_X`` at positions 0..2
#: with frequencies (1, 0.01), in float64 (see the golden-vector test).
GOLDEN_X = [
    [1.0, 2.0, 3.0, 4.0],
    [0.5, -1.0, 2.0, 0.25],
    [-2.0, 1.5, 0.0, 1.0],
]
GOLDEN_Y = [
    [1.0, 2.0, 3.0, 4.0],
    [-1.412790816682, -1.002449958750, 1.501340104140, 0.239987666770],
    [0.832293673094, 1.479701343307, -1.818594853651, 1.029798006707],
]


def _released(name: str) -> dict[str, Any]:
    return {
        "task_type": "diffusion_mdgen",
        "rope_layout": "interleaved_permuted",
        **_COMMON,
        **_OFF,
        **_PER_CHECKPOINT[name],
    }


@pytest.fixture(autouse=True)
def _setup(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    # A coarse Dirichlet table keeps design sampling to a second; upstream's
    # 0.001 spacing tabulates 7 million incomplete-beta values.
    monkeypatch.setattr(mdgen_model, "_CLASS_ALPHA_SPACING", 0.05)


# -- synthetic structures ---------------------------------------------------


def _rotations(n: int, g: torch.Generator) -> torch.Tensor:
    """Random proper rotations ``(n, 3, 3)``."""
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, generator=g))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    q[:, :, 0] = q[:, :, 0] * torch.linalg.det(q).unsqueeze(-1)
    return q


def _md_atoms(
    n_frames: int, kinds: list[int], seed: int, noise: float = 0.08
) -> torch.Tensor:
    """A noisy trajectory of an ideal-geometry chain, ``(F, L, 14, 3)``.

    Frames and torsions fluctuate a little around random base values, so
    relative rotations stay small (no quaternion sign flips) and every atom
    sits where the residue tables put it, which makes encode -> decode exact.
    """
    g = torch.Generator().manual_seed(seed)
    n_res = len(kinds)
    seqres = torch.tensor(kinds)
    rots0 = _rotations(n_res, g)
    step = torch.randn(n_res, 3, generator=g) + torch.tensor([3.8, 0.0, 0.0])
    trans0 = torch.cumsum(step, 0)
    angle0 = (torch.rand(n_res, 7, generator=g) - 0.5) * 2 * math.pi
    out = []
    for _ in range(n_frames):
        axis = noise * torch.randn(n_res, 3, generator=g)
        skew = torch.zeros(n_res, 3, 3)
        skew[:, 0, 1] = -axis[:, 2]
        skew[:, 0, 2] = axis[:, 1]
        skew[:, 1, 2] = -axis[:, 0]
        rot = torch.matrix_exp(skew - skew.transpose(1, 2)) @ rots0
        trans = trans0 + noise * torch.randn(n_res, 3, generator=g)
        angle = angle0 + noise * torch.randn(n_res, 7, generator=g)
        tors = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
        out.append(frames_torsions_to_atom14(Rigid(rot, trans), tors, seqres))
    return torch.stack(out)


def _item(n_frames: int = 6, seed: int = 1) -> Item:
    return frame_item(_md_atoms(n_frames, FLRH, seed), torch.tensor(FLRH))


def _write_pdb(  # noqa: PLR0913 - a test fixture with options
    path: Path,
    atom14: torch.Tensor,
    kinds: list[int],
    *,
    extras: bool = False,
    drop: tuple[int, str] | None = None,
    rename: tuple[int, str, str] | None = None,
    numbers: list[int] | None = None,
) -> None:
    """Write the models of an atom14 trajectory as a PDB (ASE's writer).

    Args:
        path: Output file.
        atom14: ``(F, L, 14, 3)`` coordinates.
        kinds: Residue types.
        extras: Add a hydrogen and an ``OXT`` to every residue.
        drop: ``(residue index, atom name)`` to leave out of every model.
        rename: ``(model index, old name, new name)``: rename the first atom
            called ``old`` of that model (the writer needs every model to
            have the atom count of the first).
        numbers: Residue numbers (default 1, 2, ...).
    """
    images = []
    for k, frame in enumerate(atom14):
        symbols, xyz, names, rnames, rnums = [], [], [], [], []
        for i, kind in enumerate(kinds):
            resname = RESNAMES[kind]
            number = numbers[i] if numbers else i + 1
            for slot, atom in enumerate(ATOM14_NAMES[resname]):
                if drop == (i, atom):
                    continue
                symbols.append(atom[0])
                xyz.append(frame[i, slot].tolist())
                names.append(atom)
                rnames.append(resname)
                rnums.append(number)
            if extras:
                for atom, sym in (("H", "H"), ("OXT", "O")):
                    symbols.append(sym)
                    xyz.append((frame[i, 1] + 1.0).tolist())
                    names.append(atom)
                    rnames.append(resname)
                    rnums.append(number)
        if rename is not None and rename[0] == k:
            names[names.index(rename[1])] = rename[2]
        atoms = Atoms(symbols=symbols, positions=xyz)
        atoms.set_array("residuenames", np.array(rnames, dtype="U3"))
        atoms.set_array("residuenumbers", np.array(rnums))
        atoms.set_array("atomtypes", np.array(names, dtype="U4"))
        images.append(atoms)
    ase_write(str(path), images, format="proteindatabank")


def _factory(
    mode: str, pdb: Path | None = None, **extra: Any
) -> ModelTaskFactory:
    args: dict[str, Any] = {
        **TINY,
        "num_frames": 8,
        "crop": 4,
        **MODES[mode],
        **extra,
    }
    if pdb is not None:
        args["sample_input"] = str(pdb)
    return ModelTaskFactory(**args)


def _task_with_input(
    mode: str, tmp_path: Path, n_models: int | None = None, **extra: Any
) -> MDGenTask:
    default = {"sim": 1, "tps": 2, "upsampling": 4, "design": 8}[mode]
    pdb = tmp_path / f"{mode}.pdb"
    atoms = _md_atoms(n_models or default, FLRH, 11)
    _write_pdb(pdb, atoms, FLRH, extras=True)
    return _factory(mode, pdb, **extra).build()


def _cfg(mode: str, **extra: Any) -> MDGenConfig:
    flags = {k: v for k, v in MODES[mode].items() if k != "sampling_method"}
    return MDGenConfig(**TINY, **(flags | extra))


def _jitter(net: torch.nn.Module) -> None:
    """Break the zero initial output so a test sees the network act."""
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))


def _net_inputs(
    cfg: MDGenConfig, n_t: int, n_res: int, seed: int = 3
) -> dict[str, Any]:
    """Random network inputs for ``cfg`` (one sample)."""
    g = torch.Generator().manual_seed(seed)
    frames = Rigid(
        _rotations(n_res, g)[None], torch.randn(1, n_res, 3, generator=g)
    )
    ends = Rigid(
        _rotations(n_res, g)[None], torch.randn(1, n_res, 3, generator=g)
    )
    return {
        "x": torch.randn(1, n_t, n_res, cfg.latent_dim, generator=g),
        "t": torch.tensor([0.4]),
        "mask": torch.ones(1, n_t, n_res),
        "start_frames": frames,
        "end_frames": ends,
        "x_cond": torch.randn(1, n_t, n_res, cfg.cond_dim, generator=g),
        "x_cond_mask": torch.randint(0, 2, (1, n_t, n_res), generator=g),
        "aatype": torch.randint(0, 20, (1, n_res), generator=g),
    }


# -- L0: residue tables, frames, tokens -------------------------------------


@pytest.mark.parametrize("name", sorted(TABLE_DIGESTS))
def test_l0_tables_match_upstream_constructors(name: str) -> None:
    dtype, digest = TABLE_DIGESTS[name]
    table = np.asarray(getattr(TABLES, name)).astype(dtype)
    got = hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest()
    assert got == digest


def test_l0_atom14_names_match_the_atom14_mask() -> None:
    """The residue table and the atom14 mask describe the same atoms."""
    for kind, name in enumerate(RESNAMES):
        assert int(TABLES.atom14_mask[kind].sum()) == len(ATOM14_NAMES[name])


def test_l0_atom14_frames_torsions_round_trip() -> None:
    kinds = list(range(20))
    atoms = _md_atoms(3, kinds, 5)
    item = frame_item(atoms, torch.tensor(kinds))
    assert torch.isfinite(item["torsions"]).all()
    back = frames_torsions_to_atom14(
        Rigid(item["rots"], item["trans"]),
        item["torsions"],
        torch.tensor(kinds)[None].expand(3, -1),
    )
    present = torch.as_tensor(TABLES.atom14_mask[kinds]).bool()
    err = (back - atoms).norm(dim=-1)
    assert float(err[:, :, :3].max()) < 1e-3  # backbone N, CA, C
    assert float(err[:, present].max()) < 5e-3  # every atom the table has
    assert float(back[:, ~present].abs().max()) == 0.0  # unused slots


def test_l0_atom37_grid_keeps_the_oxygen_at_index_4() -> None:
    kinds = torch.arange(20)
    atoms = _md_atoms(1, list(range(20)), 6)[0]
    atom37 = atom14_to_atom37(atoms, kinds)
    assert atom37.shape == (20, 37, 3)
    assert torch.equal(atom37[:, 1], atoms[:, 1])  # CA
    assert torch.equal(atom37[:, 4], atoms[:, 3])  # O


def test_l0_quaternion_canonical_form() -> None:
    g = torch.Generator().manual_seed(2)
    rot = _rotations(200, g)
    quat = rot_to_quat(rot)
    assert torch.allclose(quat.norm(dim=-1), torch.ones(200), atol=1e-5)
    assert torch.allclose(quat_to_rot(quat), rot, atol=1e-5)
    frames = Rigid(rot[None, None], torch.randn(1, 1, 200, 3))
    offsets = get_offsets(frames[:, :, :1], frames)
    assert float(offsets[..., 0].min()) >= 0.0
    assert torch.allclose(
        offsets[..., :4].norm(dim=-1), torch.ones(1, 1, 200), atol=1e-5
    )


def test_l0_canonical_tensor7_fixes_the_quaternion_sign() -> None:
    g = torch.Generator().manual_seed(12)
    rot = _rotations(64, g)
    frames = Rigid(rot, torch.randn(64, 3, generator=g))
    canon = frames.to_tensor_7_canonical()
    assert float(canon[..., 0].min()) >= 0.0
    assert torch.allclose(quat_to_rot(canon[..., :4]), rot, atol=1e-5)
    assert torch.equal(canon[..., 4:], frames.trans)
    raw = frames.to_tensor_7()  # its sign is arbitrary: q or -q
    dot = (raw[..., :4] * canon[..., :4]).sum(-1)
    assert torch.allclose(dot.abs(), torch.ones(64), atol=1e-5)


def test_l0_tokens_are_se3_invariant_and_decoding_is_equivariant() -> None:
    atoms = _md_atoms(5, FLRH, 3)
    g = torch.Generator().manual_seed(4)
    rot = _rotations(1, g)[0]
    shift = torch.tensor([3.0, -2.0, 7.0])
    moved = atoms @ rot.T + shift
    seq = torch.tensor(FLRH)
    cfg = _cfg("tps")
    a = encode_tokens(to_batch(frame_item(atoms, seq)), cfg)
    b = encode_tokens(to_batch(frame_item(moved, seq)), cfg)
    # Residue 0 has no previous residue: its pre-omega and phi torsions are
    # computed from zero padding and depend on the origin (as upstream's
    # do). The loss mask marks exactly those; every other token is invariant.
    valid = a.loss_mask.bool()
    assert torch.equal(valid, b.loss_mask.bool())
    assert not bool(valid.all())  # otherwise the mask hides nothing
    assert torch.allclose(a.latents[valid], b.latents[valid], atol=2e-4)
    out_a, _ = decode_tokens(a.latents, a.rigids, seq[None], cfg)
    out_b, _ = decode_tokens(a.latents, b.rigids, seq[None], cfg)
    present = torch.as_tensor(TABLES.atom14_mask[FLRH]).bool()
    expect = out_a @ rot.T + shift
    assert torch.allclose(
        out_b[:, :, present], expect[:, :, present], atol=2e-3
    )


@pytest.mark.parametrize(("mode", "width"), [("sim", 21), ("tps", 28)])
def test_l0_encode_then_decode_recovers_the_atoms(
    mode: str, width: int
) -> None:
    atoms = _md_atoms(4, FLRH, 8)
    seq = torch.tensor(FLRH)
    cfg = _cfg(mode)
    prep = encode_tokens(to_batch(frame_item(atoms, seq)), cfg)
    assert prep.latents.shape == (1, 4, 4, width)
    back, kinds = decode_tokens(prep.latents, prep.rigids, seq[None], cfg)
    assert torch.equal(kinds[0, 0], seq)
    present = torch.as_tensor(TABLES.atom14_mask[FLRH]).bool()
    err = (back[0] - atoms).norm(dim=-1)[:, present]
    assert float(err.max()) < 5e-3


def test_l0_design_decoding_reads_the_simplex() -> None:
    atoms = _md_atoms(4, FLRH, 9)
    seq = torch.tensor(FLRH)
    cfg = _cfg("design")
    prep = encode_tokens(to_batch(frame_item(atoms, seq)), cfg)
    assert prep.latents.shape[-1] == 28
    designed = torch.tensor([5, 2, 9, 7])
    simplex = torch.nn.functional.one_hot(designed, 20).float()
    samples = torch.cat(
        [prep.latents, simplex[None, None].expand(1, 4, -1, -1)], dim=-1
    )
    back, kinds = decode_tokens(samples, prep.rigids, seq[None], cfg)
    assert torch.equal(kinds[0, 0], designed)
    assert torch.isfinite(back).all()
    backbone = (back[0, :, :, :3] - atoms[:, :, :3]).norm(dim=-1)
    assert float(backbone.max()) < 1e-3


def test_l0_condition_masks_follow_the_wrapper() -> None:
    item = to_batch(_item(8))
    sim = encode_tokens(item, _cfg("sim")).model_kwargs["x_cond_mask"]
    assert sim[0, 0].all()
    assert int(sim.sum()) == 4
    tps = encode_tokens(item, _cfg("tps")).model_kwargs["x_cond_mask"]
    assert tps[0, 0].all()
    assert tps[0, -1].all()
    assert int(tps.sum()) == 8
    ups = encode_tokens(item, _cfg("upsampling")).model_kwargs["x_cond_mask"]
    assert ups[0, ::4].all()
    assert int(ups.sum()) == 2 * 4
    dsn = encode_tokens(item, _cfg("design"))
    mask = dsn.model_kwargs["x_cond_mask"]
    assert mask[:, :, list(COND_IDX)].all()
    assert not mask[:, :, list(DESIGN_IDX)].any()
    aatype = dsn.model_kwargs["aatype"]
    assert (aatype[:, list(DESIGN_IDX)] == 20).all()
    kept = list(COND_IDX)
    assert (aatype[:, kept] == item["seqres"][:, kept]).all()
    cond = dsn.model_kwargs["x_cond"]
    assert torch.equal(cond[mask.bool()], dsn.latents[mask.bool()])
    assert not cond[~mask.bool()].any()
    assert (dsn.latents[..., 14:] == 0).all()  # no_torsion zeroes torsions


def test_l0_loss_masks_cover_frames_and_valid_torsions() -> None:
    item = to_batch(_item(6))
    sim = encode_tokens(item, _cfg("sim"))
    assert sim.loss_mask.shape == sim.latents.shape
    assert (sim.loss_mask[..., :7] == 1).all()
    valid = item["torsion_mask"].unsqueeze(-1).expand(-1, -1, -1, 2)
    valid = valid.reshape(1, 4, 14)[0].to(sim.loss_mask.dtype)
    assert torch.equal(sim.loss_mask[0, 0, :, 7:], valid)
    tps = encode_tokens(item, _cfg("tps"))
    assert tps.loss_mask.shape[-1] == 28
    assert (tps.loss_mask[..., :14] == 1).all()


def test_l0_unconditioned_frames_never_reach_the_network() -> None:
    real = _item(8)
    coarse = {k: v[::4] if v.dim() > 2 else v for k, v in real.items()}
    windows: dict[str, Callable[[], Item]] = {
        "sim": lambda: sim_window(real, 8),
        "tps": lambda: tps_window(real, 8),
        "upsampling": lambda: upsampling_windows(coarse, 8, 4)[0],
    }
    for mode, make in windows.items():
        cfg = _cfg(mode)
        a = encode_tokens(to_batch(real), cfg).model_kwargs
        b = encode_tokens(to_batch(make()), cfg).model_kwargs
        assert torch.equal(a["x_cond_mask"], b["x_cond_mask"]), mode
        assert torch.allclose(a["x_cond"], b["x_cond"], atol=1e-5), mode
        start = (a["start_frames"].trans, b["start_frames"].trans)
        assert torch.allclose(*start), mode
        if cfg.end_frame:
            end = (a["end_frames"].trans, b["end_frames"].trans)
            assert torch.allclose(*end), mode


# -- L0: network ------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(RELEASED_SIZE))
def test_l0_released_model_config_builds_the_released_network(
    name: str,
) -> None:
    """``ModelTaskFactory(**model_config).build()`` is the converter's entry.

    The state dict has the size of the released file (without its rotary
    caches) and a fresh network predicts exactly zero for the continuous
    channels.
    """
    task = ModelTaskFactory(**_released(name)).build()
    net, cfg = task.net, task.cfg
    state = net.state_dict()
    assert (len(state), sum(v.numel() for v in state.values())) == (
        RELEASED_SIZE[name]
    )
    assert ("pos_embed" in state) is cfg.abs_pos_emb
    assert ("aatype_to_emb.weight" in state) is (not cfg.no_aa_emb)
    assert task.rope_layout == "interleaved_permuted"
    n_res = cfg.crop if cfg.abs_pos_emb else 5
    out = net(**_net_inputs(cfg, 3, n_res))
    assert out.shape == (1, 3, n_res, cfg.latent_dim)
    assert int(torch.count_nonzero(out[..., : cfg.cond_dim])) == 0
    assert cfg.mode == {"protein": "sim"}.get(name, name)


def test_l0_state_dict_keeps_upstream_names() -> None:
    keys = set(LatentMDGenModel(_cfg("sim")).state_dict())
    for key in (
        "pos_embed",
        "latent_to_emb.weight",
        "cond_to_emb.weight",
        "mask_to_emb.weight",
        "aatype_to_emb.weight",
        "t_embedder.mlp.0.weight",
        "t_embedder.mlp.2.bias",
        "ipa_layers.0.adaLN_modulation.1.weight",
        "ipa_layers.0.ipa_norm.weight",
        "ipa_layers.0.ipa.linear_q.weight",
        "ipa_layers.0.ipa.head_weights",
        "ipa_layers.0.mha_l.attn.q_proj.weight",
        "ipa_layers.0.mha_l.attn.bias_k",
        "ipa_layers.0.fc1.weight",
        "layers.0.adaLN_modulation.1.weight",
        "layers.0.mha_t.attn.k_proj.bias",
        "layers.0.mha_l.attn.out_proj.weight",
        "layers.0.fc2.bias",
        "emb_to_latent.linear.weight",
        "emb_to_latent.adaLN_modulation.1.bias",
    ):
        assert key in keys, key
    assert not any("inv_freq" in k for k in keys)  # the cache is not saved


def test_l0_timestep_embedder_is_the_platform_one() -> None:
    net = LatentMDGenModel(_cfg("sim"))
    assert isinstance(net.t_embedder, TimestepEmbedder)


@pytest.mark.parametrize("mode", ["sim", "tps"])
def test_l0_network_is_invariant_to_a_global_rigid_motion(mode: str) -> None:
    cfg = _cfg(mode, abs_pos_emb=False)
    net = LatentMDGenModel(cfg)
    _jitter(net)
    inputs = _net_inputs(cfg, 3, 5)
    g = torch.Generator().manual_seed(9)
    motion = Rigid(
        _rotations(1, g).expand(1, 5, 3, 3),
        (torch.randn(3, generator=g) * 5).expand(1, 5, 3),
    )
    moved = {
        **inputs,
        "start_frames": motion.compose(inputs["start_frames"]),
        "end_frames": motion.compose(inputs["end_frames"]),
    }
    net.eval()
    with torch.no_grad():
        ref, out = net(**inputs), net(**moved)
    assert float(ref.abs().max()) > 1e-3  # not the trivial zero network
    assert torch.allclose(ref, out, atol=1e-3)


def test_l0_padded_residues_do_not_influence_real_ones() -> None:
    cfg = _cfg("sim", abs_pos_emb=False)
    net = LatentMDGenModel(cfg)
    _jitter(net)
    net.eval()
    inputs = _net_inputs(cfg, 3, 5)
    inputs["mask"][:, :, 4] = 0
    other = _net_inputs(cfg, 3, 5, seed=99)
    changed = {
        k: v.clone() if torch.is_tensor(v) else v for k, v in inputs.items()
    }
    for key in ("x", "x_cond"):
        changed[key][:, :, 4] = other[key][:, :, 4]
    changed["x_cond_mask"][:, :, 4] = 1 - inputs["x_cond_mask"][:, :, 4]
    changed["aatype"][:, 4] = (inputs["aatype"][:, 4] + 3) % 20
    frames = inputs["start_frames"]
    rots, trans = frames.rots.clone(), frames.trans.clone()
    rots[:, 4] = other["start_frames"].rots[:, 4]
    trans[:, 4] = 9.0
    changed["start_frames"] = Rigid(rots, trans)
    with torch.no_grad():
        ref, out = net(**inputs), net(**changed)
    assert float(ref[:, :, :4].abs().max()) > 1e-3
    assert torch.allclose(ref[:, :, :4], out[:, :, :4], atol=1e-5)


def test_l0_default_yaml_builds_the_forward_simulation_network() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "src/MolecularDiffusion/configs/tasks/diffusion_mdgen.yaml"
    )
    task = hydra.utils.instantiate(OmegaConf.load(path)).build()
    assert isinstance(task, MDGenTask)
    state = task.net.state_dict()
    assert (len(state), sum(v.numel() for v in state.values())) == (
        RELEASED_SIZE["sim"]
    )
    assert task.cfg.mode == "sim"
    assert task.atom_vocab == ["C", "N", "O", "S"]


# -- L0: rotary positions ---------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _esm_rope(x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """fair-esm's rotary embedding on ``(B, S, H, D)`` (half-split)."""
    pos = torch.arange(x.shape[1]).type_as(inv_freq)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None, :, None, :], emb.sin()[None, :, None, :]
    return x * cos + _rotate_half(x) * sin


def test_l0_rope_golden_vector() -> None:
    """Half-split rotation, positions 0..2, frequencies (1, 0.01), fp64."""
    x = torch.tensor(GOLDEN_X, dtype=torch.float64)
    golden = torch.tensor(GOLDEN_Y, dtype=torch.float64)
    inv_freq = torch.tensor([1.0, 0.01], dtype=torch.float64)
    ref = _esm_rope(x[None, :, None], inv_freq)[0, :, 0]
    assert torch.allclose(ref, golden)
    # the platform's interleaved rotation after the converter's permutation
    perm = rope_channel_permutation(1, 4)
    rope = RotaryPositionalEmbeddings(dim=4, max_seq_len=8, base=10_000)
    assert torch.allclose(rope.theta.double(), inv_freq, atol=1e-6)
    got = rope(x.float()[None, :, None, :][..., perm])[0, :, 0]
    assert torch.allclose(
        got[:, torch.argsort(perm)], golden.float(), atol=1e-6
    )


def test_l0_rope_permutation_equals_half_split_bitwise() -> None:
    heads, dim, seq = 3, 24, 7
    perm = rope_channel_permutation(heads, dim)
    inv_freq = rope_inv_freq(dim)
    rope = RotaryPositionalEmbeddings(dim=dim, max_seq_len=64, base=10_000)
    assert torch.equal(rope.theta, inv_freq)
    queries = torch.randn(2, seq, heads * dim)
    keys = torch.randn(2, seq + 1, heads * dim)  # the bias key comes last
    for x in (queries, keys):
        shape = (2, x.shape[1], heads, dim)
        ref = _esm_rope(x.view(shape), inv_freq).reshape(2, x.shape[1], -1)
        got = rope(x[..., perm].view(shape)).reshape(2, x.shape[1], -1)
        assert torch.equal(got, ref[..., perm])


def test_l0_permuted_attention_equals_the_half_split_model() -> None:
    dim, heads, seq = 48, 2, 6
    attn = MultiheadAttention(dim, heads).eval()
    with torch.no_grad():  # random biases, as trained weights have
        for p in (attn.q_proj.bias, attn.k_proj.bias, attn.bias_k):
            p.normal_()
    x = torch.randn(3, seq, dim)
    keep = torch.ones(3, seq)
    keep[1, -2:] = 0
    inv_freq = rope_inv_freq(dim // heads)
    shape = (3, -1, heads, dim // heads)
    q = attn.q_proj(x) * attn.scaling
    k = torch.cat([attn.k_proj(x), attn.bias_k.expand(3, -1, -1)], dim=1)
    v = torch.cat([attn.v_proj(x), attn.bias_v.expand(3, -1, -1)], dim=1)
    q = _esm_rope(q.view(shape), inv_freq).transpose(1, 2)
    k = _esm_rope(k.view(shape), inv_freq).transpose(1, 2)
    v = v.view(shape).transpose(1, 2)
    allowed = torch.cat([keep.bool(), torch.ones(3, 1).bool()], dim=1)
    logits = (q @ k.transpose(-1, -2)).masked_fill(
        ~allowed[:, None, None], float("-inf")
    )
    ref = attn.out_proj(
        (logits.softmax(-1) @ v).transpose(1, 2).reshape(3, seq, dim)
    )
    perm = rope_channel_permutation(heads, dim // heads)
    with torch.no_grad():
        for proj in (attn.q_proj, attn.k_proj):
            proj.weight.copy_(proj.weight[perm])
            proj.bias.copy_(proj.bias[perm])
        attn.bias_k.copy_(attn.bias_k[..., perm])
    assert torch.allclose(attn(x, keep), ref, atol=2e-5)


# -- L0/L1: flow path, losses and samplers ----------------------------------


@pytest.mark.parametrize("t_value", [0.0, 1.0])
def test_l0_gvp_path_endpoints(t_value: float) -> None:
    x0, x1 = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    xt, _ = gvp_path(torch.full((2,), t_value), x0, x1)
    assert torch.allclose(xt, x1 if t_value else x0, atol=1e-6)


def test_l0_gvp_velocity_is_the_time_derivative() -> None:
    x0 = torch.randn(2, 4, dtype=torch.float64)
    x1 = torch.randn(2, 4, dtype=torch.float64)
    t = torch.tensor([0.3, 0.8], dtype=torch.float64)
    eps = 1e-6
    plus, _ = gvp_path(t + eps, x0, x1)
    minus, _ = gvp_path(t - eps, x0, x1)
    _, ut = gvp_path(t, x0, x1)
    assert torch.allclose(ut, (plus - minus) / (2 * eps), atol=1e-6)


def test_l0_oracle_velocity_has_zero_loss() -> None:
    x1 = torch.randn(3, 2, 4, 5)

    def oracle(xt: torch.Tensor, t: torch.Tensor, **_: Any) -> torch.Tensor:
        angle = (t * math.pi / 2).view(-1, 1, 1, 1)
        x0 = (xt - torch.sin(angle) * x1) / torch.cos(angle)
        return math.pi / 2 * (torch.cos(angle) * x1 - torch.sin(angle) * x0)

    out = training_losses(oracle, x1, torch.ones_like(x1), {})
    assert float(out["loss"].abs().max()) < 1e-3


def test_l0_design_loss_mixes_velocity_and_sequence_terms() -> None:
    x1 = torch.randn(2, 3, 4, 28)
    seq = torch.randint(0, 20, (2, 4))

    def zero(xt: torch.Tensor, _t: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.zeros_like(xt)

    out = training_losses(
        zero, x1, torch.ones_like(x1), {}, aatype1=seq, design=True
    )
    assert out["logits"].shape == (2, 3, 4, 20)
    assert math.isclose(
        float(out["loss_discrete"]), math.log(20), abs_tol=1e-5
    )
    mixed = 0.5 * out["loss_discrete"] + 0.5 * out["loss_continuous"]
    assert torch.allclose(out["loss"], mixed)
    with pytest.raises(ValueError, match="aatype1"):
        training_losses(zero, x1, torch.ones_like(x1), {}, design=True)


def _gaussian_velocity(
    mu: float, s: float
) -> Callable[[Any, torch.Tensor], torch.Tensor]:
    """Marginal velocity of the GVP path for data ``N(mu, s^2)``.

    ``x_t = alpha x_1 + sigma x_0`` is ``N(alpha mu, alpha^2 s^2 + sigma^2)``,
    so ``E[u_t | x_t = x]`` is affine in ``x`` and the flow of ``x_0`` is
    ``x(t) = alpha mu + sqrt(alpha^2 s^2 + sigma^2) x_0``: it ends at
    ``mu + s x_0``.
    """

    def velocity(t: Any, x: torch.Tensor) -> torch.Tensor:
        angle = float(t) * math.pi / 2
        a, sg = math.sin(angle), math.cos(angle)
        da, dsg = math.pi / 2 * sg, -math.pi / 2 * a
        gain = (a * da * s**2 + sg * dsg) / (a**2 * s**2 + sg**2)
        return da * mu + gain * (x - a * mu)

    return velocity


def test_l1_dopri5_flows_noise_to_the_gaussian_target() -> None:
    mu, s = 1.5, 0.4
    x0 = torch.randn(4000, 3)
    out = sample_dopri5(_gaussian_velocity(mu, s), x0)
    assert float((out - (mu + s * x0)).abs().max()) < 3e-3
    assert abs(float(out.mean()) - mu) < 0.02
    assert abs(float(out.std()) - s) < 0.02


def test_l1_euler_flows_noise_to_the_gaussian_target() -> None:
    mu, s = 1.5, 0.4
    x0 = torch.randn(4000, 3)
    out = sample_euler(_gaussian_velocity(mu, s), x0, 50)
    assert float((out - (mu + s * x0)).abs().max()) < 0.2  # first order
    assert abs(float(out.mean()) - mu) < 0.05
    assert abs(float(out.std()) - s) < 0.05


def test_l1_euler_is_the_left_euler_scheme_on_the_upstream_grid() -> None:
    velocity = _gaussian_velocity(0.7, 0.5)
    times: list[float] = []

    def counted(t: Any, x: torch.Tensor) -> torch.Tensor:
        times.append(float(t))
        return velocity(t, x)

    x0 = torch.randn(64, 3)
    out = sample_euler(counted, x0, 50)
    grid = torch.linspace(0, 1, 50)
    ref = x0.double()
    for i in range(49):
        step = float(grid[i + 1] - grid[i])
        ref = ref + step * velocity(float(grid[i]), ref)
    assert len(times) == 49
    assert times[0] == 0.0
    assert math.isclose(times[-1], 48 / 49, rel_tol=1e-6)
    assert torch.allclose(out.double(), ref, atol=5e-5)


def test_l1_oracle_velocity_integrates_back_to_the_data_point() -> None:
    x0, x1 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)

    def field(t: Any, _: torch.Tensor) -> torch.Tensor:
        angle = float(t) * math.pi / 2
        return math.pi / 2 * (math.cos(angle) * x1 - math.sin(angle) * x0)

    assert float((sample_dopri5(field, x0) - x1).abs().max()) < 5e-4


def _linear_ode(
    rate: torch.Tensor,
) -> tuple[Callable[[float, torch.Tensor], torch.Tensor], Any]:
    """``y' = r y + cos t`` and its exact solution at ``t = 1``.

    With ``y_p = (sin t - r cos t) / (1 + r^2)`` a particular solution,
    ``y(1) = (y0 - y_p(0)) e^r + y_p(1)``.
    """

    def rhs(t: float, y: torch.Tensor) -> torch.Tensor:
        return rate * y + math.cos(t)

    def exact(y0: torch.Tensor) -> torch.Tensor:
        part0 = -rate / (1 + rate**2)
        part1 = (math.sin(1.0) - rate * math.cos(1.0)) / (1 + rate**2)
        return (y0 - part0) * torch.exp(rate) + part1

    return rhs, exact


def test_l1_dopri5_converges_to_the_analytic_solution() -> None:
    """A wrong Butcher coefficient keeps the tight run off the solution."""
    rate = torch.tensor([[-1.0, 0.0, 2.0], [0.5, -2.0, 1.0]]).double()
    y0 = torch.tensor([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]]).double()
    rhs, exact = _linear_ode(rate)
    out = sample_dopri5(rhs, y0, atol=1e-10, rtol=1e-9)
    assert torch.allclose(out, exact(y0), rtol=1e-6, atol=1e-8)


def test_l1_dopri5_default_tolerance_matches_scipy_rk45() -> None:
    rate = torch.tensor([[-1.0, 0.0, 2.0], [0.5, -2.0, 1.0]])
    y0 = torch.tensor([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]])
    rhs, exact = _linear_ode(rate)
    calls: list[float] = []

    def counted(t: float, y: torch.Tensor) -> torch.Tensor:
        calls.append(t)
        return rhs(t, y)

    out = sample_dopri5(counted, y0)
    assert torch.allclose(out, exact(y0), rtol=1e-2, atol=1e-4)
    ref = solve_ivp(
        lambda t, y: rate.numpy().ravel() * y + math.cos(t),
        (0.0, 1.0),
        y0.numpy().ravel().astype(np.float64),
        method="RK45",
        rtol=1e-3,
        atol=1e-6,
    )
    assert np.allclose(out.numpy().ravel(), ref.y[:, -1], rtol=1e-2, atol=1e-4)
    assert max(calls) <= 1.0 + 1e-12  # never evaluated beyond t = 1
    assert len(calls) < 300  # a smooth problem needs a few dozen steps


def test_l1_dopri5_lands_exactly_on_the_end_time() -> None:
    out = sample_dopri5(lambda _, y: torch.ones_like(y), torch.zeros(2))
    assert torch.allclose(out, torch.ones(2), atol=1e-6)


def test_l0_dirichlet_simplex_projection_and_flow() -> None:
    proj = simplex_proj(torch.randn(7, 20) * 3)
    assert (proj >= 0).all()
    assert torch.allclose(proj.sum(-1), torch.ones(7), atol=1e-5)
    flow = DirichletConditionalFlow(
        num_classes=20, alpha_spacing=0.1, alpha_max=8
    )
    x = torch.softmax(torch.randn(2, 3, 4, 20), dim=-1)  # interior points
    out = dirichlet_flow(
        x,
        torch.randn(2, 3, 4, 20),
        torch.full((2,), 0.3),
        flow,
        alpha_max=8,
        temp=1.0,
        allow_nan_cfactor=False,
    )
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    # a flow on the simplex moves along it: the entries sum to zero
    scale = max(1.0, float(out.abs().max()))
    assert float(out.sum(-1).abs().max()) < 1e-4 * scale


# -- L0: PDB reader ---------------------------------------------------------


def test_l0_pdb_reader_round_trip_and_refusals(tmp_path: Path) -> None:
    atoms = _md_atoms(3, FLRH, 12)
    path = tmp_path / "a.pdb"
    _write_pdb(path, atoms, FLRH, extras=True)  # H and OXT are dropped
    pdb = read_pdb(path)
    present = np.asarray(TABLES.atom14_mask[FLRH]) > 0
    assert pdb.atom14.shape == (3, 4, 14, 3)
    assert pdb.resnames == ("PHE", "LEU", "ARG", "HIS")
    assert pdb.resnumbers == (1, 2, 3, 4)
    assert pdb.seqres.tolist() == FLRH
    diff = pdb.atom14[:, present] - atoms.numpy()[:, present]
    assert np.abs(diff).max() < 1e-3  # the PDB keeps three decimals

    _write_pdb(path, atoms, FLRH, drop=(1, "CB"))
    with pytest.raises(ValueError, match="residue 2 LEU is missing atom 'CB'"):
        read_pdb(path)
    assert read_pdb(path, backbone_only=True).atom14.shape[1] == 4

    other = [*FLRH[:3], RESNAMES.index("TRP")]
    _write_pdb(path, _md_atoms(1, other, 3), other)
    path.write_text(path.read_text().replace("TRP", "XYZ"))
    with pytest.raises(ValueError, match="not one of the 20 standard"):
        read_pdb(path)
    designed = read_pdb(path, backbone_only=True)
    assert designed.resnames[-1] == "XYZ"
    assert designed.seqres[-1] == 20

    empty = tmp_path / "empty.pdb"
    empty.write_text("REMARK nothing\nEND\n")
    with pytest.raises(ValueError, match="no atoms"):
        read_pdb(empty)


def test_l0_pdb_reader_rejects_chain_breaks_and_changing_atoms(
    tmp_path: Path,
) -> None:
    kinds = FLRH[:2]
    path = tmp_path / "gap.pdb"
    _write_pdb(path, _md_atoms(1, kinds, 3), kinds, numbers=[1, 5])
    with pytest.raises(ValueError, match="consecutive"):
        read_pdb(path)
    _write_pdb(path, _md_atoms(2, kinds, 4), kinds, rename=(1, "CB", "CG"))
    with pytest.raises(ValueError, match="model 1 does not have the atoms"):
        read_pdb(path)


# -- L0: task contract ------------------------------------------------------


@pytest.mark.parametrize("mode", sorted(MODES))
def test_l0_sample_follows_the_generator_contract(
    mode: str, tmp_path: Path
) -> None:
    task = _task_with_input(mode, tmp_path)
    nodes = torch.full((5,), 3)
    one_hot, charges, coords, mask = task.sample(
        nodesxsample=nodes, mode="ddpm", n_frames=0
    )
    n_atoms = 12 if mode == "design" else int(TABLES.atom14_mask[FLRH].sum())
    assert one_hot.shape == (5, n_atoms, 4)
    assert charges.shape == (5, n_atoms, 1)
    assert coords.shape == (5, n_atoms, 3)
    assert mask.shape == (5, n_atoms, 1)
    assert torch.isfinite(coords).all()
    assert (one_hot.sum(-1) == 1).all()
    assert set(charges.unique().tolist()) <= {6, 7, 8, 16}
    res = task.last_residues
    assert res is not None
    assert len(res["residuenames"]) == 5
    assert len(res["atomtypes"][0]) == n_atoms
    assert tuple(res["residuenumbers"].shape) == (5, n_atoms)
    assert task.n_node_dist == {n_atoms: 1}
    assert task.model is task
    assert task.prop_dist_model is None


def test_l0_sample_windows_chain_and_check_capacity(tmp_path: Path) -> None:
    sim = _task_with_input("sim", tmp_path)
    *_, coords, _ = sim.sample(nodesxsample=torch.zeros(20))
    assert coords.shape[0] == 20  # three chained windows of 8 frames
    ups = _task_with_input("upsampling", tmp_path)  # 4 coarse frames
    *_, coords, _ = ups.sample(nodesxsample=torch.zeros(16))
    assert coords.shape[0] == 16
    with pytest.raises(ValueError, match="need 3 windows"):
        ups.sample(nodesxsample=torch.zeros(17))


def test_l0_sample_refuses_what_it_cannot_do(tmp_path: Path) -> None:
    task = _task_with_input("sim", tmp_path)
    with pytest.raises(ValueError, match="n_frames"):
        task.sample(nodesxsample=torch.zeros(2), n_frames=5)
    with pytest.raises(RuntimeError, match=r"tasks\.sample_input"):
        _factory("sim").build().sample(nodesxsample=torch.zeros(2))
    with pytest.raises(ValueError, match="at least 2 models"):
        _task_with_input("tps", tmp_path, n_models=1)


@pytest.mark.parametrize("mode", ["sim", "design"])
def test_l0_tetrapeptide_checkpoints_refuse_other_lengths(
    mode: str, tmp_path: Path
) -> None:
    kinds = [*FLRH, FLRH[0]]
    path = tmp_path / "five.pdb"
    _write_pdb(path, _md_atoms(8, kinds, 1), kinds)
    with pytest.raises(ValueError, match="exactly 4 residues"):
        _factory(mode, path).build()


def test_l0_protein_checkpoint_takes_any_length(tmp_path: Path) -> None:
    kinds = FLRH * 3
    path = tmp_path / "twelve.pdb"
    _write_pdb(path, _md_atoms(1, kinds, 1), kinds)
    task = _factory("sim", path, abs_pos_emb=False, crop=256).build()
    *_, coords, _ = task.sample(nodesxsample=torch.zeros(3))
    assert coords.shape == (3, 3 * int(TABLES.atom14_mask[FLRH].sum()), 3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"hyena": True}, "hyena"),
        ({"mpnn": True}, "mpnn"),
        ({"no_frames": True}, "no_frames"),
        ({"ema": True}, "ema"),
        ({"prediction": "noise"}, "prediction"),
        ({"path_type": "Linear"}, "path_type"),
        ({"prepend_ipa": False}, "prepend_ipa"),
        ({"sampling_method": "heun"}, "sampling_method"),
        ({"rope_layout": "half_split"}, "rope_layout"),
        ({"atom_vocab": ["H", "C"]}, "atom_vocab"),
        ({"cond_interval": 3, "num_frames": 8}, "multiple"),
        ({"tps_condition": True}, "unsupported flag combination"),
        ({"sim_condition": False}, "unsupported flag combination"),
        ({"design": True}, "unsupported flag combination"),
    ],
)
def test_l0_factory_refuses_what_it_does_not_port(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ModelTaskFactory(**TINY, **kwargs).build()


def test_l0_factory_ignores_platform_overrides() -> None:
    task = ModelTaskFactory(
        **TINY, node_feature_dim=0, train_set=None, hyena=False
    ).build()
    assert task.cfg.mode == "sim"
    assert ModelTaskFactory.generation_time_keys == (
        "sample_input",
        "num_steps",
    )


def test_l0_step_override_reaches_the_euler_sampler(tmp_path: Path) -> None:
    task = _task_with_input("design", tmp_path)
    assert task.T == 50
    apply_total_step_override(task, 7)
    assert task.T == 7
    calls: list[int] = []
    inner = task.net.forward_inference

    def counted(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls.append(1)
        return inner(*args, **kwargs)

    task.net.forward_inference = counted  # type: ignore[method-assign]
    task.sample(nodesxsample=torch.zeros(2))
    assert len(calls) == 6  # a 7-point grid is 6 left-Euler steps
    calls.clear()
    task.sample(nodesxsample=torch.zeros(2), num_steps=4)
    assert len(calls) == 3


def test_l0_step_override_is_ignored_by_dopri5(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    task = _task_with_input("sim", tmp_path)
    apply_total_step_override(task, 7)
    with caplog.at_level(logging.WARNING):
        task.sample(nodesxsample=torch.zeros(2))
    assert "ignored by the adaptive dopri5 sampler" in caplog.text


def test_l0_contract_methods_on_a_training_batch() -> None:
    task = _factory("sim").build()
    batch = to_batch(_item(8))
    loss, stats = task(batch)
    assert loss.shape == ()
    assert math.isfinite(float(loss))
    assert float(stats["loss"]) == float(loss)
    pred, target = task.predict_and_target(batch)
    assert pred.shape == (1,)
    assert not target.any()
    assert float(task.evaluate(pred, target)["val_loss"]) == float(pred[0])
    loss.backward()
    assert task.net.latent_to_emb.weight.grad is not None


def test_l0_design_batch_reports_the_recovery_metrics() -> None:
    task = _factory("design").build()
    loss, stats = task(to_batch(_item(8)))
    assert math.isfinite(float(loss))
    for key in (
        "loss_continuous",
        "loss_discrete",
        "design_aa_recovery",
        "cond_aa_recovery",
    ):
        assert key in stats


def test_l0_training_time_sampling_uses_the_pool() -> None:
    task = _factory("sim").build()
    with pytest.raises(RuntimeError, match="sample_input"):
        task.sample(nodesxsample=torch.zeros(2))
    task.set_pool([_item(8, 1), _item(8, 2)])
    assert task.node_dist_model is not None
    sizes = task.node_dist_model.sample(3)
    *_, coords, _ = task.sample(nodesxsample=sizes)
    assert coords.shape[0] == 3
    ups = _factory("upsampling").build()
    ups.set_pool([_item(8, 1)])
    *_, coords, _ = ups.sample(nodesxsample=torch.zeros(4))
    assert coords.shape[0] == 4


def test_l0_generative_factory_writes_xyz_and_readable_pdbs(
    tmp_path: Path,
) -> None:
    task = _task_with_input("sim", tmp_path)
    out = tmp_path / "gen"
    GenerativeFactory(
        task=task,
        task_type="unconditional",
        num_generate=4,
        mol_size=[0, 0],
        batch_size=4,
        output_path=str(out),
    ).run()
    for i in range(4):
        assert (out / f"molecule_{i:04d}.xyz").exists()
        assert (out / f"structure_{i:03d}.pdb").exists()
    pdb = read_pdb(out / "structure_000.pdb")  # a valid generation input
    assert pdb.resnames == ("PHE", "LEU", "ARG", "HIS")
    assert pdb.atom14.shape == (1, 4, 14, 3)


# -- data -------------------------------------------------------------------


def _write_arrays(
    root: Path, name: str, kinds: list[int], frames: int, seed: int
) -> str:
    """Write ``<name>.npy`` and return the one-letter sequence."""
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{name}.npy", _md_atoms(frames, kinds, seed).numpy())
    return "".join("ARNDCQEGHILKMFPSTWYV"[k] for k in kinds)


def test_data_items_follow_the_training_recipe(tmp_path: Path) -> None:
    letters = _write_arrays(tmp_path, "FLRH", FLRH, 30, 1)
    csv = tmp_path / "split.csv"
    csv.write_text(f"name,seqres\nFLRH,{letters}\n")
    data = MDGenDataModule(
        root=str(tmp_path), train_split=str(csv), num_frames=8, crop=4
    )
    data.load()
    assert data.train_set is not None
    assert data.valid_set is not None
    item = data.train_set[0]
    assert item["trans"].shape == (8, 4, 3)
    assert item["rots"].shape == (8, 4, 3, 3)
    assert item["torsions"].shape == (8, 4, 7, 2)
    assert item["torsion_mask"].shape == (4, 7)
    assert item["seqres"].tolist() == FLRH
    assert len(data.valid_set) == 1
    batch = data.collate_fn([data.train_set[0], data.train_set[0]])
    assert batch["trans"].shape == (2, 8, 4, 3)
    task = _factory("sim").build()
    loss, _ = task(batch)
    loss.backward()
    assert math.isfinite(float(loss))
    pool = data.train_set.start_pool(3)
    assert len(pool) == 1
    task.set_pool(pool)
    *_, coords, _ = task.sample(nodesxsample=torch.zeros(2))
    assert coords.shape[0] == 2


def test_data_atlas_crops_after_computing_torsions_on_the_full_chain(
    tmp_path: Path,
) -> None:
    kinds = FLRH * 2
    letters = ""
    for rep in (1, 2, 3):
        letters = _write_arrays(tmp_path, f"long_R{rep}", kinds, 20, rep)
        _write_arrays(tmp_path, f"short_R{rep}", FLRH[:3], 20, 4 + rep)
    csv = tmp_path / "atlas.csv"
    csv.write_text(f"name,seqres\nlong,{letters}\nshort,FLR\n")
    ds = MDGenDataset(tmp_path, csv, num_frames=6, atlas=True, crop=5)
    cropped = ds._window("long", 1, 3, 2)  # noqa: SLF001
    full = frame_item(
        torch.from_numpy(np.load(tmp_path / "long_R1.npy")[3:9]),
        torch.tensor(kinds),
    )
    assert cropped["torsions"].shape == (6, 5, 7, 2)
    assert torch.equal(cropped["torsions"], full["torsions"][:, 2:7])
    assert torch.equal(cropped["trans"], full["trans"][:, 2:7])
    assert cropped["mask"].tolist() == [1.0] * 5
    padded = ds._window("short", 1, 0, None)  # noqa: SLF001
    assert padded["trans"].shape == (6, 5, 3)
    assert padded["mask"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert not padded["torsion_mask"][3:].any()
    assert torch.equal(padded["rots"][:, 3:], torch.eye(3).expand(6, 2, 3, 3))
    pool = ds.start_pool(2)
    assert [p["seqres"].shape[0] for p in pool] == [5, 3]  # never padded


# -- L2, L3 -----------------------------------------------------------------


@pytest.mark.skip(reason="n/a: no parent")
def test_l2_reduction_to_the_parent_model() -> None:
    """MDGen has no parent model in the platform."""


def test_l3_one_window_overfit() -> None:
    item = _item(6, 21)
    batch = to_batch(item)
    task = _factory("sim", num_frames=6, sampling_method="euler").build()
    optimizer = torch.optim.Adam(task.parameters(), lr=3e-3)

    def mean_loss(seed: int, repeats: int = 40) -> float:
        torch.manual_seed(seed)  # the same (t, noise) draws before and after
        with torch.no_grad():
            return sum(float(task(batch)[0]) for _ in range(repeats)) / repeats

    before = mean_loss(123)
    for _ in range(300):
        optimizer.zero_grad()
        task(batch)[0].backward()
        optimizer.step()
    after = mean_loss(123)
    assert after < 0.85 * before, (before, after)
    task.eval()
    atom14, kinds = task._infer(sim_window(item, 6), 50)  # noqa: SLF001
    assert atom14.shape == (1, 6, 4, 14, 3)
    assert torch.isfinite(atom14).all()
    assert torch.equal(kinds[0, 0], item["seqres"])
