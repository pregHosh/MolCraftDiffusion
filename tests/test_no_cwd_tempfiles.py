"""XYZ writing and xTB helpers must not touch or pollute the current working directory."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from MolecularDiffusion.runmodes.analyze import xtb_optimization
from MolecularDiffusion.utils.geometry.geom_utils import save_xyz_file
from MolecularDiffusion.utils.metrics import geom_metrics


def test_save_xyz_file_writes_directly_without_touching_readonly_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ro_cwd = tmp_path / "ro_cwd"
    out_dir = tmp_path / "out"
    ro_cwd.mkdir()
    out_dir.mkdir()
    os.chmod(ro_cwd, stat.S_IRUSR | stat.S_IXUSR)
    try:
        monkeypatch.chdir(ro_cwd)
        one_hot = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        positions = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        save_xyz_file(str(out_dir), one_hot, positions, atom_decoder=["H", "C"])
        assert (out_dir / "molecule_000.xyz").is_file()
        assert list(ro_cwd.iterdir()) == []
    finally:
        os.chmod(ro_cwd, stat.S_IRWXU)


def test_xtb_optimization_runs_in_tempdir_and_rejects_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    # A stale xtbopt.xyz in CWD must NEVER be picked up on xtb failure.
    stale = cwd / "xtbopt.xyz"
    stale.write_text("stale\n")
    inp = tmp_path / "mol.xyz"
    inp.write_text("1\n\nH 0 0 0\n")
    out = tmp_path / "mol_opt.xyz"

    seen_cwds = []

    def fake_run(cmd, cwd=None, **kwargs):
        seen_cwds.append(cwd)
        return SimpleNamespace(returncode=1, stdout="xtb error")

    monkeypatch.chdir(cwd)
    monkeypatch.setattr(xtb_optimization.sp, "run", fake_run)

    res = xtb_optimization.optimize_molecule(str(inp), charge=0, level="gfn2", timeout=60)
    assert res is None
    assert not (cwd / "mol_opt.xyz").exists()
    assert stale.exists()
    assert seen_cwds and seen_cwds[0] != str(cwd)


def test_check_neutrality_does_not_delete_cwd_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    charges = cwd / "charges"
    wbo = cwd / "wbo"
    charges.write_text("keep")
    wbo.write_text("keep")
    inp = tmp_path / "mol.xyz"
    inp.write_text("1\n\nH 0 0 0\n")

    seen_cwds = []

    def fake_run(cmd, cwd=None, **kwargs):
        seen_cwds.append(cwd)
        return SimpleNamespace(
            returncode=0,
            stdout="Number of electrons and spin multiplicity do not match\n",
        )

    monkeypatch.chdir(cwd)
    monkeypatch.setattr(geom_metrics.sp, "run", fake_run)

    assert geom_metrics.check_neutrality(str(inp)) is False
    assert charges.read_text() == "keep"
    assert wbo.read_text() == "keep"
    assert seen_cwds and seen_cwds[0] != str(cwd)
