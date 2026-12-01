"""Synthetic accessibility score must work from a read-only package tree."""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

from rdkit import Chem

from MolecularDiffusion.utils.chem import sascore


def test_sascore_reads_gzip_from_readonly_directory(tmp_path, monkeypatch) -> None:
    ro_dir = tmp_path / "readonly_utils"
    ro_dir.mkdir()
    src_gz = Path(sascore.path) / "fpscores.pkl.gz"
    assert src_gz.is_file(), f"Bundled {src_gz} is missing"
    dst_gz = ro_dir / "fpscores.pkl.gz"
    shutil.copy2(src_gz, dst_gz)

    os.chmod(dst_gz, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)

    try:
        monkeypatch.setattr(sascore, "path", str(ro_dir))
        if hasattr(sascore, "fscores"):
            monkeypatch.delattr(sascore, "fscores")

        mol = Chem.MolFromSmiles("CCO")
        score = sascore.calculateScore(mol)
        assert 1.0 <= score <= 10.0
        assert sorted(p.name for p in ro_dir.iterdir()) == ["fpscores.pkl.gz"]
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)
        os.chmod(dst_gz, stat.S_IRUSR | stat.S_IWUSR)
