"""The banner prints once to stderr per CLI run and never on import."""

import os
import subprocess
import sys
from pathlib import Path

import MolecularDiffusion.cli.main as cli_main

SRC = Path(__file__).resolve().parents[1] / "src"
GLYPH = max((l.strip() for l in cli_main._BANNER.splitlines()), key=len)  # one art line
ENV = dict(os.environ, PYTHONPATH=str(SRC), CUDA_VISIBLE_DEVICES="")
# what the `MolCraftDiff` console script does
ENTRY = "from MolecularDiffusion.cli.main import cli; cli()"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-W", "ignore", *args],
        env=ENV, capture_output=True, text=True, timeout=300, check=True,
    )


def test_library_and_cli_import_are_silent() -> None:
    for stmt in (
        "import MolecularDiffusion",
        "import MolecularDiffusion.cli",
        "import MolecularDiffusion.cli.main",
    ):
        res = _run("-c", stmt)
        assert GLYPH not in res.stdout, stmt
        assert GLYPH not in res.stderr, stmt
        assert res.stdout == "", stmt


def test_cli_help_and_version_show_the_banner_once_on_stderr() -> None:
    for flag in ("--help", "--version"):
        res = _run("-c", ENTRY, flag)
        assert GLYPH not in res.stdout, flag
        assert res.stderr.count(GLYPH) == 1, flag
