"""Checkpoint auto-selection respects metric direction and legacy nested dirs."""

from __future__ import annotations

from pathlib import Path

from MolecularDiffusion.cli.generate import (
    _select_best_checkpoint,
    _select_best_pkl_checkpoint,
)


def test_autopick_minimizes_loss_metrics(tmp_path: Path) -> None:
    (tmp_path / "epoch=1-val_loss=1.250.ckpt").write_bytes(b"a")
    (tmp_path / "epoch=5-val_loss=0.312.ckpt").write_bytes(b"b")
    (tmp_path / "epoch=9-val_loss=0.800.ckpt").write_bytes(b"c")
    (tmp_path / "last.ckpt").write_bytes(b"last")

    _, best, _ = _select_best_checkpoint(str(tmp_path))
    assert best is not None
    assert Path(best).name == "epoch=5-val_loss=0.312.ckpt"


def test_autopick_maximizes_score_metrics(tmp_path: Path) -> None:
    (tmp_path / "epoch=1-gen_validity=0.450.ckpt").write_bytes(b"a")
    (tmp_path / "epoch=4-gen_validity=0.920.ckpt").write_bytes(b"b")
    (tmp_path / "epoch=7-gen_validity=0.710.ckpt").write_bytes(b"c")

    _, best, _ = _select_best_checkpoint(str(tmp_path))
    assert best is not None
    assert Path(best).name == "epoch=4-gen_validity=0.920.ckpt"


def test_autopick_finds_legacy_nested_val_loss_checkpoints(tmp_path: Path) -> None:
    nested = tmp_path / "epoch=3-val_loss=val"
    nested.mkdir()
    best_legacy = nested / "loss=0.145.ckpt"
    worse_legacy = nested / "loss=0.990.ckpt"
    best_legacy.write_bytes(b"best")
    worse_legacy.write_bytes(b"worse")

    _, best, _ = _select_best_checkpoint(str(tmp_path))
    assert best == str(best_legacy)


def test_autopick_falls_back_to_last_ckpt_when_unscored(tmp_path: Path) -> None:
    (tmp_path / "other.ckpt").write_bytes(b"a")
    last = tmp_path / "last.ckpt"
    last.write_bytes(b"last")

    _, best, _ = _select_best_checkpoint(str(tmp_path))
    assert best == str(last)


def test_pkl_autopick_minimizes_loss_metric(tmp_path: Path) -> None:
    (tmp_path / "diffusion-epoch=1-metric=86996.0000.pkl").write_bytes(b"bad")
    (tmp_path / "diffusion-epoch=5-metric=372.0000.pkl").write_bytes(b"best")
    (tmp_path / "edm_stat.pkl").write_bytes(b"stats")
    (tmp_path / "last.pkl").write_bytes(b"last")

    best = _select_best_pkl_checkpoint(str(tmp_path))
    assert best is not None
    assert Path(best).name == "diffusion-epoch=5-metric=372.0000.pkl"
