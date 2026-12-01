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


def test_autopick_handles_real_lightning_generative_names(tmp_path: Path) -> None:
    for metric in (
        "gen_Validity_Relax_and_connected",
        "gen_valid_posebuster",
        "gen_crystal_valid_rate",
    ):
        d = tmp_path / metric
        d.mkdir()
        (d / f"epoch=0-{metric}=0.086.ckpt").write_bytes(b"a")
        (d / f"epoch=2-{metric}=0.181.ckpt").write_bytes(b"b")
        (d / f"epoch=4-{metric}=0.110.ckpt").write_bytes(b"c")

        _, best, _ = _select_best_checkpoint(str(d))
        assert best is not None
        assert Path(best).name == f"epoch=2-{metric}=0.181.ckpt"


def test_pkl_autopick_respects_run_config_direction_and_version_dir(tmp_path: Path) -> None:
    # generative_analysis: true -> higher-is-better validity score
    run_gen = tmp_path / "run_gen"
    (run_gen / ".hydra").mkdir(parents=True)
    (run_gen / ".hydra" / "config.yaml").write_text(
        "generative_analysis: true\ntasks:\n  task_type: diffusion\n",
        encoding="utf-8",
    )
    v0 = run_gen / "engine_logs" / "version_0"
    v0.mkdir(parents=True)
    (v0 / "diffusion-epoch=0-metric=0.0060.pkl").write_bytes(b"a")
    (v0 / "diffusion-epoch=1-metric=0.0000.pkl").write_bytes(b"b")
    (v0 / "diffusion-epoch=4-metric=0.0139.pkl").write_bytes(b"c")

    best = _select_best_pkl_checkpoint(str(run_gen))
    assert best is not None
    assert Path(best).name == "diffusion-epoch=4-metric=0.0139.pkl"

    # generative_analysis: false -> lower-is-better loss
    run_loss = tmp_path / "run_loss"
    (run_loss / ".hydra").mkdir(parents=True)
    (run_loss / ".hydra" / "config.yaml").write_text(
        "generative_analysis: false\ntasks:\n  task_type: diffusion\n",
        encoding="utf-8",
    )
    v0_l = run_loss / "engine_logs" / "version_0"
    v0_l.mkdir(parents=True)
    (v0_l / "diffusion-epoch=0-metric=5.2000.pkl").write_bytes(b"a")
    (v0_l / "diffusion-epoch=2-metric=1.1000.pkl").write_bytes(b"b")

    best_loss = _select_best_pkl_checkpoint(str(run_loss))
    assert best_loss is not None
    assert Path(best_loss).name == "diffusion-epoch=2-metric=1.1000.pkl"


def test_select_ckpt_file_respects_direction() -> None:
    import tempfile
    from MolecularDiffusion.core.checkpoint import select_ckpt_file

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "epoch=1-val_loss=2.000.ckpt").write_bytes(b"a")
        (p / "epoch=2-val_loss=0.500.ckpt").write_bytes(b"b")
        assert Path(select_ckpt_file(str(p))).name == "epoch=2-val_loss=0.500.ckpt"


def test_diffusion_adit_higher_is_better() -> None:
    from MolecularDiffusion.runmodes.train.eval import TASK_REGISTRY

    assert TASK_REGISTRY["diffusion_adit"].higher_is_better is True


def test_engine_and_eval_predict_refuse_missing_weights(tmp_path: Path) -> None:
    import pytest
    import torch
    from MolecularDiffusion.cli.eval_predict import load_checkpoint_weights
    from MolecularDiffusion.core.engine import Engine

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    full_sd = model.state_dict()
    damaged_sd = {k: v for k, v in full_sd.items() if k != "1.weight"}

    # eval_predict refuses missing weights
    ckpt_path = tmp_path / "damaged.pkl"
    torch.save({"model": damaged_sd, "ema_model": damaged_sd}, ckpt_path)
    with pytest.raises(RuntimeError, match="missing weight keys"):
        load_checkpoint_weights(model, str(ckpt_path))

    # Engine.load and Engine.resume refuse missing weights even with strict=False
    eng = Engine.__new__(Engine)
    eng.model = model
    eng.ema_model = None
    eng.ema_decay = 0.0
    eng.device = torch.device("cpu")
    eng.optimizer = None
    eng.scheduler = None
    with pytest.raises(RuntimeError, match="missing weight keys"):
        eng.load(str(ckpt_path), load_optimizer=False, strict=False)
    with pytest.raises(RuntimeError, match="missing weight keys"):
        eng.resume(str(ckpt_path), strict=False)


def test_gen_inpaint_mask_clean_and_hybrid_cfg_requires_targets() -> None:
    import pytest
    from omegaconf import OmegaConf
    from MolecularDiffusion.runmodes.generate.tasks_generate import GenerativeFactory

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "MolecularDiffusion"
        / "configs"
        / "interference"
        / "gen_inpaint.yaml"
    )
    cfg = OmegaConf.load(cfg_path)
    assert list(cfg.condition_configs.inpaint_cfgs.mask_node_index) == []

    gf = GenerativeFactory.__new__(GenerativeFactory)
    gf.task_type = "inpaint_cfg"
    gf.condition_configs = {}
    gf.target_values = []
    with pytest.raises(ValueError, match="Target values must be provided"):
        gf.hybrid_guidance()
