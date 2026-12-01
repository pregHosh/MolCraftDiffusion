"""Generation command for MolCraft CLI.

Adapted from scripts/generate.py for package-level execution.
"""

import glob
import os
import re
import time
import copy
import pickle

import hydra
import torch
from MolecularDiffusion.device import get_device
from omegaconf import DictConfig, OmegaConf

from MolecularDiffusion.core import Engine
from MolecularDiffusion.core.checkpoint import (  # noqa: F401  (old private names stay importable)
    get_ckpt_meta as _get_ckpt_meta,
    validate_task_type as _validate_task_type,
    select_ckpt_file as _select_ckpt_file,
    extract_clean_state_dict as _extract_clean_state_dict,
    apply_total_step_override as _apply_total_step_override,
    extract_ema_state_dict as _extract_ema_state_dict,
)
from MolecularDiffusion.runmodes.generate.tasks_generate import GenerativeFactory
from MolecularDiffusion.utils import (
    RankedLogger,
    seed_everything,
    recursive_module_to_device,
    move_stray_tensor_attrs,
)

from MolecularDiffusion.cli._common import (  # noqa: F401  (is_rank_zero stays importable from here)
    is_rank_zero,
    log_hyperparameters as _log_hyperparameters,
)

log = RankedLogger(__name__, rank_zero_only=True)


def _stamp_condition_names(task, checkpoint):
    """Stamp condition_names from checkpoint onto the task object."""
    _, condition_names = _get_ckpt_meta(checkpoint)
    if condition_names is not None:
        task.condition = condition_names
        log.info(f"Loaded condition_names from checkpoint: {condition_names}")


def _task_config_defines_atom_vocab(task_config):
    if task_config is None:
        return False
    try:
        vocab = task_config.get("atom_vocab", None)
    except Exception:
        return False
    return vocab is not None and vocab != "???"


def _apply_ema_weights(task, ckpt, use_ema):
    """Overwrite `task`'s weights with the checkpoint's EMA weights when `use_ema`.

    Loading a Lightning checkpoint restores only the raw `task.*` weights and sets the
    EMA copy aside, so generation silently runs on the raw weights. Opt-in rather than
    default: some checkpoints hold a stale EMA that generates worse than the raw weights.
    """
    ema = _extract_ema_state_dict(ckpt)
    if not ema:
        if use_ema:
            log.warning("use_ema=True but the checkpoint has no EMA weights; using the raw weights.")
        return
    if not use_ema:
        log.info(
            "Checkpoint also holds EMA weights; generating from the raw weights. "
            "Set use_ema=true to generate from the EMA weights instead."
        )
        return
    target = task.state_dict()
    usable = {k: v for k, v in ema.items() if k in target and v.shape == target[k].shape}
    task.load_state_dict(usable, strict=False)
    log.info(
        f"Using EMA weights: {len(usable)} of the model's {len(target)} tensors loaded "
        f"from the checkpoint's EMA copy ({len(ema) - len(usable)} EMA tensors skipped as "
        "missing or shape-mismatched)."
    )
    if len(usable) < len(target):
        log.warning(
            f"{len(target) - len(usable)} tensors kept their raw weights, so the model "
            "mixes raw and EMA weights."
        )


# Keys the caller may override even though the architecture came from the checkpoint.
# The path-valued ones are baked in at train time and are resolved again on load, so
# without this a checkpoint trained elsewhere (a cluster, another user's tree) cannot
# be run locally at all. Architecture keys are deliberately NOT here — those must keep
# matching the weights.
_CALLER_OWNED_KEYS = (
    "chkpt_path", "autoencoder_ckpt", "vae_ckpt", "shape_cache_path",
    "size_distribution_path", "normalize_condition", "extra_norm_values",
    "reference_freeze_mode",
)


def _declared_generation_time_keys(*configs):
    """Extra caller-owned config keys a task factory declares for itself.

    Generalises `_CALLER_OWNED_KEYS`: instead of the platform hardcoding one more
    name per model, a factory whose config carries a generation-time value (an
    input-molecule pool, an sdf/smi/db path, a sampling knob) declares it as a
    class attribute, exactly like the `train_set` seam declares a parameter::

        class ModelTaskFactory:
            generation_time_keys = ("sample_input",)

    A factory that declares nothing behaves exactly as before.
    """
    for config in configs:
        target = config.get("_target_") if config is not None else None
        if not target:
            continue
        try:
            factory_cls = hydra.utils.get_class(target)
        except Exception:  # unresolvable target — the caller will fail louder later
            continue
        return tuple(getattr(factory_cls, "generation_time_keys", ()) or ())
    return ()


def _caller_overrides(ckpt_config, caller_config, base_keys=()):
    """Values from the generate config that win over the checkpoint's task config."""
    if ckpt_config is None or caller_config is None:
        return {}
    keys = tuple(base_keys) + _declared_generation_time_keys(ckpt_config, caller_config)
    overrides = {}
    for key in keys:
        value = caller_config.get(key)
        if value is not None:
            overrides[key] = value
    return overrides


def load_lightning_model(chkpt_path, task_config, atom_vocab=None, total_step=0, use_ema=False):
    """Load model from Lightning checkpoint (.ckpt).

    `use_ema=True` generates from the checkpoint's EMA weights instead of the raw ones.
    """
    log.info(f"Loading Lightning checkpoint from: {chkpt_path}")

    expected_task_type = task_config.get("task_type") if task_config is not None else None

    try:
        from MolecularDiffusion.core.engine_lightning import EngineLightning

        # Validate before full model reconstruction
        raw_ckpt = torch.load(chkpt_path, map_location="cpu", weights_only=False)
        _validate_task_type(raw_ckpt, expected_task_type)

        # This path rebuilds the task purely from the checkpoint's hyperparameters, so
        # generation-time keys the caller set in the generate config would be lost.
        # Only factory-declared keys are applied here — _CALLER_OWNED_KEYS is left to
        # the fallback path below so every checkpoint that loads today loads identically.
        ckpt_model_config = (raw_ckpt.get("hyper_parameters") or {}).get("model_config")
        load_kwargs = {}
        overrides = _caller_overrides(ckpt_model_config, task_config)
        if overrides:
            merged_model_config = copy.deepcopy(ckpt_model_config)
            for key, value in overrides.items():
                log.info(f"Override from generate config: tasks.{key} = {value}")
                merged_model_config[key] = value
            load_kwargs["model_config"] = merged_model_config

        wrapper = EngineLightning.load_from_checkpoint(chkpt_path, map_location="cpu", strict=False, weights_only=False, **load_kwargs)
        log.info("Successfully loaded model using EngineLightning.load_from_checkpoint")
        _apply_ema_weights(wrapper.task, raw_ckpt, use_ema)

        if atom_vocab and hasattr(wrapper.task, 'atom_vocab') and wrapper.task.atom_vocab is None:
            wrapper.task.atom_vocab = atom_vocab
        
        # Apply diffusion_steps override from config
        if total_step > 0:
            override_occured = False
            
            # 1. Override main task
            t_obj = wrapper.task
            if hasattr(t_obj, 'model'):
                m_obj = t_obj.model
                if hasattr(m_obj, 'T'):
                    log.info(f"Overriding main task diffusion steps (T): {m_obj.T} -> {total_step}")
                    m_obj.T = total_step
                    override_occured = True
                elif hasattr(m_obj, 'fm_num_timesteps'):
                    log.info(f"Overriding main task flow matching steps: {m_obj.fm_num_timesteps} -> {total_step}")
                    m_obj.fm_num_timesteps = total_step
                    override_occured = True
            
            if hasattr(t_obj, 'T') and not override_occured:
                log.info(f"Overriding main task diffusion steps (T): {t_obj.T} -> {total_step}")
                t_obj.T = total_step
                override_occured = True
                
            # 2. Handle LDMTask (Latent Diffusion)
            if hasattr(t_obj, 'interpolant') and hasattr(t_obj.interpolant, 'num_timesteps'):
                log.info(f"Overriding LDM interpolant steps: {t_obj.interpolant.num_timesteps} -> {total_step}")
                t_obj.interpolant.num_timesteps = total_step
                override_occured = True

            # 3. Override EMA model if present
            if wrapper.ema_model is not None:
                ema_t_obj = wrapper.ema_model
                ema_override = False
                if hasattr(ema_t_obj, 'model'):
                    ema_m_obj = ema_t_obj.model
                    if hasattr(ema_m_obj, 'T'):
                        log.info(f"Overriding EMA model diffusion steps (T): {ema_m_obj.T} -> {total_step}")
                        ema_m_obj.T = total_step
                        ema_override = True
                if not ema_override and hasattr(ema_t_obj, 'T'):
                    ema_t_obj.T = total_step
                if hasattr(ema_t_obj, 'interpolant') and hasattr(ema_t_obj.interpolant, 'num_timesteps'):
                    ema_t_obj.interpolant.num_timesteps = total_step

            if not override_occured:
                log.warning(f"Failed to find any attribute (T, fm_num_timesteps, interpolant.num_timesteps) to override with total_step={total_step}")
             
        _stamp_condition_names(wrapper.task, raw_ckpt)
        if 'reference_indices' in raw_ckpt:
            wrapper.task.reference_indices = raw_ckpt['reference_indices']
        if 'reference_freeze_mode' in raw_ckpt:
            wrapper.task.reference_freeze_mode = raw_ckpt['reference_freeze_mode']
        if 'reference_feature_stats' in raw_ckpt:
            wrapper.task.reference_feature_stats = raw_ckpt['reference_feature_stats']
        if 'reference_scaffold' in raw_ckpt:
            wrapper.task.reference_scaffold = raw_ckpt['reference_scaffold']
        wrapper.task.eval()
        return wrapper.task

    except Exception as e:
        log.warning(f"EngineLightning.load_from_checkpoint failed ({type(e).__name__}: {e}). Falling back to manual config reconstruction.")
    
    # Fallback: Load checkpoint manually
    checkpoint = torch.load(chkpt_path, map_location="cpu", weights_only=False)
    _validate_task_type(checkpoint, expected_task_type)

    hparams = checkpoint.get("hyper_parameters", {})
    caller_task_config = task_config
    ckpt_model_config = hparams.get("model_config")
    if ckpt_model_config is not None:
        task_config = OmegaConf.create(ckpt_model_config)
        log.info("Loaded task configuration from checkpoint hyperparameters")
        config_source = "checkpoint"
    elif task_config is None:
        raise ValueError("task_config not provided and 'model_config' not found in checkpoint.")
    else:
        config_source = "generate config"
        log.warning(
            "Checkpoint has no 'model_config'; rebuilding the architecture from the "
            "generate config instead. If the two disagree, weights load partially and "
            "silently — check the key counts logged below."
        )

    task_config = copy.deepcopy(task_config)
    OmegaConf.set_readonly(task_config, False)
    OmegaConf.set_struct(task_config, False)

    # The saved model_config points at the pretraining checkpoint used during training,
    # which may not exist here. Weights come from this checkpoint's state_dict anyway.
    if task_config.get("chkpt_path"):
        log.info(f"Clearing stale chkpt_path from task config: {task_config.chkpt_path}")
        task_config.chkpt_path = None

    # Caller-owned keys: the platform-wide `_CALLER_OWNED_KEYS` plus whatever this
    # factory declares via `generation_time_keys`. See `_declared_generation_time_keys`.
    for key, override in _caller_overrides(
        ckpt_model_config, caller_task_config, _CALLER_OWNED_KEYS
    ).items():
        log.info(f"Override from generate config: tasks.{key} = {override}")
        task_config[key] = override

    n_types = len(atom_vocab) if atom_vocab else 0
    
    if OmegaConf.is_missing(task_config, "num_atom_types") or task_config.get("num_atom_types") == "???":
        task_config.num_atom_types = n_types if n_types > 0 else 100

    # Ensure use_unknown_fallback is consistently applied during reconstruction
    ckpt_fallback = hparams.get("use_unknown_fallback")
    if ckpt_fallback is not None:
        task_config.use_unknown_fallback = ckpt_fallback
        log.info(f"Setting use_unknown_fallback={ckpt_fallback} from checkpoint hparams")
    elif task_config.get("use_unknown_fallback") is True:
        log.info("Using use_unknown_fallback=True from provided task config")

    if hasattr(task_config, "transformer_config"):
        if OmegaConf.is_missing(task_config.transformer_config, "atom_dim"):
            task_config.transformer_config.atom_dim = task_config.num_atom_types

    if hasattr(task_config, "dataset_stats"):
        if OmegaConf.is_missing(task_config.dataset_stats, "max_atoms"):
            task_config.dataset_stats.max_atoms = 150

    log.info(f"Building task from config: {task_config._target_}")
    instantiate_kwargs = {}
    if atom_vocab is not None and not _task_config_defines_atom_vocab(task_config):
        instantiate_kwargs["atom_vocab"] = atom_vocab
    task_factory = hydra.utils.instantiate(task_config, **instantiate_kwargs)
    task = task_factory.build()
    
    state_dict = checkpoint.get('state_dict', {})
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('task.'):
            cleaned_state_dict[key[5:]] = value
        else:
            cleaned_state_dict[key] = value
    
    load_result = task.load_state_dict(cleaned_state_dict, strict=False)
    from MolecularDiffusion.core.checkpoint import check_incompatible_keys

    check_incompatible_keys(load_result, type(task).__name__, len(cleaned_state_dict))
    missing = list(getattr(load_result, "missing_keys", []) or [])
    unexpected = list(getattr(load_result, "unexpected_keys", []) or [])
    log.info(
        f"Loaded state_dict (architecture from {config_source}): "
        f"{len(cleaned_state_dict)} keys offered, "
        f"{len(missing)} missing, {len(unexpected)} unexpected"
    )
    _apply_ema_weights(task, checkpoint, use_ema)
    _stamp_condition_names(task, checkpoint)

    if 'data_stats' in checkpoint:
        task.tabasco_model.set_data_stats(checkpoint['data_stats'])
    if 'node_dist_model' in checkpoint:
        task.node_dist_model = checkpoint['node_dist_model']
    if 'prop_dist_model' in checkpoint:
        task.prop_dist_model = checkpoint['prop_dist_model']
    if 'property_norms' in checkpoint:
        task.property_norms = checkpoint['property_norms']
    if 'reference_indices' in checkpoint:
        task.reference_indices = checkpoint['reference_indices']
    if 'reference_freeze_mode' in checkpoint:
        task.reference_freeze_mode = checkpoint['reference_freeze_mode']
    if 'reference_feature_stats' in checkpoint:
        task.reference_feature_stats = checkpoint['reference_feature_stats']
    if 'reference_scaffold' in checkpoint:
        task.reference_scaffold = checkpoint['reference_scaffold']
    
    _apply_total_step_override(task, total_step)
    
    task.eval()
    return task


def _preimport_task_target(task_config) -> None:
    """Import the task factory's module before torch.load() unpickles a
    checkpoint.

    Some backbone layer files run a module-level torch.load() as an import
    side effect (e.g. equiformer_v2_s/wigner.py's precomputed Wigner-D
    cache). If that import is first triggered by pickle's unpickler while
    resolving a class -- i.e. nested inside another torch.load() -- the
    inner call's cleanup deletes torch's thread-local map_location state
    before the outer call's own cleanup runs, raising
    "AttributeError: '_thread._local' object has no attribute
    'map_location'" (torch/serialization.py::_load). Importing the task's
    module ahead of time avoids the nesting. Best-effort: any failure here
    just forgoes the pre-warm, since only some backbones need it.
    """
    target = task_config.get("_target_") if task_config is not None else None
    if target:
        try:
            hydra.utils.get_class(target)
        except Exception:
            pass


def _metric_is_minimize(metric_name: str) -> bool:
    from MolecularDiffusion.core.checkpoint import metric_is_minimize

    return metric_is_minimize(metric_name)


def _infer_higher_is_better_from_run_config(search_dir: str) -> bool | None:
    """Infer selection direction from a saved Hydra/training config if present."""
    from MolecularDiffusion.runmodes.train.eval import (
        _resolve_task_config,
        resolve_higher_is_better,
    )

    cur = os.path.abspath(search_dir)
    for _ in range(3):
        for rel in (os.path.join(".hydra", "config.yaml"), "config.yaml"):
            cfg_path = os.path.join(cur, rel)
            if not os.path.isfile(cfg_path):
                continue
            try:
                cfg = OmegaConf.load(cfg_path)
            except Exception:
                continue
            tasks_cfg = cfg.get("tasks") or {}
            engine_cfg = cfg.get("engine") or {}
            task_type = tasks_cfg.get("task_type")
            override = engine_cfg.get("eval_higher_is_better")
            if override is not None:
                return bool(override)
            if task_type:
                gen_analysis = cfg.get(
                    "generative_analysis",
                    tasks_cfg.get("generative_analysis", False),
                )
                try:
                    task_eval_cfg = _resolve_task_config(str(task_type))
                except ValueError:
                    return None
                return resolve_higher_is_better(
                    task_eval_cfg,
                    generative_analysis=bool(gen_analysis),
                    override=None,
                )
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def _select_best_checkpoint(chkpt_directory: str) -> tuple[list[str], str | None, str]:
    """Discover checkpoint files (including legacy nested dirs) and pick the best."""
    from MolecularDiffusion.core.checkpoint import parse_ckpt_metric

    if os.path.isfile(chkpt_directory):
        sidecar_dir = os.path.dirname(chkpt_directory) or "."
        return [chkpt_directory], chkpt_directory, sidecar_dir

    sidecar_dir = chkpt_directory
    ckpt_files: list[str] = []
    for pattern in ("*.ckpt", "*.pt", "*.pth"):
        ckpt_files.extend(
            glob.glob(os.path.join(chkpt_directory, "**", pattern), recursive=True)
        )
    ckpt_files = sorted(set(ckpt_files))
    if not ckpt_files:
        return [], None, sidecar_dir

    scored: list[tuple[str, float, bool]] = []
    for ckpt_file in ckpt_files:
        if os.path.basename(ckpt_file) == "last.ckpt":
            continue
        rel = os.path.relpath(ckpt_file, chkpt_directory).replace("\\", "/")
        parsed = parse_ckpt_metric(rel)
        if parsed is not None:
            name, val = parsed
            scored.append((ckpt_file, val, _metric_is_minimize(name)))

    if scored:
        minimize = scored[0][2]
        best_checkpoint = (
            min(scored, key=lambda item: item[1])[0]
            if minimize
            else max(scored, key=lambda item: item[1])[0]
        )
        return ckpt_files, best_checkpoint, sidecar_dir

    last_ckpt = os.path.join(sidecar_dir, "last.ckpt")
    best_checkpoint = last_ckpt if os.path.exists(last_ckpt) else ckpt_files[0]
    return ckpt_files, best_checkpoint, sidecar_dir


def _select_best_pkl_checkpoint(chkpt_directory: str) -> str | None:
    """Pick the best original-engine ``.pkl`` checkpoint using run-config direction."""
    if os.path.isfile(chkpt_directory):
        return chkpt_directory if chkpt_directory.endswith(".pkl") else None
    edm_chem = os.path.join(chkpt_directory, "edm_chem.pkl")
    if os.path.exists(edm_chem):
        return edm_chem
    checkpoint_files = sorted(
        f
        for f in glob.glob(os.path.join(chkpt_directory, "*.pkl"))
        if "edm_stat.pkl" not in os.path.basename(f)
    )
    if not checkpoint_files:
        # Original engine writes checkpoints into engine_logs/version_N/.
        def _ver_num(d: str) -> int:
            try:
                return int(os.path.basename(d).split("_")[-1])
            except ValueError:
                return -1

        version_dirs = sorted(
            (
                d
                for d in glob.glob(os.path.join(chkpt_directory, "engine_logs", "version_*"))
                if os.path.isdir(d)
            ),
            key=_ver_num,
        )
        for vdir in reversed(version_dirs):
            found = sorted(
                f
                for f in glob.glob(os.path.join(vdir, "*.pkl"))
                if "edm_stat.pkl" not in os.path.basename(f)
            )
            if found:
                checkpoint_files = found
                break
    if not checkpoint_files:
        checkpoint_files = sorted(
            f
            for f in glob.glob(os.path.join(chkpt_directory, "**", "*.pkl"), recursive=True)
            if "edm_stat.pkl" not in os.path.basename(f)
        )
    if not checkpoint_files:
        return None
    scored: list[tuple[str, float]] = []
    for ckpt_file in checkpoint_files:
        if os.path.basename(ckpt_file) == "last.pkl":
            continue
        match = re.search(r"metric=(-?\d+(?:\.\d+)?)\.pkl", os.path.basename(ckpt_file))
        if match:
            scored.append((ckpt_file, float(match.group(1))))
    if scored:
        search_dir = os.path.dirname(scored[0][0]) or chkpt_directory
        higher_is_better = _infer_higher_is_better_from_run_config(search_dir)
        if higher_is_better is None:
            higher_is_better = _infer_higher_is_better_from_run_config(chkpt_directory)
        if higher_is_better:
            return max(scored, key=lambda item: item[1])[0]
        return min(scored, key=lambda item: item[1])[0]
    ckpt_dir = os.path.dirname(checkpoint_files[0]) or chkpt_directory
    last_pkl = os.path.join(ckpt_dir, "last.pkl")
    return last_pkl if os.path.exists(last_pkl) else checkpoint_files[0]


def load_model(chkpt_directory, task_config=None, atom_vocab=None, total_step=0, base_chkpt_path=None, use_ema=False):
    """Load model from checkpoint directory with auto-detection.

    If the selected checkpoint is a LoRA-only delta (marked `lora_only`), `base_chkpt_path`
    (the pretrained checkpoint, file or directory) is required and the model is
    reconstructed as base weights + LoRA delta.
    """
    ckpt_files, best_checkpoint, sidecar_dir = _select_best_checkpoint(chkpt_directory)

    if ckpt_files and best_checkpoint is not None:

        # Detect checkpoint format before loading. Legacy Engine checkpoints may use
        # .pt/.pth/.ckpt extensions but store top-level "hyperparameters"; load those
        # through Engine.load_from_checkpoint so architecture comes from the checkpoint.
        _preimport_task_target(task_config)
        peek = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
        if "hyperparameters" in peek and ("model" in peek or "ema_model" in peek):
            log.info(f"Loading legacy engine checkpoint from: {best_checkpoint}")
            expected_task_type = task_config.get("task_type") if task_config is not None else None
            _validate_task_type(peek, expected_task_type)
            engine = Engine(None, None, None, None, None)
            engine = engine.load_from_checkpoint(best_checkpoint, interference_mode=True)
            task = engine.model
            _stamp_condition_names(task, peek)
            for attr in (
                "reference_indices",
                "reference_freeze_mode",
                "reference_feature_stats",
                "reference_scaffold",
            ):
                if attr in peek:
                    setattr(task, attr, peek[attr])
            _apply_total_step_override(task, total_step)
            task.eval()
        else:
            task = load_lightning_model(best_checkpoint, task_config, atom_vocab, total_step, use_ema=use_ema)

        try:
            with open(os.path.join(sidecar_dir, "edm_stat.pkl"), "rb") as file:
                edm_stats = pickle.load(file)
            task.node_dist_model = edm_stats.get("node")
            if "prop" in edm_stats:
                task.prop_dist_model = edm_stats["prop"]
            if "reference_freeze_mode" in edm_stats:
                task.reference_freeze_mode = edm_stats["reference_freeze_mode"]
            if "reference_feature_stats" in edm_stats:
                task.reference_feature_stats = edm_stats["reference_feature_stats"]
            if "reference_scaffold" in edm_stats:
                task.reference_scaffold = edm_stats["reference_scaffold"]
        except (ImportError, FileNotFoundError):
            log.warning("edm_stat.pkl not found")
        
        return task
    
    # Original engine (.pkl files)
    model_path = _select_best_pkl_checkpoint(chkpt_directory)
    if not model_path:
        raise FileNotFoundError(f"No checkpoints found in {chkpt_directory}")

    log.info(f"Loading original engine checkpoint from: {model_path}")

    # Validate task_type for original engine checkpoints
    expected_task_type = task_config.get("task_type") if task_config is not None else None
    _preimport_task_target(task_config)
    raw_ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    _validate_task_type(raw_ckpt, expected_task_type)

    edm_stats = {
        "node": None,
        "prop": None,
        "reference_freeze_mode": None,
        "reference_feature_stats": None,
        "reference_scaffold": None,
    }
    stat_candidates = [
        os.path.join(chkpt_directory, "edm_stat.pkl") if os.path.isdir(chkpt_directory) else "",
        os.path.join(os.path.dirname(model_path), "edm_stat.pkl"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(model_path))), "edm_stat.pkl"),
    ]
    stat_path = next((p for p in stat_candidates if p and os.path.exists(p)), "")
    if stat_path:
        try:
            with open(stat_path, "rb") as file:
                loaded_stats = pickle.load(file)
            if "node" in loaded_stats:
                edm_stats["node"] = loaded_stats["node"]
            elif "node_dist_model" in loaded_stats:
                edm_stats["node"] = loaded_stats["node_dist_model"]
            if "prop" in loaded_stats:
                edm_stats["prop"] = loaded_stats["prop"]
            elif "prop_dist_model" in loaded_stats:
                edm_stats["prop"] = loaded_stats["prop_dist_model"]
            for key in (
                "reference_freeze_mode",
                "reference_feature_stats",
                "reference_scaffold",
            ):
                if key in loaded_stats:
                    edm_stats[key] = loaded_stats[key]
        except Exception as e:
            log.warning(f"Failed to load edm_stat.pkl: {e}")
    
    engine = Engine(None, None, None, None, None)
    engine = engine.load_from_checkpoint(model_path, interference_mode=True)
    task = engine.model
    _stamp_condition_names(task, raw_ckpt)
    if 'reference_indices' in raw_ckpt:
        task.reference_indices = raw_ckpt['reference_indices']
    if 'reference_freeze_mode' in raw_ckpt:
        task.reference_freeze_mode = raw_ckpt['reference_freeze_mode']
    if 'reference_feature_stats' in raw_ckpt:
        task.reference_feature_stats = raw_ckpt['reference_feature_stats']
    if 'reference_scaffold' in raw_ckpt:
        task.reference_scaffold = raw_ckpt['reference_scaffold']

    if edm_stats["node"] is not None:
        task.node_dist_model = edm_stats["node"]
    if edm_stats["prop"] is not None:
        task.prop_dist_model = edm_stats["prop"]
    if edm_stats["reference_freeze_mode"] is not None:
        task.reference_freeze_mode = edm_stats["reference_freeze_mode"]
    if edm_stats["reference_feature_stats"] is not None:
        task.reference_feature_stats = edm_stats["reference_feature_stats"]
    if edm_stats["reference_scaffold"] is not None:
        task.reference_scaffold = edm_stats["reference_scaffold"]
    
    _apply_total_step_override(task, total_step)

    task.eval()
    return task


def _assert_generate_config(cfg: DictConfig):
    """Crash early if the user passed a non-generation config to the generate command."""
    has_trainer = "trainer" in cfg
    has_interference = "interference" in cfg
    has_chkpt_dir = "chkpt_directory" in cfg

    if has_trainer:
        raise ValueError(
            "Config contains 'trainer' — this looks like a training config, "
            "not a generation config. Did you mean: molcraft train <config>?"
        )
    missing = []
    if not has_interference:
        missing.append("'interference'")
    if not has_chkpt_dir:
        missing.append("'chkpt_directory'")
    if missing:
        raise ValueError(
            f"Config is missing required block(s): {', '.join(missing)}. "
            "Please provide a generation config (e.g., configs/gen_config.yaml)."
        )


def generate(cfg: DictConfig) -> None:
    """Main generation function."""
    _assert_generate_config(cfg)
    if cfg.get("seed") is not None:
        seed_everything(cfg.seed, workers=True)

    # Reconcile diffusion_steps: a root value > 0 always wins; only 0, None or an
    # absent root key falls back to tasks.diffusion_steps. There is deliberately
    # no "900 means unset" sentinel: it made a root 900 silently lose to a
    # tasks default (e.g. diffusion_painn's 400).
    diffusion_steps = cfg.get("diffusion_steps") or 0
    if diffusion_steps == 0 and "diffusion_steps" in cfg.tasks:
        diffusion_steps = cfg.tasks.diffusion_steps
        log.info(f"Using diffusion_steps from tasks config: {diffusion_steps}")
    elif diffusion_steps > 0:
        log.info(f"Using diffusion_steps from root config: {diffusion_steps}")

    task = load_model(
        cfg.chkpt_directory,
        task_config=cfg.tasks,
        atom_vocab=cfg.atom_vocab,
        total_step=diffusion_steps,
        base_chkpt_path=cfg.get("base_chkpt_path"),
        use_ema=bool(cfg.get("use_ema", False)),
    )

    if not hasattr(task, 'atom_vocab') or task.atom_vocab is None:
        task.atom_vocab = cfg.atom_vocab

    # Reconcile atom_vocab with the model's one-hot width. Models trained with
    # allow_unknown=True carry an extra "unknown" class (train.py appends 'Suisei'),
    # so the one-hot head is len(vocab)+1 wide. If the gen config's atom_vocab is one
    # short, decoding falls out of the one-hot path and uses the raw atomic-number
    # channel, which is often garbage (negative/huge Z) -> broken molecules. Append the
    # unknown token so decoding matches how the model was trained.
    model_obj = getattr(task, "model", None)
    ohe_width = getattr(model_obj, "n_core_ohe", None) or getattr(model_obj, "num_classes", None)
    if (
        ohe_width is not None
        and getattr(task, "atom_vocab", None) is not None
        and len(task.atom_vocab) == ohe_width - 1
        and getattr(model_obj, "use_unknown_fallback", False)
    ):
        task.atom_vocab = list(task.atom_vocab) + ["Suisei"]
        log.warning(
            f"atom_vocab had {ohe_width - 1} entries but the model's one-hot head is "
            f"{ohe_width}-wide (trained with allow_unknown). Appended 'Suisei' unknown "
            f"token so decoding uses the one-hot path instead of the raw atomic-number channel."
        )

    device = get_device()
    if not hasattr(task, 'device'):
        recursive_module_to_device(task, device)
    else:
        # recursive_module_to_device also assigns `child_module.device = device`,
        # which raises AttributeError on a task whose `device` is a read-only
        # property (e.g. `next(self.parameters()).device`, used by ~30 task
        # classes including DiffLinkerTask) -- checkpoints are always loaded
        # with map_location="cpu" (load_lightning_model above), so without this
        # branch every such task silently stayed on CPU regardless of GPU
        # availability. Plain .to() moves parameters/buffers without touching
        # attribute assignment, so it's safe for both property and plain-attr
        # `device` implementations.
        task.to(device)

    # Some backbones (e.g. EquiformerV2's SO3 rotation mapping) lazily cache
    # tensors as plain instance attributes rather than registered buffers --
    # .to(device) above never reaches those, so they stay wherever
    # map_location loaded them (see move_stray_tensor_attrs docstring).
    move_stray_tensor_attrs(task, device)

    # --- Reconcile extra_norm_values between training config and loaded model ---
    # The generation config may default extra_norm_values=[] even though the
    # checkpoint was trained WITH extras (weights expanded via adjust_weights).
    # This causes in_node_nf mismatch: model thinks z is 21-d but network expects 26-d.
    if hasattr(task, 'model') and hasattr(task.model, 'ndim_extra'):
        model_extras = list(getattr(task.model, 'extra_norm_values', []) or [])
        # Try to discover the training extra_norm_values from the checkpoint directory
        train_extras = None
        train_cfg_path = os.path.join(cfg.chkpt_directory, '..', '..', 'config.yaml')
        if not os.path.exists(train_cfg_path):
            train_cfg_path = os.path.join(cfg.chkpt_directory, '..', 'config.yaml')
        if not os.path.exists(train_cfg_path):
            train_cfg_path = os.path.join(cfg.chkpt_directory, 'config.yaml')
        if os.path.exists(train_cfg_path):
            from omegaconf import OmegaConf as _OC
            try:
                train_cfg = _OC.load(train_cfg_path)
                _extras = train_cfg.get('tasks', {}).get('extra_norm_values', None)
                if _extras is not None and len(_extras) > 0:
                    train_extras = list(_extras)
            except Exception:
                pass

        if train_extras and len(train_extras) > len(model_extras):
            n_new = len(train_extras) - len(model_extras)
            log.warning(
                f"Patching model: extra_norm_values mismatch. "
                f"Model has {len(model_extras)} extras, training config has {len(train_extras)}. "
                f"Adding {n_new} extra dims to in_node_nf/num_classes."
            )
            task.model.extra_norm_values = tuple(train_extras)
            task.model.ndim_extra = len(train_extras)
            task.model.in_node_nf += n_new
            task.model.num_classes += n_new

    # Inject chkpt_directory into condition_configs for feature config discovery
    if "condition_configs" in cfg.interference:
        from omegaconf import open_dict
        with open_dict(cfg.interference):
            cfg.interference.condition_configs["chkpt_directory"] = cfg.chkpt_directory

    log.info(f"Instantiating generator... <{cfg.interference._target_}>")
    generator: GenerativeFactory = hydra.utils.instantiate(cfg.interference, task=task)

    object_dict = {"cfg": cfg, "task": task, "generator": generator}

    log.info("Logging hyperparameters!")
    log_hyperparameters(object_dict)
    
    os.makedirs(cfg.interference.output_path, exist_ok=True)

    if is_rank_zero():
        config_path = os.path.join(cfg.interference.output_path, "config.yaml")
        with open(config_path, "w") as f:
            OmegaConf.save(config=cfg, f=f)
        log.info(f"Configuration saved to {config_path}")

        # config.yaml above is what was asked for. This is what the run actually uses:
        # values reconciled against the checkpoint after it was loaded. Without it there
        # is no artifact showing the difference, and several of these keys are read from
        # the checkpoint rather than the config.
        effective = {
            "chkpt_directory": cfg.chkpt_directory,
            "task_type": getattr(task, "task_type", None),
            "atom_vocab": list(getattr(task, "atom_vocab", None) or []),
            "condition_names": list(getattr(task, "condition", None) or []),
            "diffusion_steps": getattr(getattr(task, "model", None), "T", None),
            "reference_freeze_mode": getattr(task, "reference_freeze_mode", None),
            "has_reference_scaffold": getattr(task, "reference_scaffold", None) is not None,
            "has_node_dist_model": getattr(task, "node_dist_model", None) is not None,
            "has_prop_dist_model": getattr(task, "prop_dist_model", None) is not None,
            "extra_norm_values": list(
                getattr(getattr(task, "model", None), "extra_norm_values", None) or []
            ),
            "interference": OmegaConf.to_container(cfg.interference, resolve=True),
        }
        prop_dist = getattr(task, "prop_dist_model", None)
        normalizer = getattr(prop_dist, "normalizer", None) if prop_dist else None
        if normalizer:
            # The bounds target_values are normalized against. Recorded because a raw
            # target is meaningless without them.
            effective["condition_normalizer"] = {
                k: {kk: float(vv) for kk, vv in v.items()} for k, v in normalizer.items()
            }
        effective_path = os.path.join(cfg.interference.output_path, "effective_config.yaml")
        with open(effective_path, "w") as f:
            OmegaConf.save(config=OmegaConf.create(effective), f=f)
        log.info(f"Effective (post-checkpoint) configuration saved to {effective_path}")

    generator.run()


def log_hyperparameters(object_dict: dict):
    """Log hyperparameters for debugging."""
    _log_hyperparameters(object_dict, log, model_params=False)


def generate_main(cfg: DictConfig):
    """Entry point for CLI generate command."""
    start_time = time.time()
    generate(cfg)
    total_time = time.time() - start_time
    log.warning(f"Total time of execution: {total_time:.2f} seconds")
