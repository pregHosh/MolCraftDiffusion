# Tutorial 1: Training a Diffusion & Generative Model

> **Prerequisites:** [Tutorial 0 — Data Preparation](00_data_preparation.md) · **You'll learn:** configuring and launching a 3D generative training run with Hydra overrides, choosing a training engine, and swapping model architectures · **Next:** [Generate molecules from your checkpoint](05_generation_overview.md) · [Train a property predictor](02_training_regressor.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Train a de novo 3D generative model from a prepared molecular dataset. |
| **You need** | A compiled ASE database (or CSV+XYZ dataset) and one experiment YAML file. |
| **Main command** | `MolCraftDiff train my_first_run.yaml` |
| **Success looks like** | Training/validation metrics and checkpoints (`.ckpt` or `.pkl`) appear under `trainer.output_path`. |

This tutorial walks through training a 3D molecular generative model from scratch using MolCraftDiffusion's **override-only Hydra workflow**. The walkthrough uses the default EDM (`tasks: diffusion`) backbone, and the exact same pattern applies to every other architecture in the platform — flow matching, bond-explicit `graph3d` models, latent diffusion, conformers, or pocket models.

:::{figure} ../asset/figures/diffusion_denoising_flow.png
:alt: Reverse denoising and flow-matching trajectory from noise to a 3D molecule
:class: mc-figure

3D generative models learn to transform a Gaussian prior cloud ($t = 1.0$) into valid 3D molecular geometries ($t = 0.0$) via stochastic diffusion (DDPM/DDIM) or ODE flow matching (`euler`/`heun`).
:::

## Quickstart

Create a minimal `my_first_run.yaml` (or copy a bundled starter config with `MolCraftDiff zoo config`):

```bash
MolCraftDiff train my_first_run.yaml data.ase_db_path=data/my_dataset.db
```

The rest of this tutorial explains what goes into `my_first_run.yaml`: the `defaults` list, engine choice, key hyperparameters, and how to swap architectures.

---

## The "Override-Only" Workflow

MolCraftDiffusion composes configs with [Hydra](https://hydra.cc/). Rather than editing packaged defaults under `src/MolecularDiffusion/configs/`, keep **one compact YAML file per experiment** that inherits bundled templates via `defaults:` and overrides only what changes.

### Step 1: Choose a Training Engine

MolCraftDiffusion ships two training engines. Select one in your `defaults:` list:

| Engine key | Class | Description |
| :--- | :--- | :--- |
| `engine: lightning` *(recommended)* | `EngineLightning` | PyTorch Lightning wrapper (`core/engine_lightning.py`). Automatic multi-GPU DDP/strategy selection, dual checkpointing (monitored top-k + `last.ckpt`), built-in `GenerativeEvalCallback`, `accumulate_grad_batches`, and W&B/CSV logging. |
| `engine: original` | `Engine` | Native PyTorch training loop (`core/engine.py`). Supports SLURM `SLURM_PROCID`/`SLURM_GPUS_ON_NODE` DDP, manual AMP scaler control, and legacy `.pkl` checkpoints. |

```yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion
  - engine: lightning   # recommended (omit or set engine: original for native Engine)
  - logger: default     # or: logger: wandb
  - trainer: default
  - _self_
```

If `engine:` is omitted, MolCraftDiffusion falls back to `engine: original`. Both engines support `trainer.num_steps` (step-based termination), EMA (`trainer.ema_decay`), adaptive gradient clipping, NaN/Inf gradient skipping, and decoupled LoRA/adapter learning rates (`trainer.lora_lr`, `tasks.adapter_lr`).

**Key behavioural differences between engines:**

| Behaviour | `engine: original` | `engine: lightning` |
| :--- | :--- | :--- |
| `trainer.validation_interval: N` | Validates at epochs `0, N, 2N, ...` | Validates after epochs `N, 2N, ...` (never at epoch 0) |
| Gradient accumulation | Not exposed via Hydra CLI | Set `engine.trainer_config.accumulate_grad_batches` |
| Validation loss (with `ema_decay > 0`) | Evaluated with EMA weights | Evaluated with EMA weights |
| Training-time `tasks.generative_analysis` | Uses EMA weights | Uses raw weights by default; set `generative_eval_use_ema: true` to sample with EMA weights |
| Weights loaded by `MolCraftDiff generate` | Prefers `ema_model` from `.pkl` | Loads **raw `task.*` weights** from `.ckpt` (EMA weights are stored alongside in `ema_model_state_dict`) |
| `trainer.precision` | `32`, `16`, `bf16` | `32`, `16`, `bf16`, or Lightning names (`bf16-mixed`, `64-true`, etc.) |

### Step 2: Swap Architectures with a Single `tasks:` Key

You are not limited to standard EGCL `diffusion`. Changing `tasks:` (and matching `data.data_type`) swaps the entire generative paradigm while keeping the same CLI and trainer:

| Paradigm | `tasks:` key | Required `data.data_type` |
| :--- | :--- | :--- |
| Standard 3D EDM (EGCL) | `diffusion` | `pointcloud` |
| Alternative EDM backbones | `diffusion_egt`, `diffusion_painn`, `diffusion_gfmdiff`, `diffusion_gcdm` | `pointcloud` |
| PyG EDM / Flow Matching | `diffusion_pyg_egcl`, `diffusion_fm_egcl`, `diffusion_fm_esen`, `diffusion_fm_equiformer` | `pyg` |
| Fast physics-tuned Flow Matching | `diffusion_tabasco` | `pointcloud` |
| Bond-explicit 3D Graphs | `diffusion_midi`, `diffusion_jodo`, `diffusion_flowmol_graph3d`, `diffusion_morph` | `graph3d` |
| Latent 3D Diffusion | `vae_geoldm` / `diffusion_geoldm`, `vae_transformer` / `diffusion_adit` | `pointcloud` |

See [Model Architectures](../architectures.md) for all 35+ architectures and [Tutorial 11](11_zoo_and_multi_arch.md) for runnable Model Zoo examples.

### Step 3: Set Your Key Parameters

#### Essential Paths & Data Caching

On the first run, the `DataModule` parses your dataset and writes `<data.root>/processed_data_<dataset_name>.pt` (or `processed_data_<dataset_name>_graph3d.pt` for `graph3d`; or `chunks_<tag>/` if `data.chunk_size` is set). Always assign a unique `data.dataset_name` per dataset to avoid cache collisions.

| Parameter | Example Override | Description |
| :--- | :--- | :--- |
| `trainer.output_path` | `"training_outputs/my_run"` | **Required:** Where logs, resolved configs, and checkpoints are written. |
| `data.ase_db_path` | `"data/qm9.db"` | Path to an ASE `.db`/`.aselmdb` file or directory of DB files (recommended over `data.filename` + `data.xyz_dir`). |
| `data.root` | `"data/processed"` | Directory for cached `.pt` dataset files. |
| `data.dataset_name` | `"my_molecule_set"` | Unique cache identifier for this dataset. |
| `data.atom_vocab` | `[H, C, N, O, F]` | Element vocabulary included in the dataset. |
| `data.max_atom` | `50` | Maximum atoms per molecule (larger molecules are filtered out). |

#### Core Training Hyperparameters

| Parameter | Example Override | Description |
| :--- | :--- | :--- |
| `trainer.num_epochs` | `200` | Maximum training epochs (`trainer.num_steps` also supported on both engines). |
| `trainer.lr` | `0.0001` | Base learning rate. |
| `data.batch_size` | `64` | Molecules per batch. |
| `seed` | `42` | Top-level random seed for reproducibility. |

#### Model & Task Hyperparameters (`tasks: diffusion`)

- **Unconditional Mode:** Leave `tasks.condition_names: []`.
- **Conditional Mode:** List property columns from your dataset in `tasks.condition_names`.
- **Classifier-Free Guidance (CFG):** Set `tasks.context_mask_rate > 0` (e.g. `0.1`) and `tasks.mask_value` to randomly drop conditions during training.
- **Condition Injection & Normalisation:** Control property scaling with `tasks.normalize_condition` (`maxmin`, `mad`, `value_N`, or `null`), and optionally route selected conditions through MLP adapters (`tasks.adapter_conditions`) or FiLM layers (`tasks.film_conditions`).
- **Self-Paced Curriculum Learning:** Enable with `tasks.sp_regularizer_deploy: true`. Choose `sp_regularizer_regularizer` from `hard`, `linear`, `logaritmic`, `logistic`, `polynomial`, or `hard_relax`. Leaving `sp_regularizer_lambda_: 0` (the default) enables automatic warmup calibration.
- **In-Training Generative Evaluation:** `tasks.generative_analysis: true` periodically draws samples and computes `metrics` (e.g. validity, connectivity, and optional `use_posebuster: true`).

| Parameter | Example Override | Description |
| :--- | :--- | :--- |
| `tasks.condition_names` | `["S1_exc", "T1_exc"]` | Property names for conditional training (`[]` for unconditional). |
| `tasks.context_mask_rate` | `0.1` | Condition drop probability (`0` for standard conditional, `> 0` for CFG). |
| `tasks.hidden_size` | `256` | Hidden dimension of the denoiser. |
| `tasks.num_layers` | `9` | Number of equivariant layers. |
| `tasks.diffusion_steps` | `500` | Number of diffusion timesteps. |
| `tasks.sp_regularizer_deploy` | `true` | Enable Self-Paced Learning curriculum. |
| `tasks.generative_analysis` | `true` | Sample and score molecules during validation epochs. |

#### Experiment Logging

Switch between local logs (`- logger: default`) and [Weights & Biases](https://wandb.ai/) (`- logger: wandb`) in `defaults:`. Set `name` at the top level for the run name, `logger.log_interval` for logging frequency, and `logger.project_wandb` when using W&B.

---

### Step 4: Putting It All Together

Here is a complete, runnable `my_first_run.yaml` for a **CFG-ready conditional diffusion model**:

```yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion
  - engine: lightning   # or: engine: original
  - logger: default     # switch to logger: wandb for W&B tracking
  - trainer: default
  - _self_

name: "my_cfg_model_training"
seed: 42

trainer:
  output_path: "training_outputs/my_cfg_model"
  num_epochs: 200
  lr: 0.0002

data:
  ase_db_path: "data/my_dataset.db"
  dataset_name: "my_cfg_dataset"
  data_type: "pointcloud"
  atom_vocab: [H, C, N, O, F]
  max_atom: 29
  batch_size: 64

tasks:
  condition_names: ["S1_exc", "T1_exc"]
  context_mask_rate: 0.1
  hidden_size: 256
  num_layers: 9
```

Launch training from any working directory:

```bash
MolCraftDiff train my_first_run.yaml
```

You can override any field on the command line without editing the YAML:

```bash
MolCraftDiff train my_first_run.yaml trainer.num_epochs=10 data.batch_size=32
```

---

## Verify the Result

Check `trainer.output_path` for the saved resolved config, logs, validation metrics, and checkpoints (`last.ckpt` + monitored top-k checkpoints under Lightning). Run a short smoke test (`trainer.num_epochs=2`) on a small subset before launching a long training schedule.

## Troubleshooting

- **Task or data `_target_` error:** Check that the names in `defaults:` match files under `src/MolecularDiffusion/configs/`.
- **Feature-width mismatch:** `atom_vocab`, `use_ohe_feature`, or `node_feature_choice` changed after the dataset cache was created — delete the old `.pt` cache or pick a new `data.dataset_name`.
- **Out of memory (OOM):** Lower `data.batch_size`, use `trainer.precision=bf16`, enable `engine.trainer_config.accumulate_grad_batches`, or enable `data.data_efficient_collator=true` (non-periodic `pointcloud` only).

## Next Steps

- **[Tutorial 2: Training a Property Predictor](02_training_regressor.md)** — Train a regressor or classifier on 3D structures.
- **[Tutorial 5: Generation Overview](05_generation_overview.md)** — Sample from your trained checkpoint.
- **[Tutorial 6: Structure-Guided Generation](06_structure_guided.md)** & **[Tutorial 7: Property-Directed Generation](07_property_directed.md)** — Steer generation with geometric or property targets.
