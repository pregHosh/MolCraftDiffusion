# Tutorial 2: Training a Property Predictor (Regressor / Classifier)

> **Prerequisites:** [Tutorial 1 — Training a Diffusion Model](01_training_diffusion.md) · **You'll learn:** training a scalar or multi-task 3D property predictor (`regression`, `regression_esen`, `regression_equiformer`, `regression_mol3d`) and self-supervised `ssl3d_*` pretraining · **Next:** [Tutorial 3 — Training a Guidance Model](03_training_guidance.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Train a 3D graph model to predict one or more scalar molecular properties (regression or classification). |
| **You need** | A labelled ASE database (or CSV+XYZ dataset) and the target property names. |
| **Main command** | `MolCraftDiff train my_regressor_run.yaml` |
| **Success looks like** | Validation metrics improve and checkpoints appear under `trainer.output_path`. |

This tutorial shows how to train a standalone 3D property predictor using `tasks: regression` (EGCL backbone), `tasks: regression_esen` (eSEN), `tasks: regression_equiformer` (Equiformer), or `tasks: regression_mol3d` (Mol3D). For clean-structure screening use `MolCraftDiff predict` and `MolCraftDiff eval-predict` ([Tutorial 8](08_eval_predict.md)); for steering a diffusion sampler at noisy timesteps, train a time-aware guidance model instead ([Tutorial 3](03_training_guidance.md)).

:::{tip}
**Need self-supervised 3D representations?** Pretrain an equivariant encoder with `tasks: ssl3d_egcl`, `ssl3d_egt`, `ssl3d_esen`, or `ssl3d_equiformer`, then fine-tune or extract embeddings with `MolCraftDiff analyze featurize` ([Tutorial 9](09_analyze.md)).
:::

---

## Configuration

Load `tasks: regression` and `trainer: regression` via Hydra `defaults:`:

```yaml
defaults:
  - data: mol_dataset
  - tasks: regression      # EGCL backbone (or: tasks: regression_esen)
  - engine: lightning      # or: engine: original
  - logger: default        # or: logger: wandb
  - trainer: regression
  - _self_
```

## Key Parameters

### Essential Paths & Data Settings

| Parameter | Example Override | Notes / Recommendations |
| :--- | :--- | :--- |
| `trainer.output_path` | `"training_outputs/my_regressor"` | **Required:** Where checkpoints and logs are saved. |
| `data.ase_db_path` | `"data/my_dataset.db"` | Compiled ASE database containing target properties (see [Tutorial 0](00_data_preparation.md)). |
| `data.dataset_name` | `"my_regressor_pyg"` | Unique cache identifier so `pyg` caches do not collide with `pointcloud` caches. |
| `data.data_type` | `"pyg"` | **Required:** `regression` and `regression_esen` operate on PyG spatial graphs (`pyg`). |
| `data.batch_size` | `128` | Larger batch sizes generally train smoothly for property prediction. |

### Task Hyperparameters

| Parameter | Example Override | Notes / Recommendations |
| :--- | :--- | :--- |
| `tasks.task_learn` | `["S1_exc", "T1_exc"]` | **Required:** Exact column/key names of the target properties in your dataset. |
| `tasks.criterion` | `"mse"` | Loss function: `"mse"` / `"mae"` for regression, or `"bce"` / `"ce"` for classification. |
| `tasks.metric` | `["mae", "rmse"]` | Logged metrics — supports `mae`, `rmse`, `r2`, `pearsonr`, `spearmanr` (regression) and `acc`, `mcc`, `auroc`, `auprc` (classification). |
| `tasks.hidden_size` | `512` | Hidden width of the EGCL backbone (`512` is a strong starting point). |
| `tasks.num_layers` | `1` | Single EGCL block with multiple sublayers is standard for property prediction. |
| `tasks.num_sublayers` | `4` | Depth inside the EGCL block. |
| `tasks.act_fn` | `{_target_: torch.nn.ReLU}` | Activation function. |

### Trainer Settings (`trainer: regression`)

| Parameter | Example Override | Notes / Recommendations |
| :--- | :--- | :--- |
| `trainer.optimizer_choice` | `"adam"` | Solid default for property prediction. |
| `trainer.lr` | `0.0005` | Regressors typically tolerate a higher learning rate than diffusion models. |
| `trainer.scheduler` | `"reducelronplateau"` | Automatically decays LR when validation loss plateaus. |
| `trainer.ema_decay` | `0.0` | EMA is normally disabled for regressors. |

---

## Putting It All Together

Here is a complete, runnable `my_regressor_run.yaml`:

```yaml
defaults:
  - data: mol_dataset
  - tasks: regression
  - engine: lightning
  - logger: default
  - trainer: regression
  - _self_

name: "my_s1_t1_regressor"
seed: 42

trainer:
  output_path: "training_outputs/my_s1_t1_regressor"
  num_epochs: 100

data:
  ase_db_path: "data/my_dataset.db"
  dataset_name: "my_s1_t1_pyg"
  data_type: "pyg"
  atom_vocab: [H, C, N, O, F]
  batch_size: 128

tasks:
  task_learn: ["S1_exc", "T1_exc"]
  hidden_size: 512
  num_layers: 1
  num_sublayers: 4
```

Launch training:

```bash
MolCraftDiff train my_regressor_run.yaml
```

---

## Alternative Backbone (`regression_esen`) & Self-Supervised Pretraining (`ssl3d`)

To swap the EGCL backbone for the equivariant **eSEN** spherical-channel backbone, change a single line in `defaults:`:

```yaml
defaults:
  - data: mol_dataset
  - tasks: regression_esen
  - engine: lightning
  - logger: default
  - trainer: regression
  - _self_
```

Key eSEN-specific `tasks:` overrides replace EGCL's `num_sublayers`: `hidden_size`, `hidden_channels`, `num_layers`, `lmax`, `mmax`, and `sphere_embedding_type`. Target configuration (`task_learn`, `criterion`, `metric`, `mlp_*`, `target_normalization`) behaves identically across both backbones.

*(Note: EquiformerV2 is integrated for 3D generation and self-supervised pretraining — `diffusion_pyg_equiformer`, `diffusion_fm_equiformer`, `diffusion_tabasco_equiformer`, `vae_equiformer`, and `ssl3d_equiformer` — rather than `regression`.)*

**Self-supervised pretraining (`ssl3d_*`):** If you have a large pool of *unlabelled* 3D geometries and a smaller labelled property dataset, you can pretrain an EGCL, EGT, eSEN, or EquiformerV2 encoder with `tasks: ssl3d_egcl` / `ssl3d_egt` / `ssl3d_esen` / `ssl3d_equiformer` (coordinate denoising, masked atom types, pairwise distance, or VAE objectives) before fine-tuning or extracting embeddings via `MolCraftDiff analyze featurize -b ssl3d`.

---

## Verify the Result

Confirm that validation metrics improve over epochs and that the checkpoint stores the expected `task_learn` names. Before screening generated molecules, evaluate the trained checkpoint on a held-out labelled split with `MolCraftDiff eval-predict` ([Tutorial 8](08_eval_predict.md)).

## Troubleshooting

- **Missing target:** Verify that each entry in `tasks.task_learn` matches an ASE row key or CSV column name exactly.
- **Batching error:** Ensure `data.data_type: "pyg"` is set and that you are not reusing a cached `pointcloud` `.pt` file under the same `data.dataset_name`.
- **Wrong output width at inference:** Make `tasks.task_learn` match the trained property list in both training and `predict` configs.

## Next Steps

- **[Tutorial 3: Training a Guidance Model](03_training_guidance.md)** — Train a time-aware version of this model for Gradient Guidance.
- **[Tutorial 8: Predict & Evaluate](08_eval_predict.md)** — Run standalone inference and benchmark accuracy.
