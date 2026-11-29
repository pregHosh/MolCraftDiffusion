# Tutorial 3: Training a Time-Aware Guidance Model

> **Prerequisites:** [Tutorial 2 — Training a Property Predictor](02_training_regressor.md) · **You'll learn:** training a time-aware regressor on noisy geometries (`guidance`, `guidance_esen`) for gradient guidance · **Next:** [Tutorial 4 — Fine-Tuning](04_finetuning.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Train a time-aware property predictor on diffused structures to steer generation via Gradient Guidance (GG). |
| **You need** | A labelled ASE database and the noise schedule used by your base diffusion generator. |
| **Main command** | `MolCraftDiff train my_guidance_run.yaml` |
| **Success looks like** | A guidance checkpoint whose `diffusion_steps` and noise parameters match the base generator. |

Training a guidance model mirrors training a standard regressor ([Tutorial 2](02_training_regressor.md)) with one crucial difference: **each training batch is corrupted to a random diffusion timestep $t \in [0, t_{\max}]$**, so the model learns to predict properties — and supply meaningful coordinate/feature gradients — along the denoising trajectory.

---

## Choosing a Guidance Task Config

MolCraftDiffusion provides two time-aware guidance configs matching different equivariant backbones:

| `tasks:` config | Backbone | Required `data.data_type` | Notes |
| :--- | :--- | :--- | :--- |
| `guidance` *(default)* | EGCL | `pyg` | Standard PyG guidance model. |
| `guidance_esen` | eSEN | `pyg` | Equivariant spherical-channel guidance. **Must keep `sphere_embedding_type: "mlp"` or `"gaussian"`** so gradients differentiate cleanly with respect to 3D coordinates. |

```yaml
defaults:
  - data: mol_dataset
  - tasks: guidance        # or: guidance_esen (pyg)
  - engine: lightning      # or: engine: original
  - logger: default        # or: logger: wandb
  - trainer: regression
  - _self_
```

---

## Key Parameters for Guidance

### Essential Paths & Data Settings

| Parameter | Example Override | Notes / Recommendations |
| :--- | :--- | :--- |
| `trainer.output_path` | `"training_outputs/my_guidance"` | **Required:** Output directory for logs and checkpoints. |
| `data.ase_db_path` | `"data/my_dataset.db"` | Compiled ASE database with property labels. |
| `data.dataset_name` | `"my_guidance_pyg"` | Unique cache name matching your chosen `data_type`. |
| `data.data_type` | `"pyg"` | **Required:** `"pyg"` for `guidance` and `guidance_esen`. |
| `data.batch_size` | `128` | Larger batches stabilise noisy-timestep gradients. |

### Architecture & Noise-Injection Settings

| Parameter | Example Override | Notes / Recommendations |
| :--- | :--- | :--- |
| `tasks.task_learn` | `["S1_exc", "T1_exc"]` | **Required:** Target properties to predict on noisy geometries. |
| `tasks.hidden_size` | `512` | Hidden width (EGCL default: `num_layers: 1`, `num_sublayers: 4`). |
| `tasks.diffusion_steps` | `900` | Number of diffusion timesteps. **Must match your base generative model.** |
| `tasks.nu_arr` | `[2, 2, 2]` | Polynomial noise schedule powers for `[coords, atom types, charges]` (note: `diffusion_noise_schedule` is ignored by guidance tasks). |
| `tasks.t_max` | `0.8` | Maximum normalised noise level $t \in [0, 1]$ seen during training. |
| `tasks.loss_weighting` | `"linear"` | Timestep loss weighting: `"none"`, `"linear"` *(default)*, or `"snr"`. |
| `tasks.norm_values` | `[1, 4, 10]` | Input scaling `[coords, atom types, charges]` matching the base diffusion model. |
| `tasks.diffusion_noise_precision` | `1e-5` | Precision parameter of the polynomial noise schedule. |

---

## Putting It All Together

Here is a complete, runnable `my_guidance_run.yaml`:

```yaml
defaults:
  - data: mol_dataset
  - tasks: guidance
  - engine: lightning
  - logger: default
  - trainer: regression
  - _self_

name: "my_time_aware_guidance_model"
seed: 42

trainer:
  output_path: "training_outputs/my_guidance_model"
  num_epochs: 100

data:
  ase_db_path: "data/my_dataset.db"
  dataset_name: "my_guidance_pyg"
  data_type: "pyg"
  atom_vocab: [H, C, N, O, F]
  batch_size: 128

tasks:
  task_learn: ["S1_exc", "T1_exc"]
  hidden_size: 512
  num_layers: 1
  num_sublayers: 4
  diffusion_steps: 900
  t_max: 0.8
  loss_weighting: "linear"
```

Launch training:

```bash
MolCraftDiff train my_guidance_run.yaml
```

---

## Verify the Result

Check that validation loss decreases across timesteps and verify that `diffusion_steps`, `nu_arr`, and `norm_values` match the base generative checkpoint before plugging this model into Gradient Guidance.

## Troubleshooting

- **Unstable or noisy guidance at generation time:** Almost always a mismatch in `diffusion_steps`, `nu_arr`, or `norm_values` relative to the base diffusion model.
- **Zero or NaN gradients with `guidance_esen`:** Confirm `tasks.sphere_embedding_type` is `"mlp"` or `"gaussian"`.
- **Target not found:** Check `tasks.task_learn` against the exact ASE row keys / CSV column names.

## Next Steps

Deploy your time-aware guidance checkpoint with Gradient Guidance (GG) or hybrid CFG+GG in **[Tutorial 7: Property-Directed Generation](07_property_directed.md)**.
