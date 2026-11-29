# Tutorial 4: Fine-Tuning & Adaptation

> **Prerequisites:** [Tutorial 1 — Training a Diffusion Model](01_training_diffusion.md) · **You'll learn:** loading pretrained weights safely (`trainer.load_weights_from`), adding conditions with adapters/FiLM, parameter-efficient LoRA fine-tuning, and specialising for outpainting · **Next:** [Tutorial 5 — Generation Overview](05_generation_overview.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Adapt a pretrained checkpoint to a new chemical domain, new property conditions, or a fixed scaffold. |
| **You need** | A base checkpoint (`.ckpt` or `.pkl`), its matching architecture settings, and a target dataset. |
| **Main command** | `MolCraftDiff train finetune_add_condition.yaml` |
| **Success looks like** | Pretrained weights load cleanly (only newly added condition/adapter layers initialise fresh) and validation loss improves. |

Fine-tuning adapts a pretrained model to a new chemical space, teaches an unconditional model to respond to property conditions, or specialises it for scaffold outpainting — using a fraction of the compute required to train from scratch.

---

## How Checkpoints Are Loaded (Important!)

Use the right config key for your intent:

| Config key | Checkpoint formats | Behaviour | When to use |
| :--- | :--- | :--- | :--- |
| **`trainer.load_weights_from`** *(recommended)* | Lightning `.ckpt` **and** legacy `.pkl` | Loads model weights only (fresh optimizer/scheduler/epoch counter), automatically expands input layers when adding new conditions (`adjust_state_dict`), and preserves your new dataset's `node_dist_model` / `prop_dist_model` / `reference_freeze_mode`. | **All fine-tuning** (new dataset, adding conditions, outpainting, LoRA). |
| **`trainer.resume_from_checkpoint`** | Lightning `.ckpt` or legacy `.pkl` | Restores weights, optimizer state, LR scheduler, and epoch/step counter verbatim. | Resuming an interrupted training run on the **same** task and dataset. |
| `tasks.chkpt_path` *(legacy)* | Legacy `Engine` `.pkl` **only** | Raises a `KeyError` on Lightning `.ckpt` files. Prefer `trainer.load_weights_from`. | Legacy original-engine configs only. |

:::{warning}
**Backbone architecture must match.** Core backbone dimensions (`hidden_size`, `num_layers`, `attention`, `data.atom_vocab`, `data.node_feature_choice`) must match the pretrained checkpoint you load. Use `tasks: diffusion` (with the matching `hidden_size` / `num_layers`) rather than the older `diffusion_pretrained` template when using newer adapter, FiLM, or LoRA keys.
:::

**Three rules of thumb:**
1. **Use a low learning rate** — start around `1e-5` to `2e-5` for full fine-tuning (or higher `trainer.lora_lr` / `tasks.adapter_lr` when training only new layers).
2. **Use a unique `data.dataset_name`** so you never reuse or overwrite a pretraining `.pt` cache.
3. **Validate frequently** — fine-tuning can overfit quickly on small datasets.

---

## Scenario 1: Domain Adaptation on a New Dataset

Adapt a general pretrained model to a narrower chemical space:

```yaml
# finetune_new_data.yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion
  - engine: lightning
  - logger: default
  - trainer: default
  - _self_

name: "finetune_on_new_data"
seed: 42

trainer:
  output_path: "training_outputs/finetuned_new_data"
  load_weights_from: "path/to/pretrained_model.ckpt"   # works for .ckpt and .pkl
  num_epochs: 50
  lr: 1e-5

data:
  ase_db_path: "data/my_domain.db"
  dataset_name: "my_domain_ft"
  atom_vocab: [H, C, N, O, F]
  batch_size: 64

tasks:
  # Must match the pretrained checkpoint's backbone
  hidden_size: 256
  num_layers: 9
```

---

## Scenario 2: Fine-Tune to Add Property Conditions (CFG-Ready)

Teach an unconditional model to generate molecules conditioned on properties. `trainer.load_weights_from` automatically expands the input projection when `condition_names` grows, leaving pretrained backbone weights intact.

| Parameter | Example | Description |
| :--- | :--- | :--- |
| `tasks.condition_names` | `["S1_exc", "T1_exc"]` | Property columns to condition on. |
| `tasks.context_mask_rate` | `0.1` | Probability of dropping conditions during training (`> 0` enables CFG at generation time). |
| `tasks.mask_value` | `[0, 0]` | Masked placeholder value per condition (same length as `condition_names`). |
| `tasks.normalize_condition` | `"maxmin"` | Scaling: `"maxmin"` (`[-1, 1]`), `"mad"`, `"value_N"` (default `value_10`), or `null`. |
| `tasks.adapter_conditions` | `["S1_exc"]` | Subset of `condition_names` routed through dedicated MLP adapters instead of raw concatenation. |
| `tasks.adapter_zero_init` | `true` | Zero-initialises adapter output projections so fine-tuning starts identically to the pretrained model. |
| `tasks.adapter_lr` | `1e-4` | Separate (higher) learning rate for adapter parameters while the backbone moves slowly. |
| `tasks.film_conditions` | `["T1_exc"]` | Optional subset of `condition_names` injected via FiLM scale/shift modulation. |

```yaml
# finetune_add_condition.yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion
  - engine: lightning
  - logger: default
  - trainer: default
  - _self_

name: "finetune_for_cfg"
seed: 42

trainer:
  output_path: "training_outputs/finetuned_cfg_model"
  load_weights_from: "path/to/pretrained_unconditional.ckpt"
  num_epochs: 50
  lr: 1e-5

data:
  ase_db_path: "data/my_conditional.db"
  dataset_name: "my_conditional_ft"
  atom_vocab: [H, C, N, O, F]
  batch_size: 64

tasks:
  hidden_size: 256
  num_layers: 9
  condition_names: ["S1_exc", "T1_exc"]
  adapter_conditions: ["S1_exc"]
  adapter_zero_init: true
  adapter_lr: 1e-4
  context_mask_rate: 0.1
  mask_value: [0, 0]
  normalize_condition: "value_10"
```

---

## Scenario 3: Parameter-Efficient LoRA Fine-Tuning

Instead of updating every weight in the backbone, attach low-rank **LoRA** adapters (`modules/layers/lora.py`) to EGCL linear layers — reducing memory and preventing catastrophic forgetting on small datasets:

```yaml
trainer:
  load_weights_from: "path/to/pretrained_model.ckpt"
  lr: 1e-5
  lora_lr: 1e-4        # Decoupled learning rate for LoRA parameters

tasks:
  use_lora: true
  lora_rank: 8
  lora_alpha: 16.0
  lora_dropout: 0.05
```

---

## Scenario 4: Fine-Tune for Scaffold Outpainting

Specialise a model to grow substituents from a shared molecular core by freezing the scaffold atoms during training:

:::{figure} ../asset/geom_target_gen.png
:alt: Direct outpainting vs fine-tuned adapted outpainting on a 3D molecular core
:class: mc-figure

Direct outpainting from a general pretrained model compared against scaffold-adapted fine-tuning (`tasks.reference_indices`), specialising substituent growth around a fixed 3D core.
:::

| Parameter | Example | Description |
| :--- | :--- | :--- |
| `tasks.reference_indices` | `[0, 1, 2, 3, 4, 5]` | 0-indexed atom positions defining the common scaffold across every training molecule. |
| `tasks.reference_freeze_mode` | `"all"` | Freeze both coordinates and atom features (`"all"`) or only atom features (`"features_only"`). |

:::{important}
**Align and number the scaffold first.** Every molecule in the training database must place the core scaffold at the exact same atom indices (e.g. `0..5`) and in a consistent 3D frame before training.
:::

```yaml
# finetune_outpainting.yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion
  - engine: lightning
  - logger: default
  - trainer: default
  - _self_

name: "finetune_for_outpainting"
seed: 42

trainer:
  output_path: "training_outputs/finetuned_outpainting"
  load_weights_from: "path/to/pretrained_model.ckpt"
  num_epochs: 25
  lr: 2e-5

data:
  ase_db_path: "data/my_aligned_scaffold.db"
  dataset_name: "my_scaffold_ft"
  atom_vocab: [H, C, N, O, F]
  batch_size: 64

tasks:
  hidden_size: 256
  num_layers: 9
  reference_indices: [0, 1, 2, 3, 4, 5]
  reference_freeze_mode: "all"
```

---

## Run Your Fine-Tuning Job

```bash
MolCraftDiff train finetune_add_condition.yaml
```

## Verify the Result

Confirm in the startup log that `trainer.load_weights_from` loaded the pretrained backbone before epoch 0 begins. Newly initialised keys are expected only for newly added condition projections, adapters, or LoRA weights — unexpected missing backbone keys indicate a config mismatch.

## Troubleshooting

- **`KeyError: Checkpoint missing both 'ema_model' and 'model'`:** You passed a Lightning `.ckpt` file to legacy `tasks.chkpt_path` — move it to `trainer.load_weights_from`.
- **Tensor-size mismatch:** Check `tasks.hidden_size`, `tasks.num_layers`, `data.atom_vocab`, and `data.node_feature_choice` against the pretrained checkpoint's saved config.
- **Sample quality degrades rapidly:** Lower `trainer.lr`, enable `tasks.adapter_zero_init: true` or LoRA (`tasks.use_lora: true`), and validate more frequently.
