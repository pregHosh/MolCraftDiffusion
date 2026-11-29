# Tutorial 8: Prediction & Evaluation Modes

> **Prerequisites:** [Tutorial 2 — Training a Property Predictor](02_training_regressor.md) · **You'll learn:** predicting properties for unlabelled 3D molecules (`predict`) and benchmarking accuracy against ground truth (`eval-predict`) · **Next:** [Tutorial 9 — Analyse](09_analyze.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Run inference on new 3D structures (`predict`) or benchmark accuracy against a labelled set (`eval-predict`). |
| **You need** | A regressor or guidance checkpoint (`.ckpt` or `.pkl`), plus input `.xyz` structures or a labelled dataset. |
| **Main command** | `MolCraftDiff predict my_prediction.yaml` or `MolCraftDiff eval-predict my_evaluation.yaml` |
| **Success looks like** | `predictions.csv` plus distribution plots (`predict`) or correlation/distribution plots (`eval-predict`). |

MolCraftDiffusion provides two inference commands:

1. **`MolCraftDiff predict`** — Unlabelled inference for scalar property regressors and guidance models over a directory of `.xyz` structures.
2. **`MolCraftDiff eval-predict`** — Labelled benchmarking of a regressor or guidance model against ground truth from an ASE `.db` or CSV + XYZ.

---

## Part 1: Prediction Mode (`predict`)

Create `my_prediction.yaml` in any working directory:

```yaml
# @package _global_
defaults:
  - tasks: guidance            # or: tasks: regression / regression_esen / regression_equiformer / regression_mol3d
  - interference: prediction
  - _self_

name: "screening_run"

# Path to a Lightning .ckpt or legacy .pkl checkpoint file
chkpt_directory: "trained_models/my_regressor.ckpt"

# Directory containing input .xyz files
xyz_directory: "test_xyz_pred/"
output_directory: "test_output/my_predictions"

# Must match the checkpoint's training config
atom_vocab: [H, B, C, N, O, F, Al, Si, P, S, Cl, As, Se, Br, I, Hg, Bi]
node_feature: null             # e.g. null, "geometric_fast", "atom_topological"
max_atoms: 100
```

Run inference:

```bash
MolCraftDiff predict my_prediction.yaml
```

Outputs in `output_directory`:
- **`predictions.csv`** — `xyz_path` plus one column per predicted property.
- **`*_hist.png`**, **`*_kde.png`**, and **`kde_all.png`** — Distribution plots of predicted values.

---

## Part 2: Evaluation Mode (`eval-predict`)

Use `eval-predict` to benchmark a regressor or guidance model against known ground-truth labels. It accepts either **ASE `.db`** (`data.ase_db_path`, recommended) or **CSV + XYZ** (`data.filename` + `data.xyz_dir`).

```yaml
# @package _global_
defaults:
  - data: mol_dataset
  - tasks: regression          # or: tasks: guidance / regression_esen
  - trainer: default
  - hydra: default
  - _self_

name: "benchmark_run"
output_directory: "output_pred/benchmark"
seed: 9

data:
  root: "data/processed/"
  ase_db_path: "data/test_set.db"     # Recommended: use ase_db_path for .db inputs
  # Alternatively, for CSV+XYZ omit ase_db_path and set:
  # filename: "data/test_set.csv"
  # xyz_dir: "data/test_xyz/"
  dataset_name: "test_set_benchmark"
  max_atom: 100
  data_type: pyg
  train_ratio: 0.0                    # Treat the entire dataset as the evaluation split
  batch_size: 1

tasks:
  chkpt_path: "trained_models/my_regressor.ckpt"
  task_learn: ["gap", "homo", "lumo"]
```

:::{important}
**Using an ASE `.db` with `eval-predict`:** Always pass the database via **`data.ase_db_path`**, NOT `data.filename`. Passing a `.db` path to `data.filename` without setting `data.ase_db_path` attempts to parse it as a CSV and fails.
:::

Run evaluation:

```bash
MolCraftDiff eval-predict my_evaluation.yaml
```

Outputs written to `output_directory`:
- **`predictions.csv`** — Three columns: `filename`, `y_true`, and `y_pred` (with list-encoded values for multi-target runs).
- **`*_correlation.png`** — True vs. predicted scatter plots with error metrics.
- **`*_kde.png`**, **`*_hist.png`**, and **`kde_all.png`** — Target property distribution plots (ground-truth summary stats are also printed to the console).

---

## Summary of Differences

| Feature | Prediction Mode (`predict`) | Evaluation Mode (`eval-predict`) |
| :--- | :--- | :--- |
| **Inputs** | XYZ folder (`xyz_directory`) | ASE `.db` (`data.ase_db_path`) or CSV + XYZ (`data.filename` + `data.xyz_dir`) |
| **Ground Truth** | Not required | Required |
| **Outputs** | `predictions.csv` & distribution plots | `predictions.csv` (`filename, y_true, y_pred`), correlation & distribution plots |
| **Checkpoint Key** | `chkpt_directory` | `tasks.chkpt_path` |
| **Max-Atoms Key** | `max_atoms` | `data.max_atom` |

## Verify the Result

Inspect `predictions.csv` to verify row counts match your input structures. For `eval-predict`, inspect `*_correlation.png` and verify `y_true` and `y_pred` have matching vector lengths.

## Troubleshooting

- **Molecules skipped:** Structures exceeding `max_atoms` (`predict`) / `data.max_atom` (`eval-predict`) or containing elements outside `atom_vocab` are filtered out.
- **Checkpoint load error:** Check that `tasks:`, `atom_vocab`, and `node_feature` match the checkpoint's training settings.
- **CSV parser error on `.db` in `eval-predict`:** Set `data.ase_db_path` instead of `data.filename`.
