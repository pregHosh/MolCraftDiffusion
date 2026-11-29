# Tutorials

Step-by-step walkthroughs covering every stage of MolCraftDiffusion — from preparing 3D datasets and training models to controlled generation, automated evaluation, and multi-architecture Model Zoo workflows.

## Choose Your Starting Track

::::{grid} 1 3 3 3
:gutter: 3

:::{grid-item-card} Fastest Start: Model Zoo
:link: 11_zoo_and_multi_arch
:link-type: doc
:class-card: mc-domain-card

Generate 3D molecules, pocket ligands, conformers, or transition states immediately with pretrained weights — zero training required.
+++
{bdg-primary}`Tutorial 11`
:::

:::{grid-item-card} Core Training → Eval Path
:link: 00_data_preparation
:link-type: doc
:class-card: mc-domain-card

Prepare an ASE `.db` (`pointcloud`, `pyg`, or `graph3d`), train a 3D model, sample molecules, and evaluate them.
+++
{bdg-info}`00` → {bdg-info}`01` → {bdg-info}`05` → {bdg-info}`09`
:::

:::{grid-item-card} Controlled Molecular Design
:link: 06_structure_guided
:link-type: doc
:class-card: mc-domain-card

Steer generation toward target scaffolds (Inpaint / Outpaint / SILVR), target properties (CFG / GG / Bandpass), and parameter sweeps.
+++
{bdg-success}`06` · {bdg-success}`07` · {bdg-success}`10`
:::
::::

---

## Complete Learning Path (00 → 11)

### Data, Training & Adaptation

| # | Tutorial | What you will learn |
| :---: | :--- | :--- |
| **00** | [Data Preparation & Management](00_data_preparation.md) | Compile `.xyz`/`.npy` into ASE `.db`, import `graph3d` explicit-bond datasets, augment, and wire `pointcloud`/`pyg`/`graph3d` DataModules. |
| **01** | [Training a Diffusion & Generative Model](01_training_diffusion.md) | Override-only Hydra workflow, `engine: lightning` vs `engine: original`, EMA, and swapping among 35+ architectures. |
| **02** | [Training a Property Predictor](02_training_regressor.md) | Train scalar/multi-task 3D regressors (`regression`, `regression_esen`, `regression_equiformer`, `regression_mol3d`) and self-supervised `ssl3d_*` encoders. |
| **03** | [Training a Guidance Model](03_training_guidance.md) | Train time-aware property predictors (`guidance`, `guidance_esen`) on noisy geometries for Gradient Guidance. |
| **04** | [Fine-Tuning & Adaptation](04_finetuning.md) | Warm-start with `trainer.load_weights_from`, add conditioning, enable LoRA adapters, and fine-tune for scaffold outpainting. |

### Generation & Steering

| # | Tutorial | What you will learn |
| :---: | :--- | :--- |
| **05** | [Generation Overview](05_generation_overview.md) | Unconditional sampling, DDPM/DDIM/Euler/Heun solvers, `.xyz`/`.sdf`/`.pdb` outputs, and the map of all `interference:` presets. |
| **06** | [Structure-Guided Generation](06_structure_guided.md) | Scaffold inpainting, fragment outpainting (`gen_outpaint` / `gen_outpaintft`), and SILVR soft reference steering. |
| **07** | [Property-Directed Generation](07_property_directed.md) | Classifier-Free Guidance (CFG), Gradient Guidance (GG), hybrid CFG+GG, and Bandpass CFG. |

### Evaluation, Sweeps & Multi-Architecture Workflows

| # | Tutorial | What you will learn |
| :---: | :--- | :--- |
| **08** | [Prediction & Evaluation Modes](08_eval_predict.md) | Batch property inference (`predict`) and ground-truth benchmarking (`eval-predict`) with parity plots. |
| **09** | [Analysis & Evaluation Suite](09_analyze.md) | `optimize` (xTB), `metrics` (validity / PoseBusters / conformer / SBDD), `dock` (Vina), `bias`, `xyz2mol`, `xtb-electronic`, and `featurize`. |
| **10** | [Generation Parameter Sweeps](10_generation_sweeps.md) | Automated grid and Bayesian sweeps over guidance weights and sampling settings with resumable metric collection. |
| **11** | [Model Zoo & Multi-Architecture Workflows](11_zoo_and_multi_arch.md) | Run pretrained `graph3d`, SBDD, ShEPhERD 2, conformer, transition-state, spectra, and synthesizable generators in one CLI. |

```{toctree}
:maxdepth: 1
:hidden:

00_data_preparation
01_training_diffusion
02_training_regressor
03_training_guidance
04_finetuning
05_generation_overview
06_structure_guided
07_property_directed
08_eval_predict
09_analyze
10_generation_sweeps
11_zoo_and_multi_arch
```
