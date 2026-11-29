# Tutorial 11: Model Zoo & Multi-Architecture Workflows

> **Prerequisites:** [Installation](../installation.md) · **You'll learn:** downloading public MIT checkpoints from Hugging Face, using `MolCraftDiff zoo`, and switching cleanly across bond-explicit `graph3d`, SBDD, ligand/metal, conformer, transition-state, and spectra architectures · **Next:** [Model Architectures](../architectures.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Run any 3D generative architecture in MolCraftDiffusion using one unified Hydra CLI. |
| **You need** | An installed `MolCraftDiff` CLI (and optional extras such as `[sbdd]` or `[analyze]` for domain evaluation). |
| **Main commands** | `huggingface-cli download pregH/MolecularDiffusion ...` · `MolCraftDiff zoo list` · `MolCraftDiff generate ...` |
| **Success looks like** | Pretrained weights downloaded locally and valid 3D outputs generated + evaluated in one workflow. |

Because every architecture in MolCraftDiffusion shares the same Hydra engine and CLI, switching between entirely different computational chemistry domains requires only swapping the config.

:::{note}
**Public Weights vs. Model Zoo:** MIT-licensed checkpoints for **EDM** (QM9, GEOM-Drugs, FORMED `S1`/`T1` & `SFEnergyScore`, IFLP outpainting), **TABASCO**, **ADiT**, **ShEPhERD**, and **EGCL Guidance/Regressors** are **publicly available today with zero token** on [Hugging Face (`pregH/MolecularDiffusion`)](https://huggingface.co/pregH/MolecularDiffusion). The expanded multi-architecture `MolCraftDiff zoo` bundle will open publicly alongside our upcoming benchmark publication.
:::

:::{figure} ../asset/figures/multi_arch_zoo_gallery.png
:alt: Multi-architecture 3D outputs across MolCraftDiffusion domains
:class: mc-figure

Real 3D outputs across MolCraftDiffusion domains: protein-pocket SBDD ligands, 3D conformer ensembles, reaction transition states, and transition-metal complexes.
:::

---

## Part 1: Public MIT Weights (Available Today — Zero Token)

```bash
# Download GEOM-Drugs EDM (unconditional / inpaint / outpaint / SILVR)
huggingface-cli download pregH/MolecularDiffusion \
    --include "models/EDM_geom/*" --local-dir ./pretrained_hf

# Generate 3D molecules and run structural validity checks
MolCraftDiff generate docs/cfg_examples/gen_unconditional.yaml \
    chkpt_directory=./pretrained_hf/models/EDM_geom \
    interference.num_generate=20 \
    interference.output_path=edm_out

MolCraftDiff analyze metrics edm_out/
```

Try this workflow interactively with zero local setup in Google Colab:
- [01 — 3D Molecular Generation Quickstart (Colab)](https://colab.research.google.com/github/pregHosh/MolCraftDiffusion/blob/main/notebooks/01_quickstart_3d_generation.ipynb)
- [02 — Controlled Design: CFG & Inpainting (Colab)](https://colab.research.google.com/github/pregHosh/MolCraftDiffusion/blob/main/notebooks/02_controlled_design_cfg_inpaint.ipynb)

---

## Part 2: Model Zoo Essentials (`MolCraftDiff zoo`)

When using the Model Zoo CLI (with access to the zoo registry or local cached bundles), checkpoints, datasets, and runnable `examples/*.yaml` configs resolve **by name** with SHA-256 verification:

```bash
# 1. Inspect available models, datasets, and local cache status
MolCraftDiff zoo list
MolCraftDiff zoo status

# 2. Fetch weights + sample data for a specific model (SHA-256 verified)
MolCraftDiff zoo fetch --model kgdiff

# 3. List or copy bundled runnable configs out of the installed package
MolCraftDiff zoo config
MolCraftDiff zoo config kgdiff_generate.yaml ./my_kgdiff.yaml

# 4. Run directly (bundled examples resolve from any working directory)
MolCraftDiff generate examples/kgdiff_generate.yaml \
    interference.num_generate=20 interference.output_path=kgdiff_out
```

Set `MOLCRAFT_ASSETS=/path/to/shared/zoo` on multi-user workstations or HPC clusters to share a single verified cache. See [Model Zoo Reference](../model_zoo/index.md) for full details and custom asset registration.

---

## Part 3: Domain-by-Domain Recipes (Open-License Architectures)

Select the workflow matching your chemistry domain:

::::{tab-set}

:::{tab-item} Bond-Explicit (`graph3d`)
Generate 3D coordinates **together with explicit 5-class bond orders and formal charges** (`.sdf` output) using `MiDi`, `FlowMol3`, `JODO`, or `Morph`:

```bash
MolCraftDiff generate examples/flowmol3_generate.yaml \
    interference.num_generate=50 \
    interference.sdf_per_molecule=true \
    interference.output_path=flowmol3_out
```

Always keep `interference.sdf_per_molecule: true` (or `tasks.sdf_output_path`) so explicit bond orders and formal charges are saved as `.sdf` rather than dropped to plain `.xyz`.
:::

:::{tab-item} SBDD & ShEPhERD 2
Generate 3D ligands conditioned on a protein pocket (`.pdb`) with `DiffSBDD`, `KGDiff`, `IPDiff`, `DiffDec`, `DiffInt`, `DiffPharma`, or `EnsCond`, or condition on 3D shape/ESP/pharmacophores with `ShEPhERD` and `ShEPhERD 2`:

```bash
# Pocket-conditioned SBDD
MolCraftDiff generate examples/diffsbdd_generate.yaml \
    interference.num_generate=20 \
    interference.output_path=sbdd_out

# Score generated pocket poses with PoseBusters + Vina
MolCraftDiff analyze metrics sbdd_out/ --metrics sbdd --receptor pocket.pdb
```

See [Tutorial 9 — Analysis & Evaluation](09_analyze.md) for AutoDock Vina docking, PoseBusters scoring, and docking bias audits.
:::

:::{tab-item} Conformers & Transition States
Sample 3D conformer ensembles from 2D graphs (`LoQI`, `ET-Flow`) or locate 3D reaction transition states from reactant + product pairs (`React-OT`, `OA-ReactDiff`, `GoFlow`):

```bash
# 3D conformer generation
MolCraftDiff generate examples/etflow_generate.yaml \
    interference.output_path=conformers_out

# 3D reaction transition-state generation
MolCraftDiff generate examples/reactot_generate.yaml \
    interference.output_path=ts_out
```

Evaluate generated conformer ensembles against reference geometries with `MolCraftDiff analyze metrics conformers_out/ --metrics conformer` ([Tutorial 9](09_analyze.md)).
:::

:::{tab-item} Spectra & Metal Complexes
Elucidate 3D structures from IR/Raman/UV-Vis or NMR spectra (`DiffSpectra`, `ChefNMR`), or redesign ligands around transition-metal centers (`LigandDiff`, `multi-LigandDiff`):

```bash
# Spectra-to-3D elucidation
MolCraftDiff generate examples/chefnmr_generate.yaml \
    interference.output_path=chefnmr_out

# Transition-metal ligand generation
MolCraftDiff generate examples/ligandiff_generate.yaml \
    interference.output_path=ligandiff_out
```
:::

::::

---

## Part 4: Inspecting & Customising Any Bundled Config

Every bundled example is a standard Hydra YAML built on `src/MolecularDiffusion/configs/`. To inspect or adapt one for your own dataset or checkpoint:

1. Copy it locally: `MolCraftDiff zoo config <name>.yaml .`
2. Override any nested Hydra key on the command line (e.g. `interference.num_generate=100`, `interference.batch_size=8`, `seed=123`).
3. Verify the exact resolved settings in `<output_path>/effective_config.yaml` after every run.

## Verify the Result

Run `MolCraftDiff analyze metrics <output_path>/ --metrics core` (or `--metrics sbdd` / `--metrics conformer`) to validate your generated 3D structures.
