# Tutorial 11: Model Zoo & Multi-Architecture Workflows

> **Prerequisites:** [Installation](../installation.md) · **You'll learn:** fetching pretrained weights and reference datasets with `MolCraftDiff zoo`, running bundled `examples/*.yaml` configs, and switching cleanly across bond-explicit `graph3d`, SBDD, ligand/metal, conformer, transition-state, spectra, and synthesizable architectures · **Next:** [Model Architectures](../architectures.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Run any pretrained 3D generative architecture in MolCraftDiffusion without writing a config from scratch. |
| **You need** | An installed `MolCraftDiff` CLI (and optional extras such as `[sbdd]` or `[analyze]` for domain evaluation). |
| **Main commands** | `MolCraftDiff zoo list` · `MolCraftDiff zoo fetch --model <name>` · `MolCraftDiff generate examples/<name>.yaml` |
| **Success looks like** | Pretrained weights cached under `$MOLCRAFT_ASSETS` (default `~/.cache/molcraft/zoo`) and valid 3D outputs generated in one command. |

MolCraftDiffusion's **Model Zoo** resolves checkpoints, reference datasets, and runnable `examples/*.yaml` configs **by name**, verified by SHA-256 on every download. Because every model shares the same Hydra engine and CLI, switching between entirely different computational chemistry domains requires only swapping the config.

:::{figure} ../asset/figures/multi_arch_zoo_gallery.png
:alt: Multi-architecture 3D outputs across MolCraftDiffusion domains
:class: mc-figure

Real 3D outputs across MolCraftDiffusion's Model Zoo domains: protein-pocket SBDD ligands, 3D conformer ensembles, reaction transition states, and transition-metal complexes.
:::

---

## Part 1: Model Zoo Essentials (`MolCraftDiff zoo`)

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

## Part 2: Domain-by-Domain Recipes

Select the workflow matching your chemistry domain:

::::{tab-set}

:::{tab-item} Bond-Explicit (`graph3d`)
Generate 3D coordinates **together with explicit 5-class bond orders and formal charges** (`.sdf` output) using `MiDi`, `FlowMol3`, `JODO`, or `Morph`:

```bash
MolCraftDiff zoo fetch --model flowmol3
MolCraftDiff generate examples/flowmol3_generate.yaml \
    interference.num_generate=50 \
    interference.sdf_per_molecule=true \
    interference.output_path=flowmol3_out
```

Always keep `interference.sdf_per_molecule: true` (or `tasks.sdf_output_path`) so explicit bond orders and formal charges are saved as `.sdf` rather than dropped to plain `.xyz`.
:::

:::{tab-item} SBDD & ShEPhERD 2
Generate 3D ligands conditioned on a protein pocket (`.pdb`) with `DiffSBDD`, `PMDM`, `KGDiff`, `IPDiff`, `Apo2Mol`, `DiffDec`, `DiffInt`, `DiffPharma`, or `EnsCond`, or condition on 3D shape/ESP/pharmacophores with `ShEPhERD 2` and `DiffSMol`:

```bash
# Pocket-conditioned SBDD
MolCraftDiff zoo fetch --model diffsbdd
MolCraftDiff generate examples/diffsbdd_generate.yaml \
    interference.num_generate=20 \
    interference.output_path=sbdd_out

# Score generated pocket poses with PoseBusters + Vina
MolCraftDiff analyze metrics sbdd_out/ --metrics sbdd --receptor pocket.pdb
```

See [Tutorial 9 — Analysis & Evaluation](09_analyze.md) for AutoDock Vina docking, PoseBusters scoring, and docking bias audits.
:::

:::{tab-item} Conformers & Transition States
Sample 3D conformer ensembles from 2D graphs (`LoQI`, `DiTMC`, `ET-Flow`) or locate 3D reaction transition states from reactant + product pairs (`React-OT`, `OA-ReactDiff`, `GoFlow`):

```bash
# 3D conformer generation
MolCraftDiff zoo fetch --model etflow
MolCraftDiff generate examples/etflow_generate.yaml \
    interference.output_path=conformers_out

# 3D reaction transition-state generation
MolCraftDiff zoo fetch --model reactot
MolCraftDiff generate examples/reactot_generate.yaml \
    interference.output_path=ts_out
```

Evaluate generated conformer ensembles against reference geometries with `MolCraftDiff analyze metrics conformers_out/ --metrics conformer` ([Tutorial 9](09_analyze.md)).
:::

:::{tab-item} Spectra, Synthesis & Metals
Elucidate 3D structures from NMR/IR/Raman spectra (`ChefNMR`, `DiffSpectra`), assemble synthesizable 3D routes (`SynCoGen`), or generate transition-metal complexes (`LigandDiff`, `multi-LigandDiff`):

```bash
# Synthesizable 3D generation
MolCraftDiff zoo fetch --model syncogen
MolCraftDiff generate examples/syncogen_generate.yaml \
    interference.num_generate=30 \
    interference.output_path=syncogen_out

# NMR/IR spectra-to-3D elucidation
MolCraftDiff zoo fetch --model chefnmr
MolCraftDiff generate examples/chefnmr_generate.yaml \
    interference.output_path=chefnmr_out
```
:::

::::

---

## Part 3: Inspecting & Customising Any Bundled Config

Every bundled example is a standard Hydra YAML built on `src/MolecularDiffusion/configs/`. To inspect or adapt one for your own dataset or checkpoint:

1. Copy it locally: `MolCraftDiff zoo config <name>.yaml .`
2. Override any nested Hydra key on the command line (e.g. `interference.num_generate=100`, `interference.batch_size=8`, `seed=123`).
3. Verify the exact resolved settings in `<output_path>/effective_config.yaml` after every run.

## Verify the Result

Run `MolCraftDiff zoo status` to confirm your cached weights pass SHA-256 verification, and run `MolCraftDiff analyze metrics <output_path>/ --metrics core` (or `--metrics sbdd` / `--metrics conformer`) to validate your generated 3D structures.
