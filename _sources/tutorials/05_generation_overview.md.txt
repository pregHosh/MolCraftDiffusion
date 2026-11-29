# Tutorial 5: Generation Overview

> **Prerequisites:** [Tutorial 1 — Training a Diffusion Model](01_training_diffusion.md) (or a fetched Model Zoo checkpoint from [Tutorial 11](11_zoo_and_multi_arch.md)) · **You'll learn:** unconditional sampling, shared `interference` controls, output formats (`.xyz`, `.sdf`, `.pdb`), and the map of all generation modes · **Next:** [Tutorial 6 — Structure-Guided Generation](06_structure_guided.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Generate 3D molecules, conformers, ligands, or transition states from a trained or Model Zoo checkpoint. |
| **You need** | A compatible checkpoint (`.ckpt` or `.pkl`), matching task config, and matching atom vocabulary. |
| **Main command** | `MolCraftDiff generate my_gen.yaml` |
| **Success looks like** | `interference.output_path` contains the generated structures plus `config.yaml` and `effective_config.yaml`. |

All sampling in MolCraftDiffusion runs through one command: `MolCraftDiff generate <config.yaml> [overrides...]`.

- The **default `GenerativeFactory`** handles unconditional sampling (this tutorial), **structure-guided generation** ([Tutorial 6](06_structure_guided.md): inpainting, outpainting, SILVR), **property-directed generation** ([Tutorial 7](07_property_directed.md): CFG, Gradient Guidance, hybrid CFG+GG), and **6 hybrid structural+property modes** (`inpaint_{cfg,gg,cfggg}`, `outpaint_{cfg,gg,cfggg}`).
- **Domain-specific sibling generators** plug into the exact same CLI by swapping `interference:` (e.g. `gen_pocket`, `gen_conformer`, `gen_ts`, `gen_elucidation`, `gen_bandpass_cfg`, `shepherd2_*`) — summarized at the bottom of this page and demonstrated in [Tutorial 11](11_zoo_and_multi_arch.md).

---

## Unconditional Generation

Unconditional generation samples freely from the learned chemical distribution without steering constraints.

:::{figure} ../asset/figures/diffusion_denoising_flow.png
:alt: Reverse denoising and flow-matching sampling trajectory
:class: mc-figure

Reverse sampling transforms a Gaussian prior ($t = 1.0$) into a clean 3D molecule ($t = 0.0$). Switch solvers with `interference.sampling_mode` (`ddpm`/`ddim` for diffusion, `euler`/`heun` for flow matching).
:::

### Example Configurations

Save a YAML in any working directory — bundled defaults resolve automatically. Choose the tab matching your model family:

::::{tab-set}

:::{tab-item} Unconditional 3D (EDM / FM)
```yaml
# my_gen.yaml
defaults:
  - tasks: diffusion
  - interference: gen_unconditional
  - _self_

name: "my_unconditional_run"
chkpt_directory: "path/to/checkpoint.ckpt"   # Lightning .ckpt, legacy .pkl, or directory
atom_vocab: [H, B, C, N, O, F, Al, Si, P, S, Cl, As, Se, Br, I, Hg, Bi]
seed: 42

interference:
  num_generate: 100
  batch_size: 16
  mol_size: [0, 0]            # [0, 0] = draw per-molecule sizes from checkpoint node_dist_model
  sampling_mode: "ddpm"       # "ddpm" / "ddim" (DDPM) or "euler" / "heun" (Flow Matching)
  output_path: "generated_mol"
```
:::

:::{tab-item} Bond-Explicit (`graph3d` → `.sdf`)
```yaml
# my_graph3d_gen.yaml
defaults:
  - tasks: diffusion_flowmol_graph3d         # or: diffusion_midi / diffusion_jodo / diffusion_morph
  - interference: gen_unconditional
  - _self_

name: "my_flowmol3_run"
chkpt_directory: "path/to/flowmol3.ckpt"
seed: 42

interference:
  num_generate: 100
  batch_size: 16
  sdf_per_molecule: true      # REQUIRED to write molecule_XXXX.sdf with explicit bonds & charges
  output_path: "generated_flowmol3"
```
:::

::::

Launch generation:

```bash
MolCraftDiff generate my_gen.yaml
```

Override any parameter inline without editing the file:

```bash
MolCraftDiff generate my_gen.yaml interference.num_generate=200 seed=123
```

---

## Shared Generation Controls

### Top-Level Keys (Siblings of `defaults:`)

| Key | Description |
| :--- | :--- |
| `chkpt_directory` | Path to a Lightning `.ckpt`, legacy `.pkl`, or directory containing a checkpoint. |
| `base_chkpt_path` | Required only when `chkpt_directory` is a LoRA-only delta checkpoint (e.g. RL `prior_mode: lora`). |
| `atom_vocab` | Element vocabulary matching the checkpoint. |
| `seed` | Authoritative random seed for the run (note: `GenerativeFactory` ignores `interference.seed` and warns if they differ). |
| `diffusion_steps` | *(Optional)* Overrides the checkpoint's step count (`T` / `fm_num_timesteps`). **Omit this key** if you want to preserve the checkpoint's trained/published step count. |

### `interference:` Keys

| Key | Description |
| :--- | :--- |
| `num_generate` | Total number of molecules to generate. |
| `batch_size` | Number of molecules generated per batch. |
| `mol_size` | List of ints controlling atom count: `[N]` fixes size to `N`; **`[0, 0]` samples a different size per molecule** from the checkpoint's `node_dist_model`; `[min, max]` draws **one Gaussian size per batch** and repeats it across that batch. Values are clamped to `max_mol_size`. |
| `max_mol_size` | Upper bound on generated atom count. |
| `sampling_mode` | `"ddpm"` or `"ddim"` for diffusion models; `"euler"` or `"heun"` (with optional `fm_heun_last_euler`) for flow-matching models (`diffusion_fm_*`). |
| `output_path` | Output directory (also receives `config.yaml` and `effective_config.yaml`). |
| `n_frames` | Number of trajectory frames to save for visualisation (`0` = disabled). |
| `sdf_per_molecule` | Set `true` to write `molecule_XXXX.sdf` alongside `.xyz` for bond-generating models (`midi`, `jodo`, `flowmol_graph3d`, `syncogen`, `morph`) — otherwise bond orders are not saved unless `tasks.sdf_output_path` is set. |
| `model_attrs` | Mapping `{attr: value}` applied to existing sampling attributes on `task.model` at generation time (works on any checkpoint format). |
| `save_xyzrender_figures` | Optionally render quick 2D/3D preview images alongside outputs. |

### Output Formats by Model Family

The generator automatically writes format-appropriate sidecars whenever a task provides them:

- **`.xyz`** — Always written for 3D molecular coordinates.
- **`.sdf`** — Written for bond-explicit `graph3d` / route-based models when `interference.sdf_per_molecule: true` or `tasks.sdf_output_path` is set.
- **`.pdb`** — Automatically written for flexible-pocket outputs (`apo2mol`).

---

## Map of All Generation Modes (`interference:`)

Beyond `gen_unconditional`, MolCraftDiffusion bundles specialised `interference:` presets for every supported domain:

| Workflow | Bundled `interference:` preset(s) | Where to learn more |
| :--- | :--- | :--- |
| Unconditional 3D / Bond-Explicit | `gen_unconditional` | This tutorial & [Tutorial 11](11_zoo_and_multi_arch.md) |
| Structure-Guided (Inpaint / Outpaint / SILVR) | `gen_inpaint`, `gen_outpaint`, `gen_outpaintft`, `gen_silvr` | [Tutorial 6](06_structure_guided.md) |
| Property-Directed (Conditional / CFG / GG / Hybrid / Bandpass) | `gen_conditional`, `gen_cfg`, `gen_gg`, `gen_cfggg`, `gen_bandpass_cfg` | [Tutorial 7](07_property_directed.md) |
| GCDM Property Optimisation (SDEdit) | `gen_gcdm_optimize` | `examples/gcdm_optimize.yaml` |
| Pocket / Structure-Based Drug Design | `gen_pocket`, `gen_diffsbdd_pocket`, `gen_diffsbdd_inpaint`, `gen_pmdm_pocket`, `gen_kgdiff_pocket`, `gen_ipdiff_pocket`, `gen_apo2mol_pocket`, `gen_diffpharma_pocket`, `gen_diffint_pocket`, `gen_enscond_pocket`, `gen_diffdec_scaffold` | [Tutorial 11](11_zoo_and_multi_arch.md) & [Architectures](../architectures.md) |
| Ligand-Based Shape & Pharmacophore | `gen_diffsmol_shape`, `shepherd2_*`, `pharm_*` | [Tutorial 11](11_zoo_and_multi_arch.md) |
| Conformers & 1D→3D NExT-Mol | `gen_conformer`, `gen_nextmol_denovo` | [Tutorial 11](11_zoo_and_multi_arch.md) |
| Transition States | `gen_ts`, `gen_reactot_ts`, `gen_oareactdiff_ts`, `gen_goflow_ts` | [Tutorial 11](11_zoo_and_multi_arch.md) |
| Spectra Elucidation | `gen_elucidation` | [Tutorial 11](11_zoo_and_multi_arch.md) |

---

## Verify the Result

Confirm that `interference.output_path` contains the expected structures plus `effective_config.yaml`, then run a quick quality check:

```bash
MolCraftDiff analyze metrics generated_mol/ --metrics core
```

## Troubleshooting

- **Task-type mismatch:** Confirm `tasks:` in your generation config matches the task the checkpoint was trained with.
- **Wrong or invalid elements:** `atom_vocab` must match the checkpoint's training vocabulary in exact order.
- **Bond orders missing for MiDi / FlowMol3 / JODO / Morph:** Enable `interference.sdf_per_molecule: true` (or `tasks.sdf_output_path`).
- **Unexpected step count:** Remove root `diffusion_steps` from your YAML to inherit the checkpoint's trained step count.
