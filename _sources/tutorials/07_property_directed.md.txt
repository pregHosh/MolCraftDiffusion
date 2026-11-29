# Tutorial 7: Property-Directed Generation

> **Prerequisites:** [Tutorial 5 — Generation Overview](05_generation_overview.md) (plus a guidance model from [Tutorial 3](03_training_guidance.md) for GG) · **You'll learn:** Classifier-Free Guidance (CFG), Gradient Guidance (GG), hybrid CFG+GG, and zero-retraining Bandpass CFG · **Next:** [Tutorial 8 — Predict & Evaluate](08_eval_predict.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Bias generated 3D molecules towards specified scalar or multi-property targets. |
| **You need** | A condition-aware base checkpoint (for CFG) and/or a schedule-compatible guidance checkpoint (for GG). |
| **Main command** | `MolCraftDiff generate my_cfg.yaml` (or GG / hybrid / Bandpass CFG config) |
| **Success looks like** | Generated structures shift towards target property values while maintaining high structural validity. |

This tutorial covers four property-directed generation methods available through `MolCraftDiff generate`:

:::{figure} ../asset/figures/property_guidance_landscape.png
:alt: Property-directed generation landscape under CFG, Gradient Guidance, and Bandpass CFG
:class: mc-figure

Property-directed steering shifts generated 3D molecules from the unguided prior into a target window or linear polytope ($Ay \le b$) using Classifier-Free Guidance (CFG), Gradient Guidance ($\nabla f(y)$), and Bandpass CFG physical-strain gating.
:::

1. **Classifier-Free Guidance (CFG)** — amplifies learned conditional distributions (including negative prompting and scheduled scales).
2. **Gradient Guidance (GG)** — steers sampling using gradients from an external time-aware guidance model ([Tutorial 3](03_training_guidance.md)).
3. **Hybrid CFG + GG** — combines both signals simultaneously (`guidance_ver: "cfg_gg"`).
4. **Zero-Retraining Bandpass CFG (`gen_bandpass_cfg`)** — strided DDPM + late-step unguided denoising + physical strain gating + Early-Accept Best-of-$K$ for frozen CFG checkpoints.

:::{warning}
**Guidance models must match the base diffusion model.** For Gradient Guidance (GG) and hybrid CFG+GG, the guidance checkpoint must share the **same `diffusion_steps`, polynomial noise schedule (`nu_arr`), and `norm_values`** as the base generator. A schedule mismatch feeds out-of-distribution noise levels into the guidance head and yields erratic gradients.
:::

---

## 1. Classifier-Free Guidance (CFG)

CFG runs two denoiser passes per step — conditional and unconditional (or negative-prompted) — and extrapolates along their difference. It requires a base model trained with `tasks.condition_names` and `tasks.context_mask_rate > 0` ([Tutorial 1](01_training_diffusion.md) / [Tutorial 4](04_finetuning.md)).

*(For plain conditional sampling without CFG amplification, use `interference: gen_conditional` or set `task_type: conditional`.)*

### Key Parameters

| Parameter | Where | Description |
| :--- | :--- | :--- |
| `task_type` | `interference` | `cfg` (set automatically by `gen_cfg`). |
| `property_names` | `interference` | Property names matching the checkpoint's `condition_names`. |
| `target_values` | `interference` | Positive target values corresponding to `property_names`. |
| `negative_target_values` | `interference` | *(Optional)* Negative prompt values to steer *away* from. Must be at the `interference` top level (not inside `condition_configs`). |
| `cfg_scale` | `condition_configs` | Guidance strength; higher pushes harder towards `target_values`. |
| `cfg_scale_schedule` | `condition_configs` | *(Optional, PyG DDPM/FM)* `"linear"` or `"cosine"` schedule over denoising time. |
| `extra_sum_projection` | `condition_configs` | *(Optional, PyG DDPM)* `{extra_index, target}` to enforce an exact total formal-charge sum. |

### Example `my_cfg.yaml`

```yaml
defaults:
  - tasks: diffusion
  - interference: gen_cfg
  - _self_

name: "my_cfg_run"
chkpt_directory: "models/edm_formed_s1t1/"
atom_vocab: [H, B, C, N, O, F, Al, Si, P, S, Cl, As, Se, Br, I, Hg, Bi]
seed: 9

interference:
  num_generate: 100
  target_values: [3.0, 1.5]
  negative_target_values: [1.0, 3.0]   # push away from S1=1.0, T1=3.0
  property_names: ["S1_exc", "T1_exc"]
  output_path: "generated_cfg"
  condition_configs:
    cfg_scale: 1.5
```

```bash
MolCraftDiff generate my_cfg.yaml
```

---

## 2. Gradient Guidance (GG)

Gradient Guidance uses a time-aware guidance model ([Tutorial 3](03_training_guidance.md)) to backpropagate a scalar objective gradient into the noisy molecular state at each reverse step.

### Key Parameters

| Parameter | Where | Description |
| :--- | :--- | :--- |
| `task_type` | `interference` | `gradient_guidance`, `gg`, or `cfggg` (all share the GG dispatcher). |
| `target_function` | `condition_configs` | Hydra-instantiated callable scoring/guidance object (e.g. packaged `MolecularDiffusion.runmodes.gradient_guidance.sf_energy_score.SFEnergyScore`). |
| `guidance_ver` | `condition_configs` | `2` for pure GG, `"cfg"` for CFG-only, or **`"cfg_gg"`** for hybrid CFG + GG. |
| `gg_scale` | `condition_configs` | Gradient step scale. |
| `max_norm` | `condition_configs` | Gradient norm clip threshold to prevent exploding updates. |
| `scheduler` | `condition_configs` | Optional callable schedule `fn(t) -> scale`, or `null` for constant `gg_scale`. |
| `guidance_at` | `condition_configs` | Normalised start fraction in `[0, 1]` (`1.0` = start of denoising / full noise). |
| `guidance_stop` | `condition_configs` | Normalised stop fraction in `[0, 1]` (`0.0` = end of denoising / clean). |
| `n_backwards` | `condition_configs` | Number of inner gradient refinement steps per diffusion step. |

### Example `my_gg.yaml`

```yaml
defaults:
  - tasks: diffusion
  - interference: gen_gg
  - _self_

name: "my_gg_run"
chkpt_directory: "models/edm_formed_s1t1/"
atom_vocab: [H, B, C, N, O, F, Al, Si, P, S, Cl, As, Se, Br, I, Hg, Bi]
seed: 9

interference:
  num_generate: 100
  output_path: "generated_gg"
  condition_configs:
    cfg_scale: 0
    target_function:
      _target_: MolecularDiffusion.runmodes.gradient_guidance.sf_energy_score.SFEnergyScore
      _partial_: true
      chkpt_directory: "trained_models/egcl_guidance_s1t1.ckpt"
    gg_scale: 1e-3
    max_norm: 1e-3
    scheduler: null
    guidance_ver: 2
    guidance_at: 1.0
    guidance_stop: 0.0
    n_backwards: 0
```

```bash
MolCraftDiff generate my_gg.yaml
```

---

## 3. Hybrid CFG + GG Guidance

Combine internal CFG conditioning with an external gradient guidance model by inheriting `interference: gen_cfggg` and setting **`guidance_ver: "cfg_gg"`** (note: leaving `guidance_ver: 2` runs pure GG and ignores `cfg_scale` and `negative_target_values`!):

```yaml
# my_cfggg.yaml
defaults:
  - tasks: diffusion
  - interference: gen_cfggg
  - _self_

name: "my_cfggg_run"
chkpt_directory: "models/edm_formed_s1t1/"
atom_vocab: [H, B, C, N, O, F, Al, Si, P, S, Cl, As, Se, Br, I, Hg, Bi]
seed: 9

interference:
  num_generate: 100
  target_values: [3.0, 1.5]
  property_names: ["S1_exc", "T1_exc"]
  output_path: "generated_cfggg"
  condition_configs:
    cfg_scale: 1.0
    target_function:
      _target_: MolecularDiffusion.runmodes.gradient_guidance.sf_energy_score.SFEnergyScore
      _partial_: true
      chkpt_directory: "trained_models/egcl_guidance_s1t1.ckpt"
    gg_scale: 1e-3
    max_norm: 1e-3
    scheduler: null
    guidance_ver: "cfg_gg"     # REQUIRED for hybrid CFG + GG
    guidance_at: 1.0
    guidance_stop: 0.0
    n_backwards: 3
```

```bash
MolCraftDiff generate my_cfggg.yaml
```

---

## 4. Zero-Retraining High-Efficiency Property Guidance (`gen_bandpass_cfg`)

For frozen E(3)-equivariant EDM checkpoints trained with CFG (dense `pointcloud` or `pyg`), the bundled `interference: gen_bandpass_cfg` preset (`edm_egcl_guidance` v5) increases hit yield and 3D validity while reducing wall-clock cost per hit — without retraining the backbone.

It combines five opt-in inference-time mechanisms:
- **Strided $\eta=1.0$ DDPM (`sampling_steps: 500`)**: evaluates the variance-preserving reverse kernel on 500 continuous-$\gamma(t)$ steps (`-44%` NFE/draw vs 900 steps).
- **Late-step unguided 1-NFE denoising (`cfg_t_min: 0.25–0.35`)**: drops the negative CFG branch in the final 25–35% of denoising, cutting NFE and reducing late-step bond/angle distortion.
- **Size-sorted micro-batching + active-slot compaction (`batch_size: 8`, `sort_batch_by_size: true`)**: cuts $\mathcal{O}(N_{\max}^2)$ EGNN padding overhead (`~1.6×` speedup).
- **Physical strain & parse gating (`require_pdb_parse: true`, `min_aliphatic_ring_pucker_angstrom: 0.05`, `mmff_strain_cap_kcal_per_atom: 3.0`)**: rejects unparseable, flat-aliphatic-ring, or high-strain candidates before acceptance.
- **Early-Accept Best-of-$K$ (`terminal_best_of_k: 6–8`)**: terminates each slot as soon as a clean candidate satisfies either a scalar `target_window: [lo, hi]` or a multi-property linear polytope $A y \le b$ (`surrogate_inequalities_A`, `surrogate_inequalities_b`), writing routing telemetry to `bandpass_routing_stats.json`.

### Example: Scalar Target Window (HOMO–LUMO Gap)

```yaml
# my_bandpass_gap.yaml
defaults:
  - tasks: diffusion
  - interference: gen_bandpass_cfg
  - _self_

chkpt_directory: /path/to/pg_edm_egcl_gap_silu/last.ckpt
diffusion_steps: 900

tasks:
  condition_names: [gap]
  diffusion_steps: 900

interference:
  num_generate: 32
  batch_size: 8
  property_names: [gap]
  target_values: [12.0]
  negative_target_values: [6.0]
  condition_configs:
    cfg_scale: 2.25
  bandpass_cfg_config:
    surrogate_ckpt_path: /path/to/esen_formed_gap.ckpt
    target_window: [11.5, 12.9]
    terminal_best_of_k: 6
    cfg_t_min: 0.0
```

```bash
MolCraftDiff generate my_bandpass_gap.yaml
```

### Example: Multi-Property Linear Polytope $A y \le b$ (Singlet Fission)

For multi-property criteria such as $S_1 < 3.8\text{ eV}$, $T_1 > 1.1\text{ eV}$, and $S_1 - 2 T_1 > -1.0\text{ eV}$, pass `surrogate_inequalities_A` and `surrogate_inequalities_b` with `target_window: [null, null]`:

```bash
MolCraftDiff generate my_bandpass_gap.yaml \
  chkpt_directory=/path/to/pg_edm_egcl_sf_silu/last.ckpt \
  tasks.condition_names=[energy_score] \
  interference.property_names=[energy_score] \
  interference.target_values=[0.0] \
  interference.negative_target_values=[-20.0] \
  interference.condition_configs.cfg_scale=1.5 \
  interference.bandpass_cfg_config.surrogate_ckpt_path=/path/to/surrogate.ckpt \
  interference.bandpass_cfg_config.target_window=[null,null] \
  interference.bandpass_cfg_config.surrogate_inequalities_A='[[1.0,0.0],[0.0,-1.0],[-1.0,2.0]]' \
  interference.bandpass_cfg_config.surrogate_inequalities_b='[3.8,-1.1,1.0]' \
  interference.bandpass_cfg_config.cfg_t_min=0.35 \
  interference.bandpass_cfg_config.terminal_best_of_k=8
```

---

## 5. Other Property-Directed Workflows Across the Platform

- **Flow Matching CFG / GG:** `diffusion_fm_*` checkpoints use the same `gen_cfg` / `gen_gg` / `gen_cfggg` presets with `sampling_mode: euler` or `heun`.
- **SDEdit property optimisation:** `interference: gen_gcdm_optimize` (`examples/gcdm_optimize.yaml`) refines existing geometries towards target properties.
- **Domain-native conditioning:** `diffusion_kgdiff` (self-guided binding affinity), `diffusion_enscond` (multi-target/off-target ensemble properties), and `diffusion_shepherd2` (3D shape, ESP, and pharmacophore conditioning).

---

## Verify the Result

Predict target properties for both guided and unguided samples ([Tutorial 8](08_eval_predict.md)), then compare property distributions alongside structural validity ([Tutorial 9](09_analyze.md)). Effective guidance shifts the property distribution towards the target without collapsing validity or diversity.

## Troubleshooting

- **CFG has no effect:** Confirm the checkpoint was trained with matching `condition_names` and `context_mask_rate > 0`.
- **Hybrid CFG+GG ignores `cfg_scale`:** Ensure `condition_configs.guidance_ver` is set to `"cfg_gg"`, not `2`.
- **Hydra instantiation error on `scheduler`:** Set `condition_configs.scheduler: null` unless you supply a valid importable callable `_target_`.
- **Validity collapses:** Lower `cfg_scale`, `gg_scale`, or `n_backwards`, or enable `gen_bandpass_cfg` with late-step unguided denoising (`cfg_t_min: 0.25–0.35`).
