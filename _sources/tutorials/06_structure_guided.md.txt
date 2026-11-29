# Tutorial 6: Structure-Guided Generation

> **Prerequisites:** [Tutorial 5 — Generation Overview](05_generation_overview.md) · **You'll learn:** inpainting, outpainting and SILVR with 3D geometric constraints, and how to tune every parameter · **Next:** [Tutorial 7 — Property-Directed Generation](07_property_directed.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Modify, extend, or softly follow a reference 3D structure. |
| **You need** | A compatible checkpoint, an XYZ reference, and verified zero-based atom indices where required. |
| **Main command** | `MolCraftDiff generate my_inpaint.yaml` (or the corresponding outpaint/SILVR config) |
| **Success looks like** | Generated XYZ files preserve or follow the reference according to the selected mode. |

This tutorial explains how to guide molecule generation using structural constraints, such as filling in a missing piece (inpainting), growing a molecule from a fragment (outpainting), or softly steering a whole molecule towards a reference shape (SILVR).

:::{warning}
**Atom indices are tied to graph construction.** `mask_node_index` values are 0-indexed positions in the atom list of your XYZ file. If you preprocess the molecule (reorder atoms, remove hydrogens, add atoms) the indices will shift and the mask will apply to the wrong atoms — silently. Always double-check indices against the exact XYZ file passed to `reference_structure_path`, and set `use_noised_conditioning: true` only if the base model was trained with noised conditioning (check the training config).
:::

## Contents

1.  **Introduction**: The concept of guiding generation with a structural template, and which mode to pick.
2.  **Inpainting**: How to configure and run generation to fill in a missing portion of a molecule.
3.  **Outpainting**: How to grow a molecule from a given substructure.
4.  **SILVR**: How to softly steer a whole molecule towards a reference, with no frozen atoms.
5.  **Tuning Parameters**: Intuitive guide to tuning all parameters for every task.

## 1. Introduction

Structure-guided generation allows you to influence the output of the diffusion model by providing a starting molecular structure. This is useful for tasks like:

*   **Inpainting**: Varying initial structures (either the whole molecule or replacing a specific part of it).
*   **Outpainting**: Extending a molecule from a given fragment.
*   **SILVR**: Producing a new molecule that *resembles* a reference — typically a set of crystallographic fragments in a binding site — without copying any of it.


:::{figure} ../asset/figures/structure_guided_scheme.png
:alt: Inpainting, outpainting, and SILVR structure-guided generation overview
:class: mc-figure

Structure-guided generation modes: **Inpainting** freezes unmasked atoms and re-diffuses masked regions (coral), **Outpainting** grows substituents from fixed cores, and **SILVR** softly pulls all atoms toward reference fragments with no frozen constraints.
:::

The process involves providing a reference structure in an XYZ file and specifying which parts of the structure to modify or keep fixed. **Note that all atom indices are 0-indexed.** You can create your experiment configuration files in any directory, as the base templates are bundled with the package.

### 1.1 Which mode do I want?

All three take a `reference_structure_path` (or inline `reference_atoms` / checkpoint-embedded `reference_scaffold`) and run on an unconditionally trained EDM or Flow-Matching checkpoint — no retraining, no extra model. The difference is **what happens to the reference atoms during denoising**:

| | Inpainting | Outpainting | SILVR |
| :--- | :--- | :--- | :--- |
| **Reference atoms are…** | **frozen** (except the ones you mask) | **frozen** | **never frozen** — every atom stays mobile the whole way |
| **Guidance is…** | hard: unmasked atoms are pinned | hard: scaffold is pinned, growth is seeded and constrained | soft: each step nudges the latent towards a re-noised reference |
| **You specify** | `mask_node_index` — which atoms to regenerate | `connectors` — growth points & bond counts (auto-derived if omitted) | `silvr_rate` — how hard to pull (that's it) |
| **Output contains the reference** | yes, atom-for-atom | yes, atom-for-atom | **no** — a new molecule that merely resembles it |
| **`mol_size` vs reference** | ≥ reference (clamped up) | **strictly >** reference | ≥ reference (clamped up) |
| **Geometric constraints** | overlap-push | overlap-push + bonding | none |
| **Typical use** | swap a substituent, vary part of a known molecule | grow a fragment into a lead | fragment merging; generate a ligand resembling several fragments at once |

Rules of thumb:

*   You need the reference preserved exactly → **inpaint** or **outpaint**.
*   You need something *new* that occupies the same space → **SILVR**.
*   You have several disconnected fragments and want one molecule spanning them → **SILVR** (this is the case it was designed for; inpaint/outpaint assume one connected scaffold).
*   You want a tunable dial between "ignore the reference" and "reproduce it" → **SILVR**'s `silvr_rate`.

---

## 2. Inpainting

Inpainting allows you to vary initial structures. You provide a template molecule and specify which atoms to "mask". The diffusion model will then generate new structures for the masked atoms and connect them to the rest of the molecule, allowing you to vary specific parts or the entire structure.

### Key Inpainting Parameters

The `condition_configs` section for inpainting uses a sub-dictionary called `inpaint_cfgs` to group all specific inpainting settings.

| Parameter | Location | Description |
| :--- | :--- | :--- |
| `mol_size` | `interference` (top-level) | The expected size of the final molecule. **Should be ≥ the number of atoms in the reference structure.** A size below the scaffold is automatically clamped up to the scaffold size (with a warning) — inpaint regenerates masked atoms in place, so the size is effectively derived from the scaffold. |
| `reference_structure_path` | `condition_configs` | **CRITICAL:** Path to your own XYZ file containing the molecule you want to inpaint. |
| `condition_component` | `condition_configs` | Component to inpaint (`x` positions only, `h` features only, `xh` both). |
| `center_saved_scaffold` | `condition_configs` | Translate scaffold so its centre of mass is at the origin before generation. |
| `use_noised_conditioning` | `condition_configs` | Add noise to the scaffold at each denoising step. Set `True` if the model was trained with noised conditioning. |
| `n_retrys` | `condition_configs` | Set to `0`; retries are currently inactive in `GenerativeFactory` and non-zero values force `batch_size = 1`. |
| `t_retry` | `condition_configs` | Timestep (0–T) to restart from on retry (inactive while `n_retrys: 0`). |
| `n_frames` | `interference` *(top-level)* | Number of trajectory frames to save for visualisation (`0` = disabled). **Must be set at `interference.n_frames`** — setting it inside `condition_configs` has no effect. |
| `mask_node_index` | `inpaint_cfgs` | **CRITICAL:** 0-indexed list of atom indices to remove and regenerate (note: the bundled `gen_inpaint` template includes placeholder indices — always override this list for your molecule). |
| `denoising_strength` | `inpaint_cfgs` | How much noise is added to the masked region (0–1). Higher = more creative freedom, lower = stays closer to the original. |
| `noise_initial_mask` | `inpaint_cfgs` | Add noise to the initial masked positions before denoising starts. |
| `constraint_strength` | `inpaint_cfgs` | Fraction of denoising during which overlap-push constraints are active (`s < constraint_strength`). Default: `0.8`. |
| `scale_factor` | `inpaint_cfgs` | Multiplier on covalent radii for bond-distance tolerance. Code default `1.1`; the shipped `gen_inpaint` template sets `1.2`. |

### Configuration

```yaml
# my_inpaint.yaml
defaults:
  - tasks: diffusion
  - interference: gen_inpaint # Base template bundled with package
  - _self_

name: "akatsuki"
chkpt_directory: "models/edm_pretrained/"
atom_vocab: [H,B,C,N,O,F,Al,Si,P,S,Cl,As,Se,Br,I,Hg,Bi]
diffusion_steps: 600
seed: 9

interference:
  num_generate: 50
  mol_size: [50, 60]
  output_path: "results/my_inpainting_run"
  condition_configs:
    reference_structure_path: "path/to/your_molecule.xyz"   # your own XYZ file
    condition_component: xh
    inpaint_cfgs:
      mask_node_index: [5, 30, 31, 6, 7, 45, 8, 32, 9, 10]   # ... the atom indices to regenerate
      denoising_strength: 0.8
      constraint_strength: 0.8
      scale_factor: 1.1
```

### Running Inpainting

```bash
MolCraftDiff generate my_inpaint.yaml
```

---

## 3. Outpainting

Outpainting is the process of growing a molecule from a given fragment. You provide a starting fragment, and the model will add new atoms to it.

### Key Outpainting Parameters

The `condition_configs` section for outpainting uses a sub-dictionary called `outpaint_cfgs` to group all specific outpainting settings.

| Parameter | Location | Description |
| :--- | :--- | :--- |
| `mol_size` | `interference` (top-level) | The expected size of the final molecule (fragment + generated part). **Must be larger than the scaffold** — there must be atoms to grow. An explicit `mol_size` whose maximum is ≤ the scaffold aborts the run with an error; with `[0,0]` (randomised) any draw ≤ the scaffold is resampled from the node distribution, and if the model's largest possible molecule still can't exceed the scaffold the run aborts up front. |
| `reference_structure_path` | `condition_configs` | **CRITICAL:** Path to your own XYZ file containing the fragment you want to grow from. |
| `condition_component` | `condition_configs` | Component to outpaint (`x`, `h`, or `xh`). |
| `center_saved_scaffold` | `condition_configs` | Translate scaffold so its CoM is at the origin before generation. |
| `use_noised_conditioning` | `condition_configs` | Add noise to the scaffold at each denoising step. |
| `n_retrys` | `condition_configs` | Set explicitly to `0`. **Important:** the bundled `gen_outpaint` template ships `n_retrys: 3`, which forces `batch_size = 1` without enabling retries — overriding `n_retrys: 0` restores full batch throughput. |
| `t_retry` | `condition_configs` | Timestep (0–T) to restart from on retry (inactive while `n_retrys: 0`). |
| `connectors` | `outpaint_cfgs` | `{atom_index: [n_bonds]}` — which scaffold atoms to grow from and how many bonds each should form. Auto-derived from open valences if omitted. |
| `t_start` | `outpaint_cfgs` | Fraction of T to start denoising from (e.g. `0.9` → 90% of steps). |
| `seed_dist` | `outpaint_cfgs` | Distance (Å) from connector to place initial seed atoms. Default: `2.0`. |
| `min_dist` | `outpaint_cfgs` | Minimum distance (Å) new atoms must be from all non-connector scaffold atoms at initialisation. Default: `1.0`. |
| `spread` | `outpaint_cfgs` | Angular dispersion for `skeleton_type: random_walk` (`0` = straight, `1` = standard walk); for legacy `init_method: seed`, Gaussian position std dev (Å). Default: `1.0`. |
| `n_bq_atom` | `outpaint_cfgs` | Number of atoms at the end of the scaffold used only for seeding positions, not included in conditioning. Default: `0`. |
| `init_method` | `outpaint_cfgs` | How seed atoms are initialised: `skeleton` (procedural), `data` (per-size medoid template, PyG only), `seed` (raw blob), or `fragment` (bundled substituent). Code default: `skeleton`; **the shipped `gen_outpaint` template sets `seed`**, so override explicitly to use `skeleton`. |
| `skeleton_type` | `outpaint_cfgs` | Skeleton family for `init_method: skeleton`/`fragment`: `random_walk` *(default)*, `globular`, `aliphatic_chain`, `aliphatic_branched`, `aliphatic_ring`, `cage`, `aromatic_ring`, `aromatic_fused`, `ring_tail`, `mixed`, or `auto`. |
| `bond_len` | `outpaint_cfgs` | Target bond length (Å) used when placing skeleton atoms. Default: `1.5`. |
| `forward_noise` | `outpaint_cfgs` | Strategy for noising the clean seed template up to `t_start`: `jitter`, `off`, or `schedule`. Code default: `jitter`; **the shipped `gen_outpaint` template sets `off`**, so override to `jitter` when tuning `jitter_scale`. |
| `jitter_scale` | `outpaint_cfgs` | Positional noise magnitude for `forward_noise: jitter`. Must be set explicitly; it never inherits `spread`. |
| `constraint_strength` | `outpaint_cfgs` | Fraction of denoising during which constraints are active. Code default `0.8`; the shipped `gen_outpaint` template sets `0.7`. |
| `scale_factor` | `outpaint_cfgs` | Multiplier on covalent radii for bond-distance tolerance. Default: `1.1`. |

:::{note}
**`connectors` key name:** `connectors` is the unified key across all outpaint modes (`outpaint`, `outpaintft`, `outpaint_cfg`, `outpaint_gg`, `outpaint_cfggg`); `connector_dicts` and `connector_indices` are deprecated aliases. `n_bonds` is enforced by plain `outpaint` only; the other modes use the connector atom indices without bonding constraints.
:::

### Configuration

```yaml
# my_outpaint.yaml
defaults:
  - tasks: diffusion
  - interference: gen_outpaint # Base template bundled with package
  - _self_

name: "my_outpaint_run"
chkpt_directory: "models/edm_pretrained/"
atom_vocab: [H,B,C,N,O,F,Al,Si,P,S,Cl,As,Se,Br,I,Hg,Bi]
seed: 9

interference:
  num_generate: 50
  batch_size: 8
  mol_size: [30, 40]
  output_path: "results/my_outpainting_run"
  condition_configs:
    reference_structure_path: "path/to/your_fragment.xyz"   # your own XYZ file
    condition_component: xh
    n_retrys: 0                                             # override gen_outpaint default (3) for batching
    outpaint_cfgs:
      connectors:
        1: [3]
        2: [3]
        3: [3]
      init_method: skeleton                                 # override gen_outpaint default (seed)
      skeleton_type: random_walk
      forward_noise: jitter                                 # override gen_outpaint default (off) so jitter_scale applies
      t_start: 0.8
      constraint_strength: 0.7
      scale_factor: 1.1
      seed_dist: 2.0
      min_dist: 1.0
      spread: 1.0
      jitter_scale: 1.0
```

### Running Outpainting

```bash
MolCraftDiff generate my_outpaint.yaml
```

---

## 4. SILVR

SILVR (**S**elective **I**terative **L**atent **V**ariable **R**efinement) takes a
different approach from the two modes above: **nothing is frozen**. Every atom
stays mobile for the whole trajectory, and at each reverse step the latent is
nudged a little way towards a freshly re-noised copy of the reference:

```
z̃ₜ = αₜ · reference + σₜ · ε          (reference re-noised at this step's noise level)
z  ← z − (z · αₜ · ref_mask) · rate + (z̃ₜ · ref_mask) · rate
```

Because the pull is applied gently at every one of the T steps rather than by
pinning coordinates, the model is free to produce a chemically sensible molecule
that merely *resembles* the reference. The reference itself never appears in the
output.

This makes SILVR the right tool for **fragment merging**: give it several
crystallographic fragments as one XYZ file and it generates a single connected
molecule spanning them — something inpaint and outpaint cannot do, since both
assume one connected scaffold that must be preserved atom-for-atom.

:::{admonition} Reference — cite this paper if you use SILVR
:class: seealso

Runcie, N. T. & Mey, A. S. J. S. *SILVR: Guided Diffusion for Molecule
Generation.* J. Chem. Inf. Model. **2023**, 63 (19), 5996–6005.
[doi:10.1021/acs.jcim.3c00667](https://doi.org/10.1021/acs.jcim.3c00667) ·
[github.com/meyresearch/SILVR](https://github.com/meyresearch/SILVR)
:::

### Key SILVR Parameters

The `condition_configs` section for SILVR uses a sub-dictionary called `silvr_cfgs`.

| Parameter | Location | Description |
| :--- | :--- | :--- |
| `mol_size` | `interference` (top-level) | Size of the generated molecule = reference atoms + however many extra atoms SILVR may invent. **Must be ≥ the reference**; below it is clamped up with a warning. **Must be explicit if the checkpoint ships no node-size distribution** — `[0,0]` has nothing to draw from and will fail. |
| `sampling_mode` | `interference` (top-level) | `ddpm` for diffusion checkpoints, or `euler` / `heun` for Flow Matching (`diffusion_fm_*`) checkpoints. `ddim` is not supported and raises an error. |
| `reference_structure_path` | `condition_configs` | **CRITICAL:** Path to your XYZ file. May contain several disconnected fragments. All elements must appear in `atom_vocab`. |
| `condition_component` | `condition_configs` | `xh` (default) steers coordinates *and* atom types; `x` steers coordinates only, leaving element identity free. |
| `n_retrys` | `condition_configs` | Keep at `0`; retries are disabled for structure-guided generation. |
| `silvr_rate` | `silvr_cfgs` | **The main dial.** Per-step pull strength, `0`–`1`. `0.01` is the published working value. See tuning below. |
| `silvr_rates` | `silvr_cfgs` | Optional per-atom list, length = reference atom count. Overrides `silvr_rate`, letting you pin some fragment atoms harder than others. `null` to disable. |
| `shift_centre` | `silvr_cfgs` | `true` (default) returns coordinates in the **reference's frame** — i.e. in the binding site. `false` returns them centred on the origin. |

### Configuration

```yaml
# my_silvr.yaml
defaults:
  - tasks: diffusion
  - interference: gen_silvr # Base template bundled with package
  - _self_

name: "akatsuki"
chkpt_directory: "models/edm_pretrained/"
atom_vocab: [H,B,C,N,O,F,Al,Si,P,S,Cl,As,Se,Br,I,Hg,Bi]
diffusion_steps: 900
seed: 9

interference:
  num_generate: 50
  batch_size: 4
  mol_size: [30]          # reference atoms + atoms SILVR may invent
  output_path: "results/my_silvr_run"
  condition_configs:
    reference_structure_path: "path/to/your_fragments.xyz"   # your own XYZ file
    condition_component: xh
    n_retrys: 0
    silvr_cfgs:
      silvr_rate: 0.01
      silvr_rates: null
      shift_centre: true
```

### Running SILVR

```bash
MolCraftDiff generate my_silvr.yaml
```

:::{warning}
**One reference per run.** The reference is broadcast across the batch, so every
molecule in a run is guided by the same fragments. `batch_size` > 1 is fully
supported and is the right way to generate many samples — but multiple
*references* means multiple runs.
:::

---

## 5. Tuning Parameters

This section explains the intuition behind every tunable parameter so you can diagnose and fix generation problems without trial-and-error guessing.

---

### 5.1 Inpainting Parameters

#### `denoising_strength` — how much to vary the masked region

This is the most important parameter for inpainting. It controls how far the masked atoms are scrambled before the model regenerates them. Think of it as a "creativity dial":

```
denoising_strength = 0.3   →  mild perturbation, output stays close to original
denoising_strength = 0.7   →  moderate variation, recommended starting point
denoising_strength = 1.0   →  full noise, model generates freely with no memory of original
```

**Use a low value** (`0.3–0.5`) when you want to explore small variations around a known structure — e.g., swapping a substituent while keeping the overall shape.

**Use a high value** (`0.8–1.0`) when you want the model to generate genuinely new chemistry in the masked region, or when the masked atoms are many and structurally diverse.

#### `mask_node_index` — which atoms to regenerate

Choose atoms that form a chemically coherent region: a ring system, a substituent, a linker. The atoms you do **not** mask become the frozen scaffold — make sure the unmasked atoms include all the atoms that define the shape you want to preserve.

**Tip:** The connector atoms (atoms at the boundary between masked and unmasked regions) are automatically detected from the molecular graph. You do not need to declare them separately.

#### `constraint_strength` (inpainting)

Controls when the overlap-push constraint is active during denoising. The constraint prevents generated atoms from crashing into the frozen scaffold.

**Leave at the default** (`0.8`) in most cases. Only reduce it if the scaffold is very small and the constraints are visibly over-correcting the trajectory.

:::{note}
The bonding sub-constraints (enforce + ensure_intact) are intentionally disabled for inpainting. Connector topology is determined from the molecular graph, so proximity-pull logic is not needed.
:::

#### `scale_factor` (inpainting)

Tolerance on bond distances. The overlap threshold for each atom pair is `(cov_radius_A + cov_radius_B) × scale_factor`.

**Raise to `1.2`** if generated atoms are clashing into the scaffold in the final structure. **Lower towards `1.0`** if bonds to the scaffold are consistently too long.

---

### 5.2 Outpainting Parameters

#### `connectors` — where and how to grow

Each entry `{atom_index: [n_bonds]}` says: *"from this scaffold atom, grow exactly n new bonds."* If omitted, `GenerativeFactory` attempts to auto-derive open-valence connectors from the scaffold geometry.

**Choosing the connector atom:** Pick the atom at the growth point — usually an atom that is under-valenced in the scaffold (e.g., a carbon with a free valence after cleaving a bond).

**Choosing `n_bonds`:** Set this to the number of new bonds you want the connector atom to form with the generated fragment. For a single chain, use `[1]`. For a branching point, use `[2]` or `[3]`. The model is guided to place at least this many generated atoms within bonding distance of the connector.

#### `t_start` — how many denoising steps to run

`t_start` is the fraction of the total diffusion steps used for generation. It controls the quality–speed tradeoff:

```
t_start = 1.0   →  full denoising (all T steps), highest quality
t_start = 0.8   →  80% of steps, good quality, recommended default
t_start = 0.5   →  50% of steps, faster but coarser structures
```

**Use `0.8–0.9`** for most experiments. Only lower it for rapid screening where speed matters more than quality.

#### `seed_dist`, `min_dist`, `spread`, `jitter_scale` — initialisation

These parameters control the clean starting geometry and the separate noise
applied before denoising. `spread` and `jitter_scale` are independent knobs.

```
connector atom (scaffold)
        │
        └─ random walk (bond_len steps)
              spread controls turning
              jitter_scale adds positional forward noise
```

| Parameter | What it controls | Increase when… | Decrease when… |
| :--- | :--- | :--- | :--- |
| `seed_dist` | Distance from connector to the centre of the seed cloud | You want the fragment to grow outward and away from the scaffold | Fragment needs to start close to the connector (short bonds, rings) |
| `min_dist` | Minimum distance new atoms must be from all non-connector scaffold atoms at init | — (usually left at default) | Scaffold is large and seed atoms can't find valid positions far enough away |
| `spread` | Random-walk angular dispersion; with legacy `init_method: seed`, seed-cloud Gaussian std dev | You want a more tortuous walk | You want a straighter walk |
| `jitter_scale` | Positional forward-noise magnitude when `forward_noise: jitter` | You want a noisier starting latent | You want the latent closer to the clean skeleton |

**Practical starting point:** `seed_dist=1.5, min_dist=1.5, spread=0.75,
jitter_scale=1.0` for a directed fragment. Always state `jitter_scale`
explicitly; changing `spread` must not silently change the forward noise.

#### `n_bq_atom` — boundary atoms for seeding only

Adds phantom atoms at the end of the scaffold that are used only to compute seed positions, not passed to the model as conditioning. Useful when the scaffold's connector region is geometrically ambiguous and you want to steer the seed placement towards a specific spatial direction without altering the conditioning.

**Leave at `0`** unless you have a specific spatial steering need.

#### `constraint_strength` (outpainting)

Controls the denoising window during which geometric constraints are active:

```
s = 1.0  ──── generation starts (full noise)
             │  no constraints
s = constraint_strength  ──── overlap-push activates
             │  generated atoms pushed away from scaffold overlaps
s = constraint_strength / 2  ──── bonding sub-constraints activate
             │  atoms pulled towards connectors; disconnected clusters merged
s = 0.0  ──── generation ends (clean structure)
```

**Increase towards `0.9`** if generated atoms drift away from the connector or the final structure shows the fragment disconnected from the scaffold.

**Decrease towards `0.5`** if the fragment is too rigid, diversity is low, or you are generating a large fragment that needs space to explore.

**Default `0.7`** works well for typical fragment sizes (5–15 atoms). For very small fragments (1–3 atoms), try `0.8–0.9`. For large fragments (>20 atoms), try `0.5–0.6`.

#### `scale_factor` (outpainting)

Scales the per-atom-type covalent bond length threshold used by all three constraint layers:

| `scale_factor` | Bond tolerance | When to use |
| :--- | :--- | :--- |
| `0.9` | Tighter than covalent — atoms must be very close to connector | Connector is a light atom (N, O) and you want a tight bond |
| `1.0` | Exact covalent bond length | Reference bond lengths |
| `1.1` *(default)* | 10% slack | Good general-purpose starting point |
| `1.2–1.3` | Loose — allows more spacing | Heavy atoms around connector; prevents pile-up |

**Note:** `scale_factor` also affects the overlap-push constraint. A higher value means the push-away boundary is further from the scaffold surface, giving generated atoms more room to manoeuvre around heavy atoms.

---

### 5.3 SILVR Parameters

SILVR has essentially **one** dial, which is the point of the method.

#### `silvr_rate` — how hard to pull towards the reference

```
silvr_rate = 0      →  reference ignored entirely (plain unconditional generation)
silvr_rate = 0.01   →  the published working value — recommended starting point
silvr_rate = 0.1    →  strong resemblance, less chemical freedom
silvr_rate = 1      →  reference atoms effectively replaced outright
```

The rate is applied *per step*, so its effect compounds over the full
trajectory. This is why a value as small as `0.01` produces a clear
resemblance, and why **the number of diffusion steps matters**: running 100
steps instead of 900 gives the pull roughly a ninth as many chances to act, and
the output will drift far from the reference. Use the checkpoint's full step
count for production runs and reserve short runs for smoke-testing.

:::{note}
**This implementation's reference is normalised.** The published sampler mixes a
raw one-hot reference into a latent normalised by `norm_values` (typically
`[1, 4, 10]`), leaving its feature channels ~4× hot. Here the reference goes
through the platform's normal loader, so it is scale-consistent — which means
**feature guidance is ~4× weaker than the paper's at the same `silvr_rate`**.
Coordinates are unaffected (`norm_values[0] == 1`). If atom types don't track
the reference as strongly as the paper reports, raise the rate before suspecting
a bug.
:::

#### `silvr_rates` — per-atom pull

A list as long as the reference, overriding `silvr_rate`. Use it when parts of
the reference matter more than others — e.g. pin a known binding motif at `0.05`
while letting a peripheral fragment float at `0.005`. A `0` entry makes that
atom a dummy: it contributes nothing, and SILVR is free to place whatever it
likes there.

#### `condition_component` — what gets steered

`xh` (default) steers coordinates *and* atom types, so the output tends to
reuse the reference's elements. `x` steers geometry only, leaving element
identity entirely to the model — use it when you want the reference's *shape*
but not its chemistry.

#### `shift_centre` — which frame the output lands in

`true` (default) returns coordinates in the reference's own frame, so samples
are positioned in the binding site and can be scored against the protein
directly. `false` returns them centred on the origin. This is a pure output
convention — it changes nothing about the generated molecule.

#### `mol_size` — how much freedom to add atoms

Set it to the reference atom count plus however many atoms SILVR may invent.
The extra ("dummy") atoms are what let SILVR bridge disconnected fragments into
one molecule, so for fragment merging give it a generous margin. Equal to the
reference count is valid and turns SILVR into pure refinement of the reference
atoms. Below the reference count it is clamped up with a warning.

---

## 6. Hybrid Modes, `outpaintft`, and Specialised Structure-Aware Generators

- **Outpainting with a fine-tuned scaffold checkpoint (`gen_outpaintft`):** Use `interference: gen_outpaintft` together with checkpoints fine-tuned with `tasks.reference_indices` ([Tutorial 4](04_finetuning.md)), and set `tasks.reference_freeze_mode` (`all` or `features_only`) if needed.
- **Extended inpainting:** When `mol_size > reference`, `inpaint_cfgs` accepts the same `init_method`, `skeleton_type`, and `forward_noise` keys as outpainting to grow additional atoms while regenerating masked indices.
- **Combined structural + property guidance:** Set `interference.task_type` to `inpaint_cfg`, `inpaint_gg`, `inpaint_cfggg`, `outpaint_cfg`, `outpaint_gg`, or `outpaint_cfggg` to combine scaffold constraints with CFG/GG property steering ([Tutorial 7](07_property_directed.md)).
- **Dedicated structure-conditioned model families:** For protein pockets, fragment linking, pharmacophores, or metal complexes, MolCraftDiffusion also ships specialised generators — `gen_diffsbdd_inpaint` (DiffSBDD RePaint scaffold hopping), `gen_pmdm_pocket` (`lead_opt` / `linker`), `gen_diffdec_scaffold`, `diffusion_difflinker`, `diffusion_ligandiff` / `diffusion_ligandiff_multi`, and ShEPhERD / ShEPhERD 2 (`pharmacophore_inpaint`, `shepherd2_*`). See [Model Architectures](../architectures.md) and [Tutorial 11](11_zoo_and_multi_arch.md).

---

## Verify the Result

Inspect both structural validity and reference agreement. Inpainting and outpainting should preserve the fixed scaffold atom-for-atom; SILVR should produce a new molecule that follows the reference without copying it. Always inspect several samples rather than relying on a single structure.

## Troubleshooting

### Inpainting

| Symptom | Most likely cause | Fix |
| :--- | :--- | :--- |
| Output too similar to input | `denoising_strength` too low | Raise to `0.7–0.9` |
| Output unrecognisable, ignores scaffold shape | `denoising_strength` too high | Lower to `0.5–0.7` |
| Generated atoms crash into scaffold | `scale_factor` too low | Raise to `1.2` |
| Generated atoms hover far from scaffold | `scale_factor` too high | Lower to `1.0–1.05` |

### Outpainting

| Symptom | Most likely cause | Fix |
| :--- | :--- | :--- |
| Fragment disconnected from scaffold in output | `constraint_strength` too low or `seed_dist` too large | Raise `constraint_strength` to `0.8–0.9`; lower `seed_dist` |
| Fragment fuses into scaffold, overlapping atoms | `scale_factor` too low | Raise `scale_factor` to `1.2–1.3` |
| Random-walk fragment is too straight | `spread` too low | Raise `spread` |
| Starting latent is too noisy | `jitter_scale` too high | Lower `jitter_scale` |
| Atoms pile up at connector | `seed_dist` too small | Raise `seed_dist` |
| Fragment grows in the wrong direction | `seed_dist` or random-walk `spread` too large | Lower `seed_dist` or `spread` |
| Bonds to connector consistently too long | `scale_factor` too high | Lower to `1.0–1.05` |
| Generation is slow / low throughput | `t_start` too high | Lower to `0.7–0.8` |
| Run aborts: "nothing to grow" / size ≤ scaffold | `mol_size` maximum is ≤ the scaffold, or `[0,0]` on a scaffold larger than the model ever generates | Set `mol_size:[lo,hi]` with `lo` > scaffold atom count |

### SILVR

| Symptom | Most likely cause | Fix |
| :--- | :--- | :--- |
| Output barely resembles the reference | `silvr_rate` too low, or too few diffusion steps | Raise `silvr_rate` to `0.05–0.1`; run the checkpoint's full step count |
| Atom types ignore the reference but shape is right | Normalised-reference deviation (see §5.3) | Raise `silvr_rate`, or keep `condition_component: xh` if you had set `x` |
| Output is a near-copy of the reference, no novelty | `silvr_rate` too high | Lower towards `0.01` |
| Fragments stay separate, no single molecule | `mol_size` too small — no dummy atoms to bridge with | Increase `mol_size` well above the reference atom count |
| Samples come out at the origin, not in the binding site | `shift_centre: false` | Set `shift_centre: true` |
| Every sample has an identical centroid | `mol_size` == reference count, so there is no dummy region | Expected, not a bug — increase `mol_size` if you want positional variation |
| Run aborts: `"silvr is not implemented for sampling_mode 'ddim'"` | `sampling_mode: ddim` | Set `sampling_mode: ddpm` (or `euler` / `heun` for Flow Matching) |
| Run fails drawing a size / `node_dist_model` unset | `mol_size: [0,0]` on a checkpoint with no node-size distribution | Set an explicit `mol_size` |
| Warning: sizes "snapped up to the scaffold size" | `mol_size` below the reference atom count | Expected clamp; raise `mol_size` to silence it |
