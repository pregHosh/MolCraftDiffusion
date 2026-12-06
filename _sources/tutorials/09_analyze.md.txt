# Tutorial 9: Analyse Module - 3D Molecular Structure Analysis

> **Prerequisites:** [Tutorial 5 — Generation Overview](05_generation_overview.md) · **You'll learn:** optimising, validating, comparing, and featurising generated structures · **Next:** [Tutorial 10 — Generation Sweeps](10_generation_sweeps.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Validate and characterise generated 3D molecular structures. |
| **You need** | Generated XYZ files or an ASE database, plus optional analysis dependencies for the selected command. |
| **Main command** | `MolCraftDiff analyze <subcommand> ...` |
| **Success looks like** | The requested structures, metrics, tables, or feature arrays are written without silently skipping the input set. |

This tutorial covers the **analyse** command group, which provides tools for post-generation analysis and validation of 3D molecular structures. The CLI spelling remains `MolCraftDiff analyze`.

---

## Overview

Choose a command to jump to its inputs, options, and examples.

| Command | Description |
|---------|-------------|
| [`optimize`](#part-1-xtb-geometry-optimisation) | XTB geometry optimisation |
| [`metrics`](#part-2-validity-connectivity-metrics) | Check validity and connectivity, or [compare conformers with reference geometries](#part-4-conformer-metrics-paired-generated-vs-reference) |
| [`dock`](#part-3-dock-library-docking-pose-recovery-and-enrichment) | Dock an arbitrary library into one fixed pocket: pose RMSD and actives-vs-decoys enrichment |
| [`bias`](#bias-check-with-analyze-bias) | Check whether a docking score tracks molecule size, logP or charge: top picks against the pool |
| [`xyz2mol`](#part-5-xyz-to-smiles-conversion) | XYZ to SMILES + fingerprints |
| [`xtb-electronic`](#part-6-xtb-electronic-properties) | XTB electronic properties |
| [`featurize`](#part-7-featurise-fixed-size-molecular-vectors) | Fixed-size molecular feature vectors (SOAP / UMA / SSL3D) |

> **`metrics --metrics sbdd` vs `dock`.** Both use AutoDock Vina. Use
> `--metrics sbdd` to score **molecules your model generated**: they already
> sit in the pocket frame, so each is boxed on its own coordinates. Use `dock`
> for **any other set of molecules** — an SDF, a SMILES library, a published
> benchmark — which needs one shared pocket box and can report pose RMSD
> against a known crystal pose. See [Part 3](#part-3-dock-library-docking-pose-recovery-and-enrichment).

Access the CLI with:
```bash
MolCraftDiff analyze --help
```

---

## Part 1: XTB Geometry Optimisation

Optimise generated structures using xTB (GFN1, GFN2, GFN-FF) or MMFF94.

### Usage

```bash
MolCraftDiff analyze optimize gen_xyz/ --level gfn2 --charge 0
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output-path` | `input_dir/optimized_xyz` | Output directory |
| `-l, --level` | `gfn1` | Optimisation level: `gfn1`, `gfn2`, `gfn-ff`, `mmff94` |
| `-c, --charge` | `0` | Molecular charge |
| `-t, --timeout` | `240` | Timeout per molecule (seconds) |
| `-s, --scale-factor` | `1.3` | Covalent radii scale factor |
| `--csv` | None | Optional CSV file to filter which XYZ files to optimise |
| `--filter-column` | None | Truthy column name in `--csv` selecting molecules to optimise |

### Output

Optimised XYZ files are saved to `output_dir/`, each with an `_opt` suffix (e.g. `mol_0000.xyz` → `mol_0000_opt.xyz`). Part 4's `--metrics conformer` expects exactly these `*_opt.xyz` files.

---

## Part 2: Validity & Connectivity Metrics

Compute structural validation metrics for generated molecules.

### Usage

```bash
MolCraftDiff analyze metrics gen_xyz/ --metrics all
```

### Metric Types

| Type | Description |
|------|-------------|
| `core` | Validity, connectivity, atom stability, and set-level uniqueness/novelty/diversity |
| `posebuster` | Bond lengths, angles, clashes |
| `geom_revised` | Aromatic-aware stability metrics |
| `druglike` | QED, SA, LogP, fsp3, MW, HBD, HBA, Lipinski, PAINS, ring statistics (+ optional `--rdkit-rmsd`) |
| `similarity3d` | Shape / ESP / pharmacophore similarity to `--reference-mol` |
| `sbdd` | AutoDock Vina binding affinity against a protein pocket (needs `--receptor` and the `[sbdd]` extra) |
| `conformer` | Paired generated-vs-reference metrics: stereo preservation, RMSD/coverage, geometry deviation, strain. **Exclusive** — not part of `all` (see Part 4) |
| `all` | All of the above **except `sbdd` and `conformer`** (`similarity3d` runs only when `--reference-mol` is given) |

### What `core` reports

Two validity columns are written per molecule, because they answer different
questions:

| Column | Meaning |
|--------|---------|
| `valid` | The perceived molecule sanitises in RDKit and its SMILES round-trips. This is the definition used throughout the literature, so it is the number to quote in comparisons. |
| `valid_geom` | Stricter, geometry-aware check: bond counts, bond lengths, and the coordination-shape measure of every atom. Use it to catch physically distorted structures that still sanitise. |
| `valid_connected` | `valid` and a single connected fragment. |

> **Note:** before this release `valid` held what is now `valid_geom`. If you
> have a sweep config or script that depends on the old, stricter number,
> point it at `valid_geom`.

Alongside the per-molecule CSV, `core` writes a `<output>_summary.json` with
the aggregate rates (validity, connectivity, atom stability, uniqueness,
novelty, diversity, the molecular-size statistics, and how many files failed
to process). Sweeps pick this file up automatically.

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | None | Output CSV file (default filenames vary by set, e.g. `postbuster_metrics.csv` for `posebuster`) |
| `-m, --metrics` | `all` | Metric type to compute |
| `--recheck-topo` | False | Recheck topology using RDKit |
| `--check-neutrality` | False | Require formal charge sum = 0 during validity checks |
| `--mol-converter` | `xyz2mol` | XYZ to mol converter: `xyz2mol` or `openbabel` |
| `-s, --split` | `1` | Deterministic splits for mean±std summary logging |
| `-p, --portion` | `1.0` | Fraction of XYZ files to process |
| `--filter` / `--filtered-output` | None | Keep only structures whose column is truthy (e.g. `--filter valid_connected`), from any metric set. Writes an XYZ directory, or an ASE `.db` when the input was a database. |
| `--train-smiles` | None | Reference SMILES (`.txt` one per line, or `.csv`) to score novelty against; without it novelty is reported as `n/a` |
| `--receptor` | None | Protein receptor for `sbdd`: a `.pdbqt`, or a `.pdb` that meeko prepares |
| `--ref-ligand` | None | Reference ligand `.sdf`; its own affinity becomes the bar for `high_affinity` |
| `--dock-mode` | `dock` | `score` (in place) / `min` (+ local optimisation) / `dock` (full redock) |
| `--rmsd-threshold` | `0.5` | `conformer`: RMSD cutoff (Å) for the coverage metric |
| `-c, --charge` / `-l, --level` / `--xtb-timeout` | `0` / `gfn2` / `120` | `conformer`: xTB settings (`gfn1`, `gfn2`, `gfn-ff`) for the strain column (ignored when `xtb` is not installed) |
| `--exhaustiveness` | `8` | Vina search effort for `--dock-mode dock` |
| `-r, --reference-mol` / `--mol-idx` | None / `0` | Reference `.pkl`/`.sdf` (and index) for `similarity3d`; `--mol-idx -1` picks a random reference per molecule |
| `--rdkit-rmsd` / `--rmsd-n-conf` | off / `20` | `druglike`: RMSD of the pose against UFF-optimised RDKit conformers (slow) |
| `--skip-atoms` | — | Atom indices to skip in validation |
| `-t, --timeout` | `10` | Timeout per xyz2mol conversion (s) |

### What `druglike` and `similarity3d` report

These two were one set called `shepherd` until they were split, because they
answer different questions and need different inputs.

`druglike` needs nothing but the structures:

| Column | Meaning |
|--------|---------|
| `QED`, `SA_score`, `LogP`, `fsp3`, `MW`, `HBD`, `HBA` | standard RDKit descriptors |
| `lipinski` | how many of the five Lipinski rules the molecule obeys, 0–5 |
| `pains_pass` | free of PAINS-A alerts |
| `ring_filter_pass` | no non-aromatic ring larger than 6 |
| `n_rings`, `n_aromatic_rings`, `n_aliphatic_rings` | ring counts |
| `ring_size_3` … `ring_size_9` | per molecule a boolean; the summary reports the **fraction of molecules containing** each size, which is the form the SBDD papers print |
| `rdkit_rmsd_min` / `_median` / `_max` | only with `--rdkit-rmsd`; embeds `--rmsd-n-conf` conformers per molecule, so it is far slower than the rest |

`similarity3d` needs `--reference-mol` and reports `shape_sim`, `esp_sim` and
`pharm_sim` — Gaussian-overlap scores after alignment.

> **Reproducibility:** `shape_sim` and `esp_sim` are **not deterministic**. The
> molecular surface is sampled randomly and the overlay uses 45 random restarts,
> so re-running the same input moves them by up to ~0.05. Compare them within a
> run, and treat small differences between runs as noise. `pharm_sim` is
> deterministic.

> **Migration:** `--metrics shepherd` no longer exists. Use `--metrics druglike`
> for the descriptors and `--metrics similarity3d` for the reference
> comparison. `--metrics all` runs `druglike` always, and `similarity3d` only
> when `--reference-mol` is given.

---

### What `sbdd` reports

Binding affinity for pocket-conditioned models, the numbers the SBDD
literature quotes. Requires the `[sbdd]` extra (`pip install
'molcraftdiffusion[sbdd]'`).

```bash
MolCraftDiff analyze metrics gen_xyz/ --metrics sbdd \
    --receptor pocket.pdbqt --ref-ligand reference.sdf
```

| Column / metric | Meaning |
|-----------------|---------|
| `vina_score` | Affinity of the generated pose exactly as produced, no relaxation |
| `vina_min` | After local minimisation in the pocket |
| `vina_dock` | After a full redock — the number most papers report |
| `high_affinity` | Fraction of molecules beating `--ref-ligand`'s own affinity |
| `success_rate` | QED > 0.25 ∧ normalised SA `(10 − SA_score)/9 > 0.59` ∧ Vina affinity < −8.18 (uses `vina_dock`, `vina_min`, or `vina_score` according to `--dock-mode`) |

The search box is centred on each molecule's own bounding box plus a 5 Å
buffer, matching the reference implementations — generated ligands already sit
in the pocket frame.

Two things worth knowing:

* **Poses are perceived with OpenBabel, not xyz2mol.** xyz2mol returns a
  topology with no conformer, which would silently discard the coordinates the
  model generated. Structures that cannot be perceived, that lose their
  conformer, or that come back as several fragments are reported with an
  `error` and no affinity rather than being skipped silently — check `n_scored`
  in the summary against your input count.
* `sbdd` is **not** part of `--metrics all`, because it needs a receptor and
  costs seconds per molecule (`--dock-mode score` is far cheaper than `dock`).
* It reads only an XYZ directory or an ASE `.db`. For an SDF or a SMILES
  library, use `analyze dock` (Part 3).

---

## Part 3: Dock — Library Docking, Pose Recovery and Enrichment

Dock molecules that did **not** come from a pocket-conditioned model into one
fixed pocket box. Needs the `[sbdd]` extra (`vina` + `meeko` + `gemmi`).

```bash
MolCraftDiff analyze dock --receptor receptor.pdb \
    --box-ref-ligand crystal.sdf \
    --actives actives.smi --decoys decoys.smi
```

### Why the box matters

`--metrics sbdd` boxes each molecule on its own coordinates, which is correct
for a generated ligand already posed in the pocket. A molecule embedded from
SMILES sits at an arbitrary origin, so that box would chase the ligand instead
of staying on the site. Pin it one of two ways:

| Option | Use |
|--------|-----|
| `--box-ref-ligand crystal.sdf` | **Recommended.** Box = the crystal ligand's extent + 5 Å buffer |
| `--box-center X Y Z` + `--box-size X Y Z` | Explicit box, when there is no reference ligand |

Omit both and each molecule is boxed on its own coordinates; the command logs
a warning, because that is almost never what you want here.

### Input

| Option | Label | Accepts |
|--------|-------|---------|
| `--ligands` | none | `.sdf`, `.smi`, `.txt`, `.smiles`, `.ism`, `.csv` |
| `--actives` | 1 | same |
| `--decoys` | 0 | same |

All three are repeatable. Labels come from **which file** a molecule was in —
no join and no SMILES matching, because that is how DUD-E and LIT-PCBA ship.
SDF records keep their crystal coordinates; SMILES are embedded with ETKDGv3,
the same recipe `utils/chem/conformer_pool` uses. A molecule that cannot be parsed
or embedded is reported with an `error` rather than dropped.

### Pose recovery

Pass `--rmsd-ref` a known crystal pose and three columns appear:

| Column | Meaning |
|--------|---------|
| `rmsd_top` | RMSD of the pose Vina scored **best** |
| `rmsd_best` | RMSD of the **closest** pose at any rank |
| `rmsd_best_rank` | Which rank that closest pose was at |

**Read `rmsd_top` and `rmsd_best` against each other.** A tool that finds the
right pose but ranks it fourth passes on `rmsd_best` and fails on `rmsd_top`,
and only `rmsd_top` is available on a real screen where the answer is unknown.
Under 2 Å is the field's conventional "same pose" bar; the summary reports
`rmsd_top_under_2A` and `rmsd_best_under_2A` as fractions.

Self-docking — redocking a crystal ligand into its own receptor — is the
standard sanity check, since the answer is known in advance:

```bash
MolCraftDiff analyze dock --receptor receptor.pdb \
    --ligands ligand.sdf --rmsd-ref ligand.sdf \
    --n-poses 5 --default-altloc A
```

### Enrichment

With `--actives`/`--decoys`, the summary adds:

| Metric | Meaning |
|--------|---------|
| `roc_auc` | Ranking quality over the whole library; 0.5 is random |
| `ef_1pct`, `ef_5pct` | Enrichment factor: how many more actives in the top 1% / 5% than chance gives |
| `log_auc` | Adjusted LogAUC: early enrichment on a log-scaled x axis (see below) |
| `n_actives`, `n_decoys` | What the above was computed on |

Returns nothing rather than a fabricated 0.5 when either class is empty.
Scores are negated internally because Vina affinities are lower-is-better.

`log_auc` is computed by `dock_library.log_auc(scores, labels, lam=0.001)`.
Sort the library by score, let $x$ be the fraction of the library screened and $y$ the fraction of actives found, then integrate $y$ against $\log_{10}(x)$ from `lam` to 1. The log scale weights the first few percent of the list far more than the rest. The integral is divided by $\log_{10}(1/\text{lam})$ and the value for a random ranking (`0.14462` at `lam = 0.001`) is subtracted, so random scores `0`, a perfect ranking about `0.855`, and the worst possible about `-0.145`. With fewer than 1,000 molecules a warning is logged and `lam` is set to `1/n`. `NaN` is returned, with a message, when there are no actives.

### Options

| Option | Default | Meaning |
|--------|---------|---------|
| `--receptor` | required | `.pdbqt`, or a `.pdb` that meeko prepares |
| `--mode` | `dock` | `score` (in place) / `min` (local opt) / `dock` (full search) |
| `--exhaustiveness` | `8` | Vina search effort |
| `--n-poses` | `1` | Poses kept per molecule; `> 1` forces a full dock |
| `--save-poses` | off | Write docked pose SDF files into `--out-dir` |
| `--rmsd-ref` | None | Crystal pose SDF for pose recovery |
| `--seed` | `42` | Vina seed — docking is stochastic; vary it to size the noise |
| `--default-altloc` | None | Altloc to keep, e.g. `A`, when the PDB has alternates |
| `--allow-bad-res` | off | Let meeko accept residues that don't match its templates |
| `--out-dir` | next to receptor | Where prepared `.pdbqt` and saved poses are written |
| `--output` / `-o` | `dock_library.csv` | Output CSV; summary JSON lands beside it |

### Two things that will bite

* **Real PDB files fail receptor prep without `--default-altloc`.** meeko refuses to guess between alternate conformations and errors with the list of offending residues. Pass `--default-altloc A` to take the first everywhere — but check whether any of those residues is near your site before accepting that choice silently.
* **One molecule per Vina invocation, no batch parallelism.** Measured on 32 cores: ~330–840 molecules/hour at `--mode dock` depending on ligand size, and ~4,000/hour at `--mode score`. `score` and `min` evaluate a ligand where it already sits, so they apply only to molecules posed in the pocket frame (generated ones). A library embedded from SMILES sits at the origin, Vina rejects it as outside the grid box, and `dock` is the only mode that works.

### Bias check with `analyze bias`

A docking score tends to reward big, oily molecules because they touch more of
the pocket, whether or not they bind. If the top-ranked molecules are simply
the largest ones, the ranking says little about the target. `analyze bias`
reads the CSV that `dock` wrote and measures this. It needs no Vina; it runs
on the CSV alone. Terms: *heavy atoms* are the non-hydrogen atoms, a size
measure; *logP* is how oily a molecule is (RDKit Crippen estimate); *formal
charge* is the sum of the +/- charges in the SMILES; *Spearman* is a rank
correlation that ignores outliers, *Pearson* is the ordinary linear one.

```bash
MolCraftDiff analyze bias dock_library.csv
MolCraftDiff analyze bias out/full_0.csv out/full_1.csv --top 10 --top 174 --out-dir bias/
MolCraftDiff analyze bias out.csv --labels master.csv --id-col cache_id --label-col hit29
```

Input: one or more CSVs with `name`, `smiles` and the score column
(`vina_dock`, lower is better). Other columns are ignored. Rows with a missing
or non-numeric score are dropped, a repeated `name` keeps its lowest score, an
unparseable SMILES is dropped, and each count is logged. For salts the largest
piece (by heavy atoms) is measured, so `[Na+].CC(=O)[O-]` is 4 heavy atoms,
charge -1. Under 20 scored molecules it logs "too few for a correlation" and
stops.

What it reports:

| Section | Meaning |
|---------|---------|
| Score vs property | Spearman and Pearson of score against heavy atoms, logP and charge, each with a 95% bootstrap interval (2,000 resamples, seed 0). A negative value means bigger or oilier molecules score better. If over 90% of the pool is uncharged it says charge is nearly constant and uninformative |
| Top-k vs pool | For each k (default 10 and 1% of the pool, at least 10): the top-k mean, the pool mean and median, the difference, and a one-sided permutation p-value (20,000 random k-subsets, seed 0; the share of random picks at least as extreme). Also the share of top-k molecules that are charged. A k above half the pool is skipped |
| Hits vs pool | With `--labels`: the same comparison for the known hits, joined on `name` |

A warning is logged when the top-k mean is more than `--sd-flag` pool standard
deviations above the pool mean (default 0.5) and the permutation p is below
0.01, for heavy atoms or logP; when the charged share differs from the pool's
by more than 20 percentage points; and when `|Spearman|` of score against heavy atoms or logP exceeds `0.5`. The 0.5 SD cut-off is a conventional "medium effect"
default, not calibrated on this domain. The command is a diagnostic and never
exits non-zero. A biased library makes the pool itself biased, so the
comparison is only as good as the pool.

| Option | Default | Meaning |
|--------|---------|---------|
| `INPUTS` | required | One or more `dock` CSVs |
| `--labels` | None | CSV of known hits; adds the hits-vs-pool section |
| `--id-col` / `--label-col` | `name` / `label` | Columns of the `--labels` file; a label above 0 is a hit |
| `--score-col` | `vina_dock` | Score column, lower is better |
| `--top` | 10 and 1% of pool | Top-k to test; repeatable |
| `--sd-flag` | 0.5 | Warning threshold in pool standard deviations |
| `--out-dir` | None | Writes `property_bias_correlations.csv`, `property_bias_topk.csv` (also holds the hits rows) and `property_bias_props.csv` (one row per molecule). Nothing is written without it |

---

## Part 4: Conformer Metrics (paired generated-vs-reference)

`--metrics conformer` is the home for every metric that needs a **pair** of
structures — a generated one and the reference it should correspond to. It
replaces the old `analyze compare` command and the removed `--check-strain`
flag.

It is **exclusive**: it is not part of `--metrics all`, because a plain
directory of samples has no reference to pair against.

### Two accepted input layouts

**1. SDF pairs** — what conformer generation writes:

```
generated_conformers/
  conformers.csv
  mol_0000/{conformers.sdf, reference.sdf, conformer_000.xyz, ...}
```

```bash
MolCraftDiff generate my_conformer_config.yaml
MolCraftDiff analyze metrics generated_conformers/ --metrics conformer
```

Both molecules of a pair are built from the same molecular graph, so atom and
bond ordering match — which is what makes stereochemistry comparable. This
layout is never routed through xyz2mol/OpenBabel: re-perceiving bonds from
coordinates would destroy the stereochemistry being measured.

**2. xyz + optimised** — the layout Part 1 produces:

```bash
MolCraftDiff analyze optimize gen_xyz/
MolCraftDiff analyze metrics gen_xyz/ --metrics conformer
```

Here each structure is perceived from coordinates independently, so atom
ordering is not guaranteed to agree and **stereo columns are not emitted**
(the run logs the reason).

### Computed metrics

| Column | Meaning |
|--------|---------|
| `rs_ok`, `ez_ok`, `n_stereocentres`, `n_stereobonds` | Stereochemistry preserved vs the reference (layout 1 only). All-or-nothing per molecule; the reference's **full enantiomer counts as correct**, matching the convention the conformer literature reports. `None` when the reference has no stereochemistry of that kind — never 0. |
| `rmsd` | Heavy-atom symmetry-corrected RMSD: read from `conformers.csv` in layout 1 (SDF pairs), or computed directly between unoptimised and `*_opt.xyz` pairs in layout 2 |
| `bond_length_mean`, `bond_angle_mean`, `torsion_angle_mean` | Mean paired deviation, weighted across bond/angle/torsion types |
| `mmff_strain_kcal` | MMFF94 energy drop on relaxation — always available |
| `xtb_strain_kcal` | Same at the xTB level (layout 1 only when `xtb` is on `PATH`; `None` in layout 2, where `energy_diff_kcal` reports the paired energy difference) |

### Output

`conformer_metrics.csv` (one row per conformer) plus a `conformer_metrics_summary.json` with `rs_score`, `ez_score`, `n_rs_scored`, `n_ez_scored`, `n_skipped`, `rmsd_median`, `rmsd_best_per_mol_mean`, `coverage_at_threshold`, and geometry / strain means and medians.

---

## Part 5: XYZ to SMILES Conversion

Convert 3D XYZ files to 2D SMILES and extract molecular fingerprints.

### Usage

```bash
MolCraftDiff analyze xyz2mol gen_xyz/ --bits 2048
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-i, --input-csv` | None | Optional CSV of pre-filtered filenames to convert |
| `-l, --label` | None | Optional label prefix for output tracking |
| `-t, --timeout` | `30` | Per-molecule conversion timeout (s) |
| `-b, --bits` | `2048` | Morgan fingerprint length |
| `-v, --verbose` | False | Verbose per-file logging |

### Output Files (in `xyz_dir/2d_reprs/`)

| File | Description |
|------|-------------|
| `smiles_processed.csv` | Filename → SMILES mapping |
| `smiles_cleaned.txt` | Deduplicated valid SMILES list |
| `fingerprints.npy` | Morgan fingerprints array |
| `scaffolds.txt` | Murcko scaffolds |
| `substructures.json` | Substructure counts |

---

## Part 6: xTB Electronic Properties

Compute quantum-chemical descriptors at GFN1/GFN2-xTB level via `xtb-python` (`conda install -c conda-forge xtb-python`) or at PTB level via the `xtb` binary. Accepts an XYZ directory or an ASE `.db`.

### Usage

```bash
# Basic energy properties (HOMO, LUMO, gap)
MolCraftDiff analyze xtb-electronic gen_xyz/ -p energy

# Multiple groups with implicit ALPB solvation and JSON output
MolCraftDiff analyze xtb-electronic gen_xyz/ -p energy -p dipole --solvent water -f json -o results.json

# All properties written to an ASE database (or annotate an input .db in place with --annotate-db)
MolCraftDiff analyze xtb-electronic gen_xyz/ -p all -f ase -o results.db
```

### Property Groups (`-p / --properties`)

**Molecular-level:**

| Group | Properties |
|-------|------------|
| `energy` | Total energy, HOMO, LUMO, HOMO–LUMO gap |
| `dipole` | Dipole vector and magnitude |
| `reactivity` | Vertical ionisation potential, electron affinity *(GFN1/2 only)* |
| `global` | Electrophilicity, nucleophilicity, chemical potential/hardness *(GFN1/2 only)* |

**Atomic-level:**

| Group | Properties |
|-------|------------|
| `charges` | Mulliken atomic charges |
| `fukui` | Fukui indices ($f^+$, $f^-$, radical, dual) *(GFN1/2 only)* |
| `bond_orders` | Wiberg bond orders |

Pass `-p all` to compute every supported group for the chosen method (`ptb` supports `energy`, `dipole`, `charges`, and `bond_orders`). Use `--solvent <name>` (e.g. `water`, `thf`, `chcl3`) to evaluate the requested groups under ALPB implicit solvation — there is no separate `-p solvation` group.

### Output Formats

| Format | Description |
|--------|-------------|
| `csv` | Molecular-level properties (one row per molecule) |
| `json` | Full data including atomic-level properties |
| `ase` | ASE database with properties in `atoms.info`/`atoms.arrays` |
| `all` | Generate all three formats |

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --output` | auto | Output file path or stem |
| `-m, --method` | `2` | xTB method: `1` (GFN1), `2` (GFN2), or `ptb` (PTB) |
| `-c, --charge` | `0` | Molecular charge |
| `--n-unpaired` | `0` | Number of unpaired electrons |
| `--auto-charge` | False | For PTB neutral singlets with odd electrons, infer ±1 charge from the XYZ |
| `-s, --solvent` | None | ALPB implicit solvent applied to the xTB calculation (e.g. `water`, `thf`, `chcl3`) |
| `-p, --properties` | `energy` | Repeatable property group(s): `energy`, `dipole`, `reactivity`, `global`, `charges`, `fukui`, `bond_orders`, `all` |
| `-f, --format` | `csv` | Output format: `csv`, `json`, `ase`, `all` |
| `--annotate-db` | False | For ASE `.db` input, annotate input rows in place with `xtb_*` results |
| `-j, --n-jobs` | `1` | Parallel workers |
| `-t, --timeout` | `120` | Timeout per molecule (s) |
| `-v, --verbose` | False | Verbose logging |

*(Note: `--corrected/--no-corrected` is accepted for backwards CLI compatibility and has no effect.)*

---

## Part 7: Featurise — Fixed-Size Molecular Vectors

Convert a directory of structure files (`.xyz`, `.extxyz`, `.sdf`, `.mol`, `.mol2`, `.pdb`, `.cif`, `.traj`) into a fixed-size feature matrix for downstream machine learning (clustering, regression, dimensionality reduction, etc.).

### Common Options

| Option | Default | Description |
|--------|---------|-------------|
| `-b, --backend` | `soap` | Embedding backend: `soap`, `uma`, or `ssl3d` |
| `-o, --output` | `<input_dir>/features` | Output stem (writes `.npy`, `.csv`, `_meta.json`) |
| `-r, --recursive` | False | Recursively scan subdirectories for structure files |

Three backends are available:

| Backend | Description | GPU needed |
|---------|-------------|-----------|
| `soap` | SOAP descriptor via dscribe | No |
| `uma` | UMA backbone embeddings from pretrained fairchem model | Optional |
| `ssl3d` | Embeddings from a trained SSL3D checkpoint | Optional |

### Usage

```bash
# SOAP (default) — uses the built-in species list
MolCraftDiff analyze featurize gen_xyz/

# SOAP — auto-detect species from the files
MolCraftDiff analyze featurize gen_xyz/ --autodetect

# SOAP — specify species explicitly
MolCraftDiff analyze featurize gen_xyz/ --species C --species H --species N --species O

# SOAP — custom descriptor parameters
MolCraftDiff analyze featurize gen_xyz/ --n-max 12 --l-max 9 --r-cut 8.0

# UMA — CPU inference
MolCraftDiff analyze featurize gen_xyz/ --backend uma --device cpu

# UMA — GPU inference with custom checkpoint
MolCraftDiff analyze featurize gen_xyz/ --backend uma --device cuda \
    --checkpoint training_outputs/uma-s-1p2.pt

# UMA — all spherical components (higher-dimensional embedding)
MolCraftDiff analyze featurize gen_xyz/ --backend uma --all-components

# SSL3D — use a trained SSL3D checkpoint
MolCraftDiff analyze featurize gen_xyz/ --backend ssl3d \
    --ssl3d-checkpoint runs/last.ckpt --device cuda
```

### SOAP Options

| Option | Default | Description |
|--------|---------|-------------|
| `--autodetect` | False | Detect element species from files (overrides `--species`) |
| `--species` | See below | Element symbols; repeatable: `--species C --species H` |
| `--r-cut` | `6.0` | Cutoff radius in Å |
| `--n-max` | `8` | Radial basis functions |
| `--l-max` | `6` | Angular basis functions |
| `--sigma` | `0.1` | Gaussian smearing width |
| `--pooling` | `mean` | Atom pooling mode: `mean` or `sum` |
| `--soap-jobs` | `1` | Parallel workers |

**Default species list:**
`H B C N O F Al Si P S Cl As Se Br I Hg Bi`

Elements found in the files that are not in the species list are added automatically
with a warning, so the run never fails silently on unseen atoms.

### UMA Options

| Option | Default | Description |
|--------|---------|-------------|
| `--checkpoint` | `training_outputs/uma-s-1p2.pt` | Path to UMA checkpoint `.pt` file |
| `--task-name` | `omol` | UMA task name |
| `--device` | auto | `cuda` or `cpu` |
| `--batch-size` | `8` | Molecules per UMA forward pass |
| `--charge` | `0` | Total molecular charge applied to all structures |
| `--spin` | `1` | Spin multiplicity applied to all structures |
| `--all-components` | False | Use all spherical components instead of L=0 scalars only |
| `--pooling` | `mean` | Atom pooling mode: `mean` or `sum` |

The UMA backend requires the vendored fairchem source tree at `<repo_root>/fairchem/src`.
If it is not found, clone it with:

```bash
git clone https://github.com/pregHosh/fairchem fairchem
```

Then run from the repository root, or set:
```bash
export MOLCRAFT_REPO_ROOT=/path/to/MolCraftDiffusion
```

### SSL3D Options

| Option | Default | Description |
|--------|---------|-------------|
| `--ssl3d-checkpoint` | None | Required path to a trained SSL3D `.ckpt` or `.pkl` checkpoint |
| `--edge-radius` | `5.0` | Radius graph cutoff in Å |
| `--device` | auto | `cuda` or `cpu` |
| `--batch-size` | `8` | Molecules per SSL3D forward pass |
| `--pooling` | `mean` | Atom pooling mode: `mean` or `sum` |

### Output Files

Three files are written to the output stem (default: `input_dir/features`):

| File | Content |
|------|---------|
| `features.npy` | `(N, D)` float32 feature matrix |
| `features.csv` | Row index → source file + frame mapping |
| `features_meta.json` | Backend, all parameters, feature dim, timestamp |

```bash
# Custom output stem
MolCraftDiff analyze featurize gen_xyz/ -o results/soap_features
# writes: results/soap_features.npy / .csv / _meta.json
```

### Loading the Output

```python
import numpy as np
import pandas as pd

features = np.load("gen_xyz/features.npy")        # (N, D) float32
index    = pd.read_csv("gen_xyz/features.csv")    # maps row → file/frame

print(features.shape)   # e.g. (160, 81396) for SOAP, (160, 128) for UMA
```

### Python API

```python
from MolecularDiffusion.runmodes.analyze.featurize import run_featurize

# SOAP
features = run_featurize(
    input_dir="gen_xyz/",
    backend="soap",
    output_path="gen_xyz/soap_features",
    n_max=12,
    l_max=9,
)

# UMA — pass a pre-loaded list of ASE Atoms directly
from MolecularDiffusion.runmodes.analyze.uma_embeddings import get_uma_molecule_embeddings
from ase.io import read

atoms_list = [read("gen_xyz/molecule_0000.xyz"), read("gen_xyz/molecule_0001.xyz")]
results = get_uma_molecule_embeddings(
    source=atoms_list,
    checkpoint_path="training_outputs/uma-s-1p2.pt",
    device="cpu",
    charge=0,
    spin=1,
)
mol_emb = results[0]["molecule_embedding"]   # torch.Tensor, shape (128,)
node_emb = results[0]["node_embedding"]      # torch.Tensor, shape (n_atoms, 128)
```

---

## Example Workflow

A typical post-generation analysis workflow:

```bash
# 1. Generate molecules
MolCraftDiff generate gen_config.yaml

# 2. Optimise geometries
MolCraftDiff analyze optimize gen_xyz/ -l gfn2 -o gen_xyz/optimized_xyz

# 3. Compute validity metrics
MolCraftDiff analyze metrics gen_xyz/optimized_xyz -o metrics.csv

# 4. Paired generated-vs-optimised metrics
MolCraftDiff analyze metrics gen_xyz/ --metrics conformer

# 5. Convert to SMILES for downstream analysis
MolCraftDiff analyze xyz2mol gen_xyz/optimized_xyz

# 6. Compute electronic properties
MolCraftDiff analyze xtb-electronic gen_xyz/optimized_xyz -p all -f ase -o electronic.db

# 7. Featurise for downstream ML (SOAP)
MolCraftDiff analyze featurize gen_xyz/optimized_xyz -o gen_xyz/soap_features

# 7b. Or use UMA embeddings (requires fairchem checkout + checkpoint)
MolCraftDiff analyze featurize gen_xyz/optimized_xyz --backend uma --device cuda \
    -o gen_xyz/uma_features

# 7c. Or use SSL3D embeddings from a trained SSL3D checkpoint
MolCraftDiff analyze featurize gen_xyz/optimized_xyz --backend ssl3d \
    --ssl3d-checkpoint runs/last.ckpt -o gen_xyz/ssl3d_features
```

---

## Python API

The analysis functions are also available programmatically:

```python
from MolecularDiffusion.runmodes.analyze import (
    optimize_molecule,
    get_xtb_optimized_xyz,
    compute_xtb_electronic,
    batch_xtb_electronic,
    run_xyz2mol,
)
from MolecularDiffusion.runmodes.analyze.conformer_metrics import (
    compute_conformer_metrics,
)
from MolecularDiffusion.runmodes.analyze.featurize import run_featurize
from MolecularDiffusion.runmodes.analyze.uma_embeddings import get_uma_molecule_embeddings

# Compute electronic properties for single file
result = compute_xtb_electronic(
    "molecule.xyz",
    method=2,
    properties=["energy", "charges"]
)
print(result["homo"], result["lumo"])

# Batch processing
df = batch_xtb_electronic(
    input_dir="gen_xyz/",
    output_path="results.csv",
    output_format="csv",
    properties=["energy", "reactivity"],
)
```

## Verify the Result

For every analysis command, compare the reported processed count with the number of eligible input structures. Inspect missing values and per-file failures before using aggregate metrics or feature arrays downstream.

## Troubleshooting

- Use `MolCraftDiff analyze <subcommand> --help` to confirm optional dependencies and accepted formats.
- Conversion failures often indicate unsupported elements, invalid coordinates, or disconnected structures.
- xTB-backed commands require the xTB executable to be available in the active environment.
