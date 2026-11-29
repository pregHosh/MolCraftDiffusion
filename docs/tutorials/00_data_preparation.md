# Tutorial 0: Data Preparation & Management

> **Prerequisites:** [Installation](../installation.md) · **You'll learn:** compiling, importing (`graph3d`), featurising, and augmenting datasets, then loading `pointcloud`, `pyg`, or `graph3d` data into training · **Next:** [Tutorial 1 — Training a Diffusion Model](01_training_diffusion.md)

## At a Glance

| | |
| :--- | :--- |
| **Objective** | Convert raw molecular structures into a reusable training dataset. |
| **You need** | XYZ/SDF files, NumPy coordinate arrays, raw QM9/GEOM corpora, or an existing ASE database. |
| **Main command** | `MolCraftDiff data prepare compile ...` / `MolCraftDiff data import-graph3d ...` |
| **Success looks like** | A readable ASE database and a `DataModule` configuration that loads it cleanly without discarding samples. |

This tutorial covers the data pipeline in MolCraftDiffusion — from raw 3D structures to training-ready datasets:

1. **CLI Data Operations (`MolCraftDiff data`)**: Compile, import explicit-bond `graph3d` databases, featurise, augment, and manage ASE databases.
2. **Loading Data for Training (`DataModule`)**: Wire `pointcloud`, `pyg`, and `graph3d` corpora into Hydra configs.

---

## Part 1: Data Preparation via CLI

The `MolCraftDiff data` command group has three subgroups (`prepare`, `augment`, `ase-ops`) and two direct commands (`featurize`, `import-graph3d`).

### 1. Preparation (`prepare`)

Compile raw `.xyz` files or NumPy arrays into a single ASE database:

```bash
# From a directory of .xyz files (with optional metadata CSV)
MolCraftDiff data prepare compile -s xyz_dir/ -d dataset.db -c metadata.csv

# From NumPy arrays with a metadata CSV
MolCraftDiff data prepare compile -s coords.npy -n natoms.npy -c metadata.csv -d dataset.db
```

Add one or more metadata tags (e.g. project or subset labels) to an ASE database:

```bash
MolCraftDiff data prepare annotate -d dataset.db -t group -v training
```

Generate RDKit mol blocks, SMILES, SDF output, and SA/SC scores for downstream featurisation or filtering:

```bash
# From an ASE database
MolCraftDiff data prepare generate-blocks -s dataset.db --method hybrid

# From XYZ or NPY sources, write an SDF output alongside
MolCraftDiff data prepare generate-blocks -s xyz_dir/ --sdf molecules.sdf --method xyz2mol
```

### 2. Explicit-Bond Graph3D Import (`import-graph3d`)

Bond-generating 3D models (`MiDi`, `FlowMol3`, `JODO`, `Morph`) train on `graph3d` databases that store explicit 5-class bonds (`0=none, 1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=AROMATIC`) and raw signed formal charges:

```bash
# Import QM9 or GEOM-Drugs raw SDF/pickle files into a canonical graph3d ASE database
MolCraftDiff data import-graph3d qm9 /path/to/qm9_raw data/qm9_graph3d.db
MolCraftDiff data import-graph3d geom /path/to/geom_raw data/geom_graph3d.db --max-conformers 5
```

### 3. Featurisation (`featurize`)

Precompute fixed-length dataset descriptors (`.npy` or `.safetensors`) for offline analysis or guidance (for post-generation embeddings with SOAP, UMA, or SSL3D, see `MolCraftDiff analyze featurize` in [Tutorial 9](09_analyze.md)):

```bash
# Morgan fingerprints (requires RDKit SMILES conversion)
MolCraftDiff data featurize -m morgan -i dataset.db -o features/ --radius 2 --nbits 2048 --format npy

# SOAP descriptors
MolCraftDiff data featurize -m soap -i xyz_dir/ -o features/ --rcut 5.0 --nmax 8 --lmax 6 --readout mean
```

### 4. Data Augmentation (`augment`)

Increase dataset diversity or balance size distributions:

```bash
# Charge/protonation augmentation: randomly add/remove hydrogens (pass --db for ASE DB inputs)
MolCraftDiff data augment charge -i dataset.db -o augmented.db --max-h 1 --db

# Coordinate distortion: add Gaussian noise (works on XYZ directories or ASE .db; optionally freeze indices)
MolCraftDiff data augment distortion -i xyz_dir/ -o noisy_xyz/ --sigma 0.1 --freeze 0 1 2

# Size balancing: resample an ASE database towards a target atom-count distribution
MolCraftDiff data augment size -i dataset.db -o size_balanced.db --s-start 60 --s-end 120
```

### 5. ASE Database Operations (`ase-ops`)

Manage, inspect, clean, split, sample, and rename compiled datasets:

```bash
# Merge multiple DBs (--verify checks mol_block by default; pass --no-verify for plain coordinate DBs)
MolCraftDiff data ase-ops merge -i db_dir/ -o merged.db --recursive --no-verify

# Inspect property distributions, check NaNs/outliers, and optionally write a cleaned DB
MolCraftDiff data ase-ops inspect -d dataset.db --limit 10 --output plots/ \
    --check-nan --detect-outliers --clean-db cleaned.db

# Split a DB into N shards
MolCraftDiff data ase-ops split -d dataset.db -o splits/ --n 5

# Sample a subset by fraction, count, or atom-count range (export to db, xyz, or npy)
MolCraftDiff data ase-ops sample -i dataset.db -o subset.db --fraction 0.1 --seed 42
MolCraftDiff data ase-ops sample -i dataset.db -o subset_xyz/ --format xyz --number 100
MolCraftDiff data ase-ops sample -i dataset.db -o subset_npy/ --format npy --number 100

# Rename a stored row attribute
MolCraftDiff data ase-ops rename -d dataset.db --old old_property --new new_property
```

Use `MolCraftDiff data <command> --help` for the full option list of any subcommand.

---

## Part 2: Loading Data for Training (`DataModule`)

Once your dataset is ready, wire it into your experiment YAML via `defaults: - data: mol_dataset`.

### 1. Supported Input Formats

The core `DataModule` selects the loader automatically from the paths you set:

1. **ASE Database / LMDB (Recommended)** — `data.ase_db_path` accepts a single `.db` or `.aselmdb` file, or a directory containing `.db`/`.aselmdb` files. Works with `pointcloud`, `pyg`, and `graph3d`.
2. **CSV + XYZ** — `data.filename` + `data.xyz_dir`. Works with `pointcloud` and `pyg`.
3. **CSV + NPY** — `data.filename` + `.npy` coordinate arrays. Supported for `pointcloud` only (`pyg` and `graph3d` require ASE DB or CSV+XYZ).

### 2. Data Representations (`data.data_type`)

:::{figure} ../asset/figures/data_representations.png
:alt: Native 3D data representations in MolCraftDiffusion
:class: mc-figure

How MolCraftDiffusion represents the same 3D chemistry across `pointcloud`, `pyg` (spatial radius graph), and `graph3d` (explicit 5-class bonds + formal charges).
:::

Choose the representation required by your model family:

| `data.data_type` | Dataset class | What it provides | Used by |
| :--- | :--- | :--- | :--- |
| `pointcloud` *(default)* | `PointCloudDataset` | Dense padded tensors (`coords`, `node_mask`, `node_feature`, `charges`, `natoms`) | Standard EDM (`diffusion`), TABASCO, GeoLDM, ADiT |
| `pyg` | `GraphDataset` | PyG `Data` graphs with spatial `edge_index` (radius / k-NN / fully connected) | PyG EDM & Flow Matching (`diffusion_pyg_*`, `diffusion_fm_*`), `regression*`, `guidance`, `guidance_esen`, `ssl3d_*` |
| `graph3d` | `Graph3DDataset` | Explicit 5-class bonds (`bond_index`, `bond_type`) + raw signed formal charges (`fc`), plus `graph3d_stats` | MiDi, FlowMol3 (`diffusion_flowmol_graph3d`), JODO, Morph |

**Specialised data paths:**

- **Paired conditional / reaction / synthesis tasks:** SBDD (`diffsbdd`, `pmdm`, `apo2mol`, ...), transition states (`reactot`, `oareactdiff`, `goflow`), and route-based generators (`syncogen`) define dedicated DataModules under `configs/data/` and `configs/examples/`.

### 3. Node Featurisation (`pointcloud` & `pyg`)

Four independent mechanisms control node features — do not conflate them:

- **One-hot atom types** — `use_ohe_feature: true` (plus `allow_unknown: true` to reserve an unknown-element class).
- **Geometric features** — set `node_feature_choice` to a **string**: either an intuitive alias (`topological`, `geometric`, `geometric_full`, `geometric_fast`, `geometric_hybrid`) or a legacy name (`atom_topological`, `atom_geom`, `atom_geom_v2`, `atom_geom_v2_trun`, `atom_geom_opt`, `atom_geom_compact`). Computed from 3D coordinates on all loaders.
- **RDKit scalar features** — set `node_feature_choice` to a **list** of feature names chosen from `[degree, formal_charge, hybridization, is_aromatic, valence]`. Requires `mol_block` stored in ASE `row.data` (generated by `prepare generate-blocks`).
- **Custom per-atom arrays from ASE DB** — set `use_row_data_features: true` to append precomputed `row.data["node_features"]` arrays of shape `(n_nodes, D)` (used e.g. by `ligandiff`).

### 4. Example Data Configuration

Always inherit `data: mol_dataset` in `defaults:` and override only what changes. Pick the tab matching your model's representation:

::::{tab-set}

:::{tab-item} Pointcloud (`pointcloud`)
```yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion
  - engine: lightning
  - logger: default
  - trainer: default
  - _self_

data:
  ase_db_path: data/augmented.db
  dataset_name: my_augmented_dataset   # Unique name for the cached .pt file
  data_type: pointcloud
  use_ohe_feature: true
  node_feature_choice: geometric_fast  # or a list e.g. [degree, formal_charge]
  atom_vocab: [H, C, N, O, F]
  max_atom: 29
  batch_size: 64
  train_ratio: 0.8
  # use_stored_split: true             # Honour pre-labelled train/val/test rows
  # stratify_by: my_class_col          # Optional condition-stratified sampling
```
:::

:::{tab-item} Spatial Graph (`pyg`)
```yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion_fm_egcl           # or: regression / guidance / diffusion_pyg_egcl
  - engine: lightning
  - logger: default
  - trainer: default
  - _self_

data:
  ase_db_path: data/augmented.db
  dataset_name: my_augmented_pyg       # Keep distinct from pointcloud cache names
  data_type: pyg
  use_ohe_feature: true
  node_feature_choice: geometric_fast
  atom_vocab: [H, C, N, O, F]
  max_atom: 29
  batch_size: 64
  train_ratio: 0.8
```
:::

:::{tab-item} Explicit-Bond (`graph3d`)
```yaml
defaults:
  - data: mol_dataset
  - tasks: diffusion_flowmol_graph3d   # or: diffusion_midi / diffusion_jodo / diffusion_morph
  - engine: lightning
  - logger: default
  - trainer: default
  - _self_

data:
  ase_db_path: data/qm9_graph3d.db
  dataset_name: qm9_graph3d
  data_type: graph3d
  bond_collate: raw                    # 'raw' for PyG Batch (FlowMol3/Morph); 'dense' for MiDi/JODO
  center_coords: true
  kekulize: false                      # Set true for models trained on Kekulé bonds
  use_stored_split: true
  graph3d_stats: true
  batch_size: 64
```
:::

::::

:::{note}
**On caching & large corpora:**
- The first run parses the database and writes `<data.root>/processed_data_<dataset_name>.pt` (or `processed_data_<dataset_name>_graph3d.pt` for `graph3d`). Delete that file or change `data.dataset_name` whenever the source data or feature settings change.
- For corpora too large to hold in RAM, set `data.chunk_size` (e.g. `100000`) to stream chunked shards from `chunks_<tag>/`.
- For large `pyg` datasets, compaction flags (`compact_drop_edge_index`, `compact_pack_ohe`, `compact_int8_z`) reduce memory footprint.
:::

## Verify the Result

Inspect the compiled database before training:

```bash
MolCraftDiff data ase-ops inspect -d dataset.db --limit 5 --check-nan
```

Confirm that representative rows contain the expected atom counts, structures, and target properties. The first training run will then create the processed cache named by `data.dataset_name`.

## Troubleshooting

- If every molecule is discarded, compare `data.atom_vocab`, `data.max_atom`, and `data.with_hydrogen` with the source structures.
- If `ase-ops merge` skips rows from a plain coordinate DB, pass `--no-verify` (by default `--verify` requires stored RDKit `mol_block`s).
- If properties are absent, confirm they are stored in the ASE rows and listed in `tasks.condition_names` or `tasks.task_learn`.
- If changed source data is ignored, set a fresh `data.dataset_name` or delete the existing processed `.pt` cache.
