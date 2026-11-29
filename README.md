<p align="center">
  <img src="./images/logo.png" alt="MolCraftDiffusion" width="460"/>
</p>

<h3 align="center">Modular Platform for 3D Molecular Generation, Property Prediction &amp; Evaluation</h3>

<p align="center">
  <a href="https://pypi.org/project/molcraftdiffusion/"><img src="https://img.shields.io/pypi/v/molcraftdiffusion?color=3A94D8" alt="PyPI"/></a>
  <a href="https://pubs.acs.org/doi/10.1021/jacs.5c19960"><img src="https://img.shields.io/badge/JACS%202026-10.1021%2Fjacs.5c19960-E5534B" alt="JACS Paper"/></a>
  <a href="https://doi.org/10.5281/zenodo.19511401"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.19511401.svg" alt="Zenodo DOI"/></a>
  <a href="https://huggingface.co/pregH/MolecularDiffusion"><img src="https://img.shields.io/badge/Model%20Zoo-HuggingFace-F59E0B" alt="HuggingFace"/></a>
  <a href="https://preghosh.github.io/MolCraftDiffusion/"><img src="https://img.shields.io/badge/Docs-Online-1F9D7A" alt="Docs"/></a>
  <a href="https://github.com/lcmd-epfl/AutomaticMolCraft"><img src="https://img.shields.io/badge/Web%20UI-AutomaticMolCraft-7C3AED" alt="Web UI"/></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#supported-domains--architectures">Architectures</a> &nbsp;·&nbsp;
  <a href="#unified-cli">CLI</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="https://preghosh.github.io/MolCraftDiffusion/tutorials/index.html">Tutorials</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

---

**MolCraftDiffusion** brings **35+ 3D generative and predictive architectures** spanning **8+ computational chemistry domains** behind **one Hydra configuration stack**, **one CLI (`MolCraftDiff`)**, and **one built-in Model Zoo (`MolCraftDiff zoo`)**.

Instead of maintaining a separate repository, data loader, and evaluation script for every paper, models plug into a shared core engine via Hydra `_target_` composition—so switching from de novo 3D diffusion to explicit-bond flow matching, pocket-conditioned drug design, conformer ensembles, or transition-state generation is a single config change. Prefer a browser to the CLI? Try the companion no-code web UI, **[AutomaticMolCraft](https://github.com/lcmd-epfl/AutomaticMolCraft)**.

<p align="center">
  <img src="./images/overview.png" alt="MolCraftDiffusion end-to-end platform architecture" width="960"/>
</p>

---

## Quick Start

### Option A — Generate immediately with the Model Zoo (no training required)

```bash
MolCraftDiff zoo list                                  # browse pretrained weights & datasets
MolCraftDiff zoo fetch --model kgdiff                  # SHA-256 verified download to ~/.cache/molcraft/zoo
MolCraftDiff generate examples/kgdiff_generate.yaml    # runs out of the box from any directory
```

### Option B — Train, steer, and evaluate your own model

```bash
# 1. Prepare raw XYZ structures into an ASE database
MolCraftDiff data prepare compile ./raw_xyz/ my_molecules.db

# 2. Train any architecture from bundled Hydra configs
MolCraftDiff train configs/example_diffusion_config.yaml

# 3. Generate with property guidance (CFG / GG / Bandpass) or 3D structure steering (Inpaint / Outpaint / SILVR)
MolCraftDiff generate docs/cfg_examples/gen_cfg.yaml interference.num_generate=200

# 4. Run 3D validity, PoseBusters, xTB optimization, or docking evaluation
MolCraftDiff analyze metrics generated_molecules/
```

---

## Supported Domains & Architectures

<p align="center">
  <img src="./docs/asset/figures/platform_domains_banner.png" alt="Real 3D molecular structures across MolCraftDiffusion domains" width="960"/>
</p>

| Domain | Representative Architectures | Conditioning / Output |
|---|---|---|
| **De Novo 3D Diffusion & Flow** | EDM (EGCL / EGT / Equiformer / PaiNN / GFM-Diff), GCDM, TABASCO (+ EGNN / Equiformer / GVP), EquiFM, FlowMol, GeoLDM, ADiT | Unconditional, CFG, GG, Bandpass CFG, Inpaint, Outpaint, SILVR (`.xyz`) |
| **Explicit-Bond `graph3d` & 1D→3D** | MiDi, FlowMol3, JODO, Morph, NExT-Mol | Joint 3D coords + 5-class bond orders + signed formal charges (`.sdf`) |
| **Synthesizable 3D Design** | SynCoGen, SynCoGen-Pharm | Building-block / reaction-route assembly with optional pharmacophores |
| **Structure-Based Drug Design (SBDD)** | DiffSBDD, PMDM, KGDiff, IPDiff, Apo2Mol, DiffDec, DiffInt, DiffPharma, EnsCond | Protein pocket (`.pdb`) → 3D bound ligand + Vina / PoseBusters / bias audits |
| **Ligand-Based & Metal Complexes** | ShEPhERD, ShEPhERD 2, DiffSMol, DiffLinker, LigandDiff, multi-LigandDiff | 3D shape, ESP, pharmacophores, linkers, transition-metal complexes |
| **3D Conformers & Transition States** | LoQI, DiTMC, ET-Flow, React-OT, OA-ReactDiff, GoFlow | 2D graph → 3D conformer ensemble; reactant + product → 3D transition state |
| **Spectra-to-3D Elucidation** | ChefNMR, DiffSpectra | 1D/2D NMR / IR / Raman spectra → 3D molecular structures |
| **Property Prediction & SSL3D** | EGNN / eSEN / Equiformer / Mol3D Regressors, Time-Aware Guidance, SSL3D (`egcl`/`egt`/`esen`/`equiformer`) | Scalar/multi-task prediction, `eval-predict`, gradient guidance |

See the complete **[Architecture Catalogue](https://preghosh.github.io/MolCraftDiffusion/architectures.html)** and **[Model Zoo](https://preghosh.github.io/MolCraftDiffusion/model_zoo/index.html)** for every task config and checkpoint.

---

## Modular Platform Stack

<p align="center">
  <img src="./docs/asset/figures/modular_stack.png" alt="MolCraftDiffusion modular platform stack" width="960"/>
</p>

Three native data representations (`data.data_type`) cover all molecular tasks without dropping chemical information:
- **`pointcloud`** — padded `(B, N, 3)` Cartesian coordinates + atom features (EDM, TABASCO, GeoLDM, ADiT).
- **`pyg`** — PyTorch Geometric spatial `radius_graph` / k-NN neighbor graphs (Regressors, Guidance, SSL3D, EquiFM).
- **`graph3d`** — canonical 5-class explicit bonds (`0=none..4=aromatic`) + raw signed formal charges (MiDi, FlowMol3, JODO, Morph).

---

## Unified CLI

All workflows share a single entry point: `MolCraftDiff <command> ...`

| Command | Description |
|---|---|
| `MolCraftDiff train` | Train or fine-tune any diffusion, flow-matching, latent, regression, guidance, or SSL3D task (with EMA, LoRA, adapters) |
| `MolCraftDiff generate` | Sample 3D molecules across all paradigms (unconditional, CFG/GG/Bandpass, inpaint/outpaint/SILVR, SBDD, conformers, TS, spectra) |
| `MolCraftDiff generate-sweep` | Run, resume, and rank multi-parameter generation + evaluation grids (`--dry-run`, `--retry-failed`, Bayesian search) |
| `MolCraftDiff predict` | Batch 3D property prediction from `.xyz`, `.sdf`, or ASE `.db` inputs |
| `MolCraftDiff eval-predict` | Evaluate predicted vs. reference properties (MAE, RMSE, $R^2$, parity plots) |
| `MolCraftDiff analyze` | Post-generation suite: `optimize`, `metrics`, `dock`, `bias`, `xyz2mol`, `featurize`, `xtb-electronic` |
| `MolCraftDiff data` | Dataset engineering: `prepare`, `featurize`, `augment`, `ase-ops`, `import-graph3d` |
| `MolCraftDiff zoo` | Manage pretrained weights, reference datasets, and runnable `examples/*.yaml` configs (`list`, `fetch`, `config`, `status`) |

---

## Installation

```bash
conda create -n molcraft python=3.11 -y
conda activate molcraft
```

**GPU / CUDA (recommended):**
```bash
pip install molcraftdiffusion[gpu] \
    --find-links https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

**CPU-only:**
```bash
pip install molcraftdiffusion[cpu] \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --find-links https://data.pyg.org/whl/torch-2.6.0+cpu.html
```

**macOS (Apple Silicon, MPS GPU):** from a clone, run `pip install -e '.[mac]' && pip install ./mac_shims`.

<details>
<summary><b>Optional extras &amp; chemistry binaries (xTB, OpenBabel, SBDD docking, data tools)</b></summary>

```bash
# Chemistry binaries (install from conda-forge, never pip)
conda install -c conda-forge xtb==6.7.1 openbabel -y
conda install xtb-python -y

# Optional Python extras
pip install "molcraftdiffusion[analyze]"   # PoseBusters, xyz2mol, SOAP featurization
pip install "molcraftdiffusion[sbdd]"      # AutoDock Vina, Meeko, Gemmi
pip install "molcraftdiffusion[data]"      # Dataset preparation & augmentation tools
```

See the full **[Installation Guide](https://preghosh.github.io/MolCraftDiffusion/installation.html)** for platform-specific wheels, headless `open3d-cpu`, and development setup.

</details>

---

## Documentation & Tutorials

Visit the **[Online Documentation](https://preghosh.github.io/MolCraftDiffusion/)** for guided walkthroughs:

- **Getting Started:** [Installation](https://preghosh.github.io/MolCraftDiffusion/installation.html) · [Model Zoo](https://preghosh.github.io/MolCraftDiffusion/model_zoo/index.html) · [Architectures](https://preghosh.github.io/MolCraftDiffusion/architectures.html) · [Config Templates](https://preghosh.github.io/MolCraftDiffusion/config_templates.html)
- **Tutorials (00 → 11):**
  - `00–04`: Data Preparation (`pointcloud`/`pyg`/`graph3d`) · Training Diffusion & Flow · Regressors & SSL3D · Guidance Models · Fine-Tuning & LoRA
  - `05–07`: Generation Overview · Structure-Guided (Inpaint / Outpaint / SILVR) · Property-Directed (CFG / GG / Bandpass)
  - `08–11`: Property Prediction (`predict`/`eval-predict`) · Analysis & Evaluation (`optimize`/`metrics`/`dock`/`xtb-electronic`) · Generation Sweeps · Model Zoo & Multi-Architecture Workflows
- **Workflows & Applications:** [Workflows](https://preghosh.github.io/MolCraftDiffusion/workflows/index.html) · [Applications](https://preghosh.github.io/MolCraftDiffusion/applications/index.html)

---

## Citation

If you use MolCraftDiffusion in your research, please cite:

- **Journal of the American Chemical Society (2026)** — [Modular Framework for 3D Molecular Generation in Computational Chemistry Applications](https://pubs.acs.org/doi/10.1021/jacs.5c19960) [![DOI](https://img.shields.io/badge/DOI-10.1021/jacs.5c19960-E5534B)](https://pubs.acs.org/doi/10.1021/jacs.5c19960)
- **Digital Discovery (2026)** — [A Diffusion Framework for Geometrically Valid and Practically Viable 3D Molecular Generation](https://doi.org/10.1039/d6dd00456c) [![DOI](https://img.shields.io/badge/DOI-10.1039/d6dd00456c-3A94D8)](https://doi.org/10.1039/d6dd00456c)
- **ChemRxiv (2026)** — [AutomaticMolCraft: A Web Interface for 3D Molecular Generation, Dataset Curation, and Structure–Property Analysis](https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008080/v1) [![DOI](https://img.shields.io/badge/ChemRxiv-10.26434/chemrxiv.15008080/v1-7C3AED)](https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008080/v1)
- **ChemRxiv (2026)** — [Solitarius: An Agentic Architecture for Computer-aided Molecular Inverse Design](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15005834/v2) [![DOI](https://img.shields.io/badge/ChemRxiv-10.26434/chemrxiv.15005834/v2-1F9D7A)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15005834/v2)

<details>
<summary><b>BibTeX citations</b></summary>

```bibtex
@article{worakul_modular_2026,
	title = {Modular {Framework} for {3D} {Molecular} {Generation} in {Computational} {Chemistry} {Applications}},
	url = {https://pubs.acs.org/doi/10.1021/jacs.5c19960},
	doi = {10.1021/jacs.5c19960},
	journal = {Journal of the American Chemical Society},
	author = {Worakul, Thanapat and Azzouzi, Mohammed and Wodrich, Matthew D. and Corminboeuf, Clémence},
	month = jun,
	year = {2026},
	pages = {jacs.5c19960},
}

@article{worakul_diffusion_2026,
	title = {A diffusion framework for geometrically valid and practically viable 3D molecular generation},
	url = {https://doi.org/10.1039/d6dd00456c},
	doi = {10.1039/d6dd00456c},
	journal = {Digital Discovery},
	publisher = {Royal Society of Chemistry (RSC)},
	author = {Worakul, Thanapat and Corminboeuf, Clémence},
	year = {2026},
}

@article{worakul_automaticmolcraft_2026,
	title = {AutomaticMolCraft: A Web Interface for 3D Molecular Generation, Dataset Curation, and Structure--Property Analysis},
	url = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008080/v1},
	doi = {10.26434/chemrxiv.15008080/v1},
	publisher = {ChemRxiv},
	author = {Worakul, Thanapat and Cuellar, Osvaldo Hernandez and Corminboeuf, Clémence},
	month = aug,
	year = {2026},
}

@article{worakul_solitarius_2026,
	title = {Solitarius: An Agentic Architecture for Computer-aided Molecular Inverse Design},
	url = {https://chemrxiv.org/doi/full/10.26434/chemrxiv.15005834/v2},
	doi = {10.26434/chemrxiv.15005834/v2},
	publisher = {ChemRxiv},
	author = {Worakul, Thanapat and Corminboeuf, Clémence},
	month = jul,
	year = {2026},
}
```

</details>
