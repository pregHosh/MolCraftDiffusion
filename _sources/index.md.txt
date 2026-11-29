# MolCraftDiffusion

::::{container} mc-hero
**One modular platform for 3D molecular generation, property prediction, and evaluation.**

MolCraftDiffusion brings **35+ architectures** spanning **8+ computational chemistry domains** behind one Hydra configuration stack and one CLI (`MolCraftDiff`) — so switching paradigms is a single config change rather than a new codebase.

:::{button-link} https://colab.research.google.com/github/pregHosh/MolCraftDiffusion/blob/main/notebooks/01_quickstart_3d_generation.ipynb
:color: primary
:shadow:

Try in Google Colab (Free GPU)
:::

:::{button-ref} tutorials/index
:color: secondary
:outline:

Browse Tutorials (00–11)
:::

:::{button-ref} architectures
:color: secondary
:outline:

Explore 35+ Architectures
:::
::::

::::{grid} 2 2 4 4
:gutter: 3
:class-container: mc-stats-grid

:::{grid-item-card}
:class-card: mc-stat-card
**35+**
^^^
3D Generative & Predictive Architectures
:::

:::{grid-item-card}
:class-card: mc-stat-card
**65+**
^^^
Bundled Hydra Task Configs
:::

:::{grid-item-card}
:class-card: mc-stat-card
**8+**
^^^
Molecular Chemistry Domains
:::

:::{grid-item-card}
:class-card: mc-stat-card
**1 CLI**
^^^
`MolCraftDiff` + Public MIT Weights
:::
::::

[![GitHub](https://img.shields.io/badge/GitHub-Repo-111827?logo=github)](https://github.com/pregHosh/MolCraftDiffusion)
[![PyPI](https://img.shields.io/pypi/v/molcraftdiffusion?color=3A94D8)](https://pypi.org/project/molcraftdiffusion/)
[![JACS](https://img.shields.io/badge/JACS%202026-10.1021%2Fjacs.5c19960-E5534B)](https://pubs.acs.org/doi/10.1021/jacs.5c19960)
[![Digital Discovery](https://img.shields.io/badge/Digital%20Discovery-10.1039%2Fd6dd00456c-3A94D8)](https://doi.org/10.1039/d6dd00456c)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19511401.svg)](https://zenodo.org/records/19511401)
[![Weights](https://img.shields.io/badge/Public%20Weights-HuggingFace-F59E0B)](https://huggingface.co/pregH/MolecularDiffusion)
[![Web UI](https://img.shields.io/badge/Web%20UI-AutomaticMolCraft-7C3AED)](https://github.com/lcmd-epfl/AutomaticMolCraft)

---

## Quick Start

::::{tab-set}
:::{tab-item} Public MIT Weights (Fastest — Zero Token)
Generate 3D molecules in under a minute using our public MIT checkpoints on [Hugging Face (`pregH/MolecularDiffusion`)](https://huggingface.co/pregH/MolecularDiffusion) (`EDM_geom`, `EDM_qm9`, `EDM_tlgeom_formed_energyscore`, `tabasco_geom`, `adit_geom`, `shepherd`) — or run directly in [Google Colab](https://colab.research.google.com/github/pregHosh/MolCraftDiffusion/blob/main/notebooks/01_quickstart_3d_generation.ipynb):

```bash
huggingface-cli download pregH/MolecularDiffusion \
    --include "models/EDM_geom/*" --local-dir ./pretrained_hf

MolCraftDiff generate docs/cfg_examples/gen_unconditional.yaml \
    chkpt_directory=./pretrained_hf/models/EDM_geom \
    interference.num_generate=20 \
    interference.output_path=generated_molecules

MolCraftDiff analyze metrics generated_molecules/
```

*(The expanded multi-architecture `MolCraftDiff zoo` weights will open publicly alongside our upcoming benchmark paper.)*
:::

:::{tab-item} Train, Steer & Evaluate from Scratch
Prepare your own `.xyz` dataset, train any architecture, steer generation, and evaluate outputs from the same CLI:

```bash
MolCraftDiff data prepare compile ./raw_xyz/ my_molecules.db
MolCraftDiff train configs/example_diffusion_config.yaml
MolCraftDiff generate docs/cfg_examples/gen_cfg.yaml interference.num_generate=200
MolCraftDiff analyze metrics generated_molecules/
```
:::
::::

---

## Real 3D Chemistry Across Every Domain

```{figure} asset/figures/platform_domains_banner.png
:alt: Real 3D molecular structures across MolCraftDiffusion domains
:align: center
:width: 100%

Every domain runs on the same Hydra configuration stack and CLI — from de novo 3D molecules and protein pockets to metal complexes, conformers, transition states, and spectra elucidation.
```

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} De Novo & Bond-Explicit 3D
:link: tutorials/01_training_diffusion
:link-type: doc
:class-card: mc-domain-card

Continuous 3D diffusion, flow matching, latent diffusion, and explicit 5-class bond `graph3d` generation.
+++
`EDM` · `TABASCO` · `FlowMol3` · `MiDi` · `JODO` · `Morph`
:::

:::{grid-item-card} Structure-Based Drug Design
:link: tutorials/11_zoo_and_multi_arch
:link-type: doc
:class-card: mc-domain-card

Generate 3D ligands directly inside protein pockets with built-in AutoDock Vina, PoseBusters, and bias audits.
+++
`DiffSBDD` · `KGDiff` · `IPDiff` · `DiffDec` · `EnsCond`
:::

:::{grid-item-card} Ligand-Based & Metal Complexes
:link: tutorials/11_zoo_and_multi_arch
:link-type: doc
:class-card: mc-domain-card

Condition on 3D shapes, electrostatics, pharmacophores, fragment linkers, or transition-metal coordination centers.
+++
`ShEPhERD` · `ShEPhERD 2` · `DiffLinker` · `LigandDiff`
:::

:::{grid-item-card} 3D Conformers & Transition States
:link: tutorials/11_zoo_and_multi_arch
:link-type: doc
:class-card: mc-domain-card

Sample 3D conformer ensembles from 2D graphs or locate 3D reaction transition states from reactant/product pairs.
+++
`LoQI` · `ET-Flow` · `React-OT` · `OA-ReactDiff` · `GoFlow`
:::

:::{grid-item-card} Spectra-Guided Structure Elucidation
:link: tutorials/11_zoo_and_multi_arch
:link-type: doc
:class-card: mc-domain-card

Elucidate 3D molecular geometries and connectivity directly from measured IR, Raman, UV-Vis, or 1D NMR spectra.
+++
`DiffSpectra` · `ChefNMR`
:::

:::{grid-item-card} Property Prediction & Guidance
:link: tutorials/02_training_regressor
:link-type: doc
:class-card: mc-domain-card

Train 3D regressors, self-supervised SSL3D backbones, and time-aware guidance models for inverse design.
+++
`EGNN` · `eSEN` · `Equiformer` · `3DMol` · `SSL3D`
:::
::::

---

## Platform Architecture

```{figure} ../images/overview.png
:alt: MolCraftDiffusion end-to-end platform architecture
:align: center
:width: 100%

Four-stage modular pipeline: unified `pointcloud` / `pyg` / `graph3d` data layer, pluggable Hydra tasks on a shared training engine, steerable inference & sweeps, and automated 3D/QC evaluation.
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Unified Data Representations
:link: tutorials/00_data_preparation
:link-type: doc

Three native representations (`pointcloud`, `pyg`, `graph3d`) with ASE `.db` storage, automatic `.pt` caching, formal charges, and 5-class bond orders.
:::

:::{grid-item-card} Steerable Generation & Sweeps
:link: tutorials/07_property_directed
:link-type: doc

Steer any compatible generator without retraining via CFG, Gradient Guidance, Bandpass CFG, Inpainting, Outpainting, SILVR, and `generate-sweep`.
:::

:::{grid-item-card} Automated Evaluation Suite
:link: tutorials/09_analyze
:link-type: doc

Built-in 3D validity & PoseBusters metrics, GFN1/2-xTB optimization and electronic descriptors, AutoDock Vina docking, xyz2mol, and SOAP/SSL3D featurization.
:::

:::{grid-item-card} Ecosystem: Web UI & Agentic Design
:link: https://github.com/lcmd-epfl/AutomaticMolCraft
:link-type: url

Prefer a browser? **AutomaticMolCraft** wraps MolCraftDiffusion in a no-code local web app — and **Solitarius** connects it into agentic molecular inverse design.
:::
::::

---

## Documentation Map

```{toctree}
:maxdepth: 1
:caption: Getting Started

installation
architectures
config_templates
```

```{toctree}
:maxdepth: 1
:caption: Model Zoo

model_zoo/index
model_zoo/models
model_zoo/data
model_zoo/registering
```

```{toctree}
:maxdepth: 1
:caption: Tutorials & Guides

tutorials/index
workflows/index
applications/index
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
```

---

## Citation

If you use MolCraftDiffusion in your research, please cite:

[![DOI](https://img.shields.io/badge/DOI-10.1021/jacs.5c19960-E5534B)](https://pubs.acs.org/doi/10.1021/jacs.5c19960)
[Modular Framework for 3D Molecular Generation in Computational Chemistry Applications](https://pubs.acs.org/doi/10.1021/jacs.5c19960), *Journal of the American Chemical Society*, 2026.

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
```

Related papers:

[![DOI](https://img.shields.io/badge/DOI-10.1039/d6dd00456c-3A94D8)](https://doi.org/10.1039/d6dd00456c)
[A Diffusion Framework for Geometrically Valid and Practically Viable 3D Molecular Generation](https://doi.org/10.1039/d6dd00456c), *Digital Discovery*, 2026.

```bibtex
@article{worakul_diffusion_2026,
	title = {A diffusion framework for geometrically valid and practically viable 3D molecular generation},
	url = {https://doi.org/10.1039/d6dd00456c},
	doi = {10.1039/d6dd00456c},
	journal = {Digital Discovery},
	publisher = {Royal Society of Chemistry (RSC)},
	author = {Worakul, Thanapat and Corminboeuf, Clémence},
	year = {2026},
}
```

[![DOI](https://img.shields.io/badge/ChemRxiv-10.26434/chemrxiv.15008080/v1-7C3AED)](https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008080/v1)
[AutomaticMolCraft: A Web Interface for 3D Molecular Generation, Dataset Curation, and Structure–Property Analysis](https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008080/v1), *ChemRxiv*, 2026.

```bibtex
@article{worakul_automaticmolcraft_2026,
	title = {AutomaticMolCraft: A Web Interface for 3D Molecular Generation, Dataset Curation, and Structure--Property Analysis},
	url = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15008080/v1},
	doi = {10.26434/chemrxiv.15008080/v1},
	publisher = {ChemRxiv},
	author = {Worakul, Thanapat and Cuellar, Osvaldo Hernandez and Corminboeuf, Clémence},
	month = aug,
	year = {2026},
}
```

[![DOI](https://img.shields.io/badge/ChemRxiv-10.26434/chemrxiv.15005834/v2-1F9D7A)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15005834/v2)
[Solitarius: An Agentic Architecture for Computer-aided Molecular Inverse Design](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15005834/v2), *ChemRxiv*, 2026.

```bibtex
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
