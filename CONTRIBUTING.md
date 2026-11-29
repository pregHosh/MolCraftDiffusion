# Contributing to MolCraftDiffusion

Contributions are welcome, whether a bug report, a documentation fix, or a new
feature. Please open an issue before starting substantial work so that the
design can be agreed first.

## Development setup

```bash
conda create -n molcraft python=3.11 -y
conda activate molcraft
just dev            # pip install -e '.[dev]'
```

Python 3.10 to 3.13 are supported. Commands are collected in the `justfile`,
run `just --list` to see them all.

## Before opening a pull request

```bash
just check          # ruff check, ruff format --check, mypy, pytest, doctests
just fix            # auto-fix formatting and lint issues
```

`just check` must pass. It runs the test suite with coverage, so add a test
next to the behaviour you change under `tests/`, mirroring the package layout.

## Pull requests

- Branch from `main` and keep one logical change per pull request.
- Describe what changed and why, and link the issue it closes.
- Update the documentation under `docs/` when behaviour or CLI flags change.
- New public functions need a docstring and type annotations, since `mypy` and
  the documentation build both read them.
- Note in the description whether the change alters generated results, because
  reproducing published numbers depends on it.

## Adding a New 3D Model (1 Self-Contained PR)

Because MolCraftDiffusion has no central model registry, new architectures plug
into the shared training and inference engine purely through Hydra `_target_`
composition — **without modifying `core/` or `runmodes/train/`**:

1. **Choose a native data representation (`data.data_type`):**
   - `pointcloud` — dense `(B, N, 3)` Cartesian coordinates + atom types
   - `pyg` — PyTorch Geometric spatial `radius_graph` / k-NN neighbor graphs
   - `graph3d` — 3D molecular graphs with canonical 5-class explicit bonds and signed formal charges
2. **Place your code cleanly:**
   - Backbone / layers under `src/MolecularDiffusion/modules/models/<arch>/` (reusing shared blocks in `modules/layers/` where possible)
   - Lightning task wrapper under `src/MolecularDiffusion/modules/tasks/<family>/<name>.py`
   - Bundled Hydra task YAML under `src/MolecularDiffusion/configs/tasks/<name>.yaml`
3. **Document & verify:**
   - Add a smoke test under `tests/` covering forward/loss + minimal generation
   - Add your model row and paper citation to `docs/architectures.md`
   - **State the upstream license clearly** (MIT / Apache-2.0 / BSD / CC-BY-4.0 preferred; non-commercial or unredistributable weights must be marked as build-locally recipes rather than bundled).

If you are the author of a recent 3D molecular generation paper and want your
model accessible through `MolCraftDiff` and benchmarked under the shared
evaluation suite, open a **Model Integration Request** issue first so we can
align on the data representation and seam!

## Reporting bugs

Open an issue with the bug report template and include the command you ran,
the configuration file, the full traceback, and your platform, Python version
and package version. A minimal example that reproduces the failure is the
fastest route to a fix.

## Licence

By contributing you agree that your contribution is licensed under the MIT
licence that covers this repository.
