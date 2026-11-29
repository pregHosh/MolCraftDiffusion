# MolCraftDiffusion GPU/CUDA Container (Docker & Apptainer/Singularity compatible)
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t molcraftdiffusion:latest .
#
# Run with GPU:
#   docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
#       molcraftdiffusion:latest MolCraftDiff --help
#
# Convert to Apptainer/Singularity for HPC/SLURM clusters:
#   apptainer build molcraftdiffusion.sif docker-daemon://molcraftdiffusion:latest

FROM condaforge/miniforge3:24.11.3-0

ARG PYTHON_VERSION=3.11
ARG TORCH_VERSION=2.6.0
ARG CUDA_TAG=cu124

ENV DEBIAN_FRONTEND=noninteractive \
    CONDA_DIR=/opt/conda \
    PATH=/opt/conda/envs/molcraft/bin:/opt/conda/bin:$PATH \
    OPEN3D_CPU_RENDERING=true \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Headless system libs for RDKit / OpenBabel / Open3D
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates curl libxrender1 libxext6 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create conda env with chemistry binaries (xtb + openbabel must come from conda-forge)
RUN mamba create -n molcraft -y -c conda-forge \
        python=${PYTHON_VERSION} \
        xtb=6.7.1 \
        xtb-python \
        openbabel \
        pip \
    && mamba clean -afy

WORKDIR /opt/molcraftdiffusion
COPY . /opt/molcraftdiffusion

# Install MolCraftDiffusion + GPU PyG wheels + optional extras
RUN pip install --no-cache-dir \
        ".[gpu]" \
        --find-links https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_TAG}.html \
    && pip install --no-cache-dir ".[data,analyze,sbdd]" huggingface_hub \
    && pip install --no-cache-dir open3d-cpu || true

WORKDIR /workspace
CMD ["MolCraftDiff", "--help"]
