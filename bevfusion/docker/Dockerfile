# ======================================================
# Base image: CUDA 11.3.1 with Ubuntu 20.04
# ======================================================
FROM nvidia/cuda:11.3.1-devel-ubuntu20.04

# Non-interactive apt
ENV DEBIAN_FRONTEND=noninteractive

# ------------------------------------------------------
# System dependencies
# ------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget git curl ca-certificates \
    build-essential g++ gcc \
    libgl1-mesa-glx libglib2.0-0 libgtk2.0-dev \
    openmpi-bin openmpi-common libopenmpi-dev \
 && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------
# Miniforge (no Anaconda ToS)
# ------------------------------------------------------
ENV CONDA_DIR=/opt/conda
ENV PATH=$CONDA_DIR/bin:$PATH

RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh && \
    bash /tmp/miniforge.sh -b -p $CONDA_DIR && \
    rm -f /tmp/miniforge.sh && \
    conda config --set channel_priority strict && \
    conda clean -afy

# (Optional) Use bash for RUNs later
SHELL ["/bin/bash", "-lc"]

# ------------------------------------------------------
# Create env (Python 3.8) and make it default on PATH
# ------------------------------------------------------
RUN conda create -y -n bev python=3.8 && conda clean -afy
ENV CONDA_DEFAULT_ENV=bev
ENV PATH=$CONDA_DIR/envs/bev/bin:$PATH

# ------------------------------------------------------
# Install PyTorch (pip CU113 wheels) + libraries
#   Using pip wheels avoids iJIT/OpenMP symbol issues.
# ------------------------------------------------------
RUN python -m pip install --upgrade pip && \
    pip install \
      torch==1.10.1+cu113 \
      torchvision==0.11.2+cu113 \
      torchaudio==0.10.1+cu113 \
      -f https://download.pytorch.org/whl/torch_stable.html

# ------------------------------------------------------
# Core Python deps
# ------------------------------------------------------
RUN pip install --no-cache-dir \
      Pillow==8.4.0 \
      tqdm \
      torchpack \
      nuscenes-devkit \
      mpi4py==3.0.3 \
      numba==0.48.0 \
      pandas==2.0.3 \
      typing-extensions==4.13.2

# ------------------------------------------------------
# mmcv-full via OpenMIM (after torch imports cleanly)
# ------------------------------------------------------
RUN pip install -U openmim && \
    mim install mmcv-full==1.4.0\
    pip install mmengine

# ------------------------------------------------------
# Sanity check (no heredoc; single-line -c)
# ------------------------------------------------------
RUN python -c "import torch; print('Torch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA runtime version:', torch.version.cuda)"

# ------------------------------------------------------
# Cleanup
# ------------------------------------------------------
RUN conda clean -afy && pip cache purge

# ------------------------------------------------------
# Working directory & default shell
# ------------------------------------------------------
WORKDIR /workspace
CMD ["/bin/bash"]
