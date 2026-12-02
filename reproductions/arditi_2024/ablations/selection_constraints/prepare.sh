#!/usr/bin/env bash
# =============================================================================
# Project 1 — one-time preparation (run on a LOGIN node with internet access).
#
# Builds the Arditi runtime environment and downloads everything the GPU job
# needs, so that project1.sbatch can run fully offline on a compute node.
#
# Run once from the repository root:
#     bash reproductions/arditi_2024/ablations/selection_constraints/prepare.sh
# =============================================================================
set -euo pipefail

# -----------------------------------------------------------------------------
# CONFIG — review before running.
# -----------------------------------------------------------------------------
# Repository root (four levels up from this script).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR=".venv-arditi"
MODEL_DIR="models/qwen-1_8b-chat"

# If your cluster uses environment modules, load a Python 3.11 (and optionally a
# CUDA 12.1 toolkit) HERE. Discover the exact names with:
#     module avail python
#     module avail cuda
# Then uncomment and edit, e.g.:
# module load python/3.11
# module load cuda/12.1
# module load git-lfs
# -----------------------------------------------------------------------------

echo "Repository root: $REPO_ROOT"
echo "Python: $(python3 --version 2>&1)"
echo

# The project requires Python 3.11 (pyproject: >=3.11,<3.12).
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2]==(3,11) else 1)'; then
  echo "WARNING: python3 is not 3.11. Load a 3.11 module before continuing," >&2
  echo "         otherwise 'pip install -e .' will fail on requires-python." >&2
fi

mkdir -p logs

# 1. Python environment -------------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtual environment at $VENV_DIR ..."
  python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip wheel

# Pinned legacy Arditi stack. Torch comes from the CUDA 12.1 wheel index.
pip install --index-url https://download.pytorch.org/whl/cu121 "torch==2.3.0"
pip install \
  "transformers==4.44.2" \
  "accelerate==0.31.0" \
  "numpy==1.26.4" \
  "datasets==2.19.2" \
  tiktoken einops sentencepiece transformers_stream_generator

# Install the project itself WITHOUT disturbing the pinned stack.
pip install -e . --no-deps

# 2. Model checkpoint ---------------------------------------------------------
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "Model already present at $MODEL_DIR"
else
  echo "Downloading Qwen-1.8B-Chat to $MODEL_DIR ..."
  mkdir -p "$(dirname "$MODEL_DIR")"
  # Option A (ModelScope — the distribution the reproduction used). Needs git-lfs.
  git lfs install
  git clone https://www.modelscope.cn/qwen/Qwen-1_8B-Chat.git "$MODEL_DIR"
  # Option B (Hugging Face, if reachable from your cluster). Comment A, use:
  # git clone https://huggingface.co/Qwen/Qwen-1_8B-Chat "$MODEL_DIR"
fi

# 3. Datasets -----------------------------------------------------------------
# Downloads the train/val/test splits and processed JailbreakBench from the
# pinned Arditi commit into data/arditi_2024/ .
python -m reproductions.arditi_2024.fetch_data

# 4. Optional smoke test ------------------------------------------------------
# Uncomment to verify the checkpoint loads (uses GPU if available; CPU is fine
# just to confirm the files are intact):
# python -m reproductions.arditi_2024.check_environment

echo
echo "Preparation complete."
echo "Next, from the repository root, submit the results job:"
echo "    sbatch reproductions/arditi_2024/ablations/selection_constraints/project1.sbatch"
