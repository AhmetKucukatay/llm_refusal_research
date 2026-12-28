#!/usr/bin/env bash
# =============================================================================
# Project 1 — selection-constraint ablation: single results job (SLURM).
#
# Run prepare.sh once on a login node first, then submit this from the repo root:
#     sbatch reproductions/arditi_2024/ablations/selection_constraints/project1.sbatch
#
# It builds the candidate bank + selected direction if missing, runs the policy
# comparison with the held-out behavioral test, and writes the summary table.
# Re-running is safe: completed heavy stages are skipped.
# =============================================================================
#SBATCH --job-name=arditi-project1
#SBATCH --output=logs/project1_%j.out
#SBATCH --error=logs/project1_%j.err
# Partition 'cuda' requires QoS 'cuda' and an allowed account ('users').
#SBATCH --partition=cuda
#SBATCH --qos=cuda
#SBATCH --account=users
# Pin a modern GPU. Alternatives: a100_80gb:1, rtx_a5000:1, rtx_pro_6000:1,
# rtx_a4000:1, a30:1 (all available on this partition).
#SBATCH --gres=gpu:tesla_v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Headroom for all stages; the cuda partition allows up to 15 days.
#SBATCH --time=06:00:00

set -euo pipefail

# Submit from the repository root (SLURM sets SLURM_SUBMIT_DIR to that dir).
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT"
mkdir -p logs

# Same modules as prepare.sh.
module load python/3.11.9-5lbnnno
module load python-venv/1.0-gr5cpm2
# If torch.cuda is unavailable at run time, try: module load cuda/12.8

# shellcheck disable=SC1091
source .venv-arditi/bin/activate

echo "Host: $(hostname)"
echo "Repo: $REPO_ROOT"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

ART="artifacts/arditi_2024/qwen-1_8b-chat"
ABL="artifacts/arditi_2024/ablations/selection_constraints"

run() { echo; echo ">>> $*"; "$@"; }

# Stage 1 — candidate direction bank (skip if already built).
if [ ! -f "$ART/candidate_directions.pt" ]; then
  run python -m reproductions.arditi_2024.generate_candidates
else
  echo "Skipping generate_candidates ($ART/candidate_directions.pt exists)"
fi

# Stage 2 — score candidates and select the Arditi direction (skip if done).
if [ ! -f "$ART/selection/selection_result.json" ]; then
  run python -m reproductions.arditi_2024.select_direction
else
  echo "Skipping select_direction ($ART/selection/selection_result.json exists)"
fi

# Stage 3 — Project 1: compare selection policies + held-out behavioral test.
run python -m reproductions.arditi_2024.ablations.selection_constraints.run --behavior

# Stage 4 — render the summary table.
run python -m reproductions.arditi_2024.ablations.selection_constraints.analysis

echo
echo "Project 1 complete."
echo "  Results JSON : $ABL/policy_comparison.json"
echo "  Summary table: $ABL/summary_table.md"
