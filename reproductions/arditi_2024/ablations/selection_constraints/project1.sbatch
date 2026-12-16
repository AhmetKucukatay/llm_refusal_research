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
#SBATCH --partition=gpu            # EDIT: your GPU partition/queue name
#SBATCH --gres=gpu:1              # one GPU is plenty for Qwen-1.8B
#SBATCH --cpus-per-task=8         # EDIT to your cluster's norms
#SBATCH --mem=32G                 # EDIT
#SBATCH --time=02:00:00           # EDIT: behavioral generation dominates runtime
# #SBATCH --account=YOUR_ACCOUNT  # EDIT/uncomment if your cluster requires it

set -euo pipefail

# Submit from the repository root (SLURM sets SLURM_SUBMIT_DIR to that dir).
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT"
mkdir -p logs

# Load the SAME modules you used in prepare.sh (EDIT to match, or delete):
# module load python/3.11
# module load cuda/12.1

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
