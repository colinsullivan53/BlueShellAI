#!/bin/bash -l
#SBATCH --job-name=blueshell-eval
#SBATCH --mem=8g
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# Greedy evaluation of every checkpoint of a run on every track -> RUN_DIR/eval.csv (CPU only, no GPU needed).
# Submit from the repo root:  sbatch --export=ALL,RUN_DIR=runs/luigi_circuit-go-12345 slurm/eval_checkpoints.sbatch
# Overrides: EVERY=4 (every 4th checkpoint), TRACKS="luigi_circuit mario_circuit", EPISODES=2
# Safe to resubmit after a timeout: finished rows in eval.csv are skipped.
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"

: "${RUN_DIR:?set RUN_DIR=runs/<run>}"
EVERY=${EVERY:-1}
EPISODES=${EPISODES:-1}
TRACK_ARGS=()
if [ -n "${TRACKS:-}" ]; then TRACK_ARGS=(--tracks $TRACKS); fi

export DOLPHIN_EXE="$REPO/dolphin-src/build/Binaries/dolphin-emu-nogui"
trap 'pkill -u "$USER" -f "dolphin-emu-nogui -u .*-eval-$(basename "$RUN_DIR")" || true' EXIT

source "$REPO/.venv/bin/activate"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  run $RUN_DIR  every $EVERY  episodes $EPISODES"

python -u evaluate.py RMCE01.wbfs "$RUN_DIR" --every "$EVERY" --episodes "$EPISODES" "${TRACK_ARGS[@]}"
