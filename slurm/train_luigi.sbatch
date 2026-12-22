#!/bin/bash -l
#SBATCH --job-name=blueshell-luigi
#SBATCH --mem=16g
#SBATCH --time=16:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# Baseline Double DQN on Luigi Circuit time trial (3 headless Dolphins, ~9h for 3M steps).
# Submit from the repo root:  sbatch -G 1 slurm/train_luigi.sbatch
# Overrides: sbatch -G 1 --export=ALL,STEPS=1000000,START=countdown slurm/train_luigi.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"

TRACK=${TRACK:-luigi_circuit}
START=${START:-go}               # go = state at "GO!", countdown = before the countdown
STEPS=${STEPS:-3000000}
RUN_DIR="runs/${TRACK}-${START}-${SLURM_JOB_ID:-local}"

# Dolphin user dirs + FIFOs on node-local disk, unique per job (not NFS home)
export BLUESHELL_USER_DIR="${TMPDIR:-/tmp}/blueshell-${USER}-${SLURM_JOB_ID:-$$}"
export DOLPHIN_EXE="$REPO/dolphin-src/build/Binaries/dolphin-emu-nogui"
trap 'pkill -u "$USER" -f "dolphin-emu-nogui -u ${BLUESHELL_USER_DIR}" || true; rm -rf "${BLUESHELL_USER_DIR}"*' EXIT

source "$REPO/.venv/bin/activate"

echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  track $TRACK/$START  steps $STEPS  -> $RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU allocated"

# python -u train.py RMCE01.wbfs "tracks/$TRACK/$START/RMCE01.s01" --steps "$STEPS" --out "$RUN_DIR"
# save states are in track_files/; the track's checkpoint CSV (tracks/$TRACK.csv) is found from this path
python -u train.py RMCE01.wbfs "track_files/$TRACK/$START/RMCE01.s01" --steps "$STEPS" --out "$RUN_DIR"

# quick greedy evaluation of the final weights (writes ep*.svg paths + summary.json)
# python -u play.py RMCE01.wbfs "tracks/$TRACK/$START/RMCE01.s01" \
python -u play.py RMCE01.wbfs "track_files/$TRACK/$START/RMCE01.s01" \
  --policy train.py --weights "$RUN_DIR/latest.pt" --episodes 3 --out "$RUN_DIR/eval"
