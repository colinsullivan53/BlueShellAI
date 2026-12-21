#!/bin/bash -l
#SBATCH --job-name=blueshell-scatter
#SBATCH --mem=16g
#SBATCH --time=16:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
# Submit from the repository root. Override RUN_DIR, STEP, EPISODES, TRACKS,
# OUTPUT_DIR, VISION_DEVICE, or DOLPHIN_EXE via the environment if needed.
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$REPO"
RUN_DIR=${RUN_DIR:-runs/luigi-vision-20261221-140824-2146817}
STEP=${STEP:-50000}
EPISODES=${EPISODES:-10}
OUTPUT_DIR=${OUTPUT_DIR:-$RUN_DIR/eval-model-$STEP-scatter}
VISION_DEVICE=${VISION_DEVICE:-cpu}
export BLUESHELL_USER_DIR="${TMPDIR:-/tmp}/blueshell-${USER}-${SLURM_JOB_ID:-$$}-scatter"
if [[ -z ${DOLPHIN_EXE:-} ]]; then
  DOLPHIN_EXE="$REPO/dolphin-src/build/Binaries/dolphin-emu-nogui"
  if [[ ! -x "$DOLPHIN_EXE" && -x "$HOME/dolphin-src/build/Binaries/dolphin-emu-nogui" ]]; then
    DOLPHIN_EXE="$HOME/dolphin-src/build/Binaries/dolphin-emu-nogui"
  fi
fi
export DOLPHIN_EXE
if [[ ! -x "$DOLPHIN_EXE" ]]; then
  echo "Patched headless Dolphin not found: $DOLPHIN_EXE" >&2
  exit 1
fi
cleanup() {
  local dir
  for dir in "${BLUESHELL_USER_DIR}"*; do
    if [[ -f "$dir/dolphin.log" ]]; then
      cp "$dir/dolphin.log" "$REPO/slurm/logs/dolphin-${SLURM_JOB_ID:-shell}-scatter.log"
    fi
  done
  pkill -u "$USER" -f "dolphin-emu-nogui -u ${BLUESHELL_USER_DIR}" || true
  rm -rf "${BLUESHELL_USER_DIR}"*
}
trap cleanup EXIT

TRACK_ARGS=()
if [[ -n ${TRACKS:-} ]]; then read -r -a TRACK_LIST <<< "$TRACKS"; TRACK_ARGS=(--tracks "${TRACK_LIST[@]}"); fi
mkdir -p "$OUTPUT_DIR"
echo "Host $(hostname); checkpoint $RUN_DIR/model_$STEP.pt; $EPISODES episodes per track"
echo "Results: $OUTPUT_DIR"
source "$REPO/.venv/bin/activate"
status=0
python -u evaluate.py "$REPO/RMCE01.wbfs" "$RUN_DIR" --checkpoint "$STEP" \
  --output-dir "$OUTPUT_DIR" --episodes "$EPISODES" --vision-device "$VISION_DEVICE" \
  "${TRACK_ARGS[@]}" || status=$?
if [[ -s "$OUTPUT_DIR/eval.csv" ]]; then
  python -u plots/plot_reward_progress.py "$OUTPUT_DIR/eval.csv" --step "$STEP" \
    --output "$OUTPUT_DIR/reward_vs_progress.png" || status=1
fi
exit "$status"