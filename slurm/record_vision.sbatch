#!/bin/bash -l
#SBATCH --job-name=blueshell-record
#SBATCH --mem=16g
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$REPO"
RUN_DIR=${RUN_DIR:-$REPO/runs/luigi-vision-20261221-140824-2146817}
VISION_DEVICE=${VISION_DEVICE:-cpu}
export BLUESHELL_USER_DIR="${TMPDIR:-/tmp}/blueshell-${USER}-${SLURM_JOB_ID:-$$}-record"
if [[ -z ${DOLPHIN_EXE:-} ]]; then
  DOLPHIN_EXE="$REPO/dolphin-src/build/Binaries/dolphin-emu-nogui"
  if [[ ! -x "$DOLPHIN_EXE" && -x "$HOME/dolphin-src/build/Binaries/dolphin-emu-nogui" ]]; then
    DOLPHIN_EXE="$HOME/dolphin-src/build/Binaries/dolphin-emu-nogui"
  fi
fi
export DOLPHIN_EXE
if [[ ! -x "$DOLPHIN_EXE" ]]; then echo "Patched headless Dolphin not found: $DOLPHIN_EXE" >&2; exit 1; fi
cleanup() {
  local dir
  for dir in "${BLUESHELL_USER_DIR}"*; do
    if [[ -f "$dir/dolphin.log" ]]; then
      cp "$dir/dolphin.log" "$REPO/slurm/logs/dolphin-${SLURM_JOB_ID:-shell}-record.log"
    fi
  done
  pkill -u "$USER" -f "dolphin-emu-nogui -u ${BLUESHELL_USER_DIR}" || true
  rm -rf "${BLUESHELL_USER_DIR}"*
}
trap cleanup EXIT
ARGS=(--run-dir "$RUN_DIR" --vision-device "$VISION_DEVICE")
if [[ -n ${WEIGHTS:-} ]]; then ARGS+=(--weights "$WEIGHTS"); fi
if [[ -n ${OUTPUT_DIR:-} ]]; then ARGS+=(--out "$OUTPUT_DIR"); fi
if [[ -n ${MAX_FRAMES:-} ]]; then ARGS+=(--max-frames "$MAX_FRAMES"); fi
source "$REPO/.venv/bin/activate"
echo "Recording on $(hostname), run $RUN_DIR, weights ${WEIGHTS:-$RUN_DIR/latest.pt}"
python -u "$REPO/record_vision.py" "${ARGS[@]}"