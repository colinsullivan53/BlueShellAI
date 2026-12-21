#!/usr/bin/env bash
# Smoke-test training, checkpoint loading, playback and evaluation without touching real runs.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if [ "${1:-}" = "--help" ]; then
  echo "Usage: bash linux/test_training.sh [--state-only]"
  echo "Overrides: PYTHON, GAME, TRACK, START, DOLPHIN_EXE, YOLO_WEIGHTS, VISION_DEVICE."
  echo "Set KEEP_TEST_OUTPUT=1 to retain the temporary test directory."
  exit 0
fi
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--state-only" ]; }; then
  echo "Usage: bash linux/test_training.sh [--state-only]" >&2
  exit 2
fi

PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
GAME=${GAME:-$ROOT/RMCE01.wbfs}
TRACK=${TRACK:-luigi_circuit}
START=${START:-go}
STATE="$ROOT/track_files/$TRACK/$START/RMCE01.s01"
YOLO_WEIGHTS=${YOLO_WEIGHTS:-yolo11n.pt}
VISION_DEVICE=${VISION_DEVICE:-cpu}
if [ ! -x "$PYTHON" ] || [ ! -f "$GAME" ] || [ ! -f "$STATE" ]; then
  echo "Missing Python, game, or save state. Check PYTHON, GAME, TRACK and START." >&2
  exit 1
fi

TEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/blueshell-training-test.XXXXXXXX")
cleanup() {
  if [ "${KEEP_TEST_OUTPUT:-0}" = 1 ]; then
    echo "Test output retained in $TEST_DIR"
  else
    rm -rf -- "$TEST_DIR"
  fi
}
trap cleanup EXIT
export BLUESHELL_USER_DIR="$TEST_DIR/dolphin-user"
echo "Testing with isolated data in $TEST_DIR"

"$PYTHON" -m unittest discover -s tests -v
for mode in state visual; do
  if [ "$mode" = visual ] && [ "${1:-}" = "--state-only" ]; then
    continue
  fi
  options=()
  if [ "$mode" = visual ]; then
    options=(--vision --yolo-weights "$YOLO_WEIGHTS" --vision-device "$VISION_DEVICE")
  fi
  run="$TEST_DIR/$mode"
  echo "=== $mode training ==="
  "$PYTHON" train.py "$GAME" "$STATE" --envs 1 --replay-size 10000 --steps 2 \
    --save-every 1 --out "$run" "${options[@]}"
  test -s "$run/latest.pt" && test -s "$run/model_1.pt"
  echo "=== $mode playback ==="
  "$PYTHON" play.py "$GAME" "$STATE" --policy train.py --weights "$run/latest.pt" \
    --max-frames 8 --out "$run/play" --vision-device "$VISION_DEVICE"
  test -s "$run/play/summary.json"
  echo "=== $mode evaluation ==="
  "$PYTHON" evaluate.py "$GAME" "$run" --tracks "$TRACK" --start "$START" \
    --max-frames 8 --vision-device "$VISION_DEVICE"
  test -s "$run/eval.csv"
  "$PYTHON" -c '
import csv, json, os, sys
run, mode = sys.argv[1:]
with open(os.path.join(run, "config.json")) as f:
    config = json.load(f)
with open(os.path.join(run, "play", "summary.json")) as f:
    summary = json.load(f)
with open(os.path.join(run, "eval.csv"), newline="") as f:
    rows = list(csv.DictReader(f))
assert len(summary["episodes"]) == 1, "playback did not produce an episode"
assert len(rows) == 2, "evaluation did not process both checkpoints"
assert bool(config.get("vision")) == (mode == "visual"), "incorrect run configuration"
' "$run" "$mode"
done
echo "Training smoke tests passed."