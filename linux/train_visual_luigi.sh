#!/usr/bin/env bash
# Train on Luigi Circuit, evaluate on every available track, then plot the results.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
GAME=${GAME:-$ROOT/RMCE01.wbfs}
START=${START:-go}
STEPS=${STEPS:-300000}
TRAIN_SECONDS=${TRAIN_SECONDS:-32400}  # 9 hours; evaluation and plotting are separate
ENVS=${ENVS:-1}
REPLAY_SIZE=${REPLAY_SIZE:-100000}
SAVE_EVERY=${SAVE_EVERY:-50000}
SEED=${SEED:-0}
EPISODES=${EPISODES:-3}
EVAL_EVERY=${EVAL_EVERY:-1}
EVAL_MAX_FRAMES=${EVAL_MAX_FRAMES:-10800}
VISION_DEVICE=${VISION_DEVICE:-cpu}
VISION_BACKEND=${VISION_BACKEND:-Vulkan}
YOLO_WEIGHTS=${YOLO_WEIGHTS:-yolo11n.pt}
RUN_DIR=${RUN_DIR:-$ROOT/runs/luigi-vision-$(date +%Y%m%d-%H%M%S)-$$}
LATEST_MODEL_DIR=${LATEST_MODEL_DIR:-$ROOT/model_weights}
LATEST_WEIGHTS="$LATEST_MODEL_DIR/latest.pt"

for name in STEPS TRAIN_SECONDS ENVS REPLAY_SIZE SAVE_EVERY EPISODES EVAL_EVERY EVAL_MAX_FRAMES; do
  if ! [[ ${!name} =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer." >&2
    exit 1
  fi
done
if ! [[ $SEED =~ ^(0|[1-9][0-9]*)$ ]] || ! [[ $START =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "SEED must be a non-negative integer and START must be a save-state folder name." >&2
  exit 1
fi
if (( REPLAY_SIZE < 10000 || STEPS < 10000 + 2 * ENVS )); then
  echo "Use REPLAY_SIZE >= 10000 and STEPS >= 10000 + 2 * ENVS so learning can start." >&2
  exit 1
fi
if ! command -v "$PYTHON" >/dev/null || [[ ! -f "$GAME" ]]; then
  echo "Python or the game image is missing; set PYTHON and GAME as needed." >&2
  exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to overwrite existing run directory: $RUN_DIR" >&2
  exit 1
fi
STATE="$ROOT/track_files/luigi_circuit/$START/RMCE01.s01"
if [[ ! -f "$STATE" || ! -f "$ROOT/tracks/luigi_circuit.csv" ]]; then
  echo "Luigi Circuit save state or checkpoint CSV is missing." >&2
  exit 1
fi

mkdir -p "$LATEST_MODEL_DIR"
if [[ -n ${INIT_WEIGHTS:-} && ! -f "$INIT_WEIGHTS" ]]; then
  echo "INIT_WEIGHTS does not exist: $INIT_WEIGHTS" >&2
  exit 1
fi

# On first use, seed the persistent location from the newest prior visual run.
if [[ -z ${INIT_WEIGHTS:-} && ! -f "$LATEST_WEIGHTS" ]]; then
  bootstrap_weights=""
  for candidate in "$ROOT"/runs/luigi-vision-*/latest.pt; do
    [[ -f "$candidate" ]] || continue
    if [[ -z "$bootstrap_weights" || "$candidate" -nt "$bootstrap_weights" ]]; then
      bootstrap_weights="$candidate"
    fi
  done
  if [[ -n "$bootstrap_weights" ]]; then
    temporary_weights="$LATEST_WEIGHTS.$$.tmp"
    cp "$bootstrap_weights" "$temporary_weights"
    mv -f "$temporary_weights" "$LATEST_WEIGHTS"
    echo "Seeded persistent weights from $bootstrap_weights"
  fi
fi

INIT_ARGS=()
if [[ -n ${INIT_WEIGHTS:-} ]]; then
  INIT_ARGS+=(--init-weights "$INIT_WEIGHTS")
elif [[ -f "$LATEST_WEIGHTS" ]]; then
  INIT_ARGS+=(--init-weights "$LATEST_WEIGHTS")
fi

# Always compare Luigi against at least one other track with both required files.
tracks=(luigi_circuit)
if [[ -n ${TRACKS:-} ]]; then
  read -r -a candidates <<< "$TRACKS"
else
  candidates=()
  for directory in "$ROOT"/track_files/*/; do
    [[ -d "$directory" ]] || continue
    candidates+=("$(basename "$directory")")
  done
fi
for track in "${candidates[@]}"; do
  [[ "$track" == luigi_circuit ]] && continue
  if ! [[ "$track" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Invalid track name: $track" >&2
    exit 1
  fi
  if [[ -f "$ROOT/track_files/$track/$START/RMCE01.s01" && -f "$ROOT/tracks/$track.csv" ]]; then
    already_added=false
    for existing in "${tracks[@]}"; do
      if [[ "$existing" == "$track" ]]; then already_added=true; break; fi
    done
    if [[ "$already_added" == false ]]; then tracks+=("$track"); fi
  elif [[ -n ${TRACKS:-} ]]; then
    echo "Requested track $track is missing its $START save state or checkpoint CSV." >&2
    exit 1
  else
    echo "Skipping $track: no $START save state or checkpoint CSV."
  fi
done
if (( ${#tracks[@]} < 2 )); then
  echo "At least one non-Luigi track with a save state and checkpoint CSV is required." >&2
  exit 1
fi

if ! "$PYTHON" -c 'import numpy, torch, PIL, ultralytics, matplotlib' >/dev/null; then
  echo "Install dependencies in the selected Python environment: requirements-vision.txt and requirements-plot.txt." >&2
  exit 1
fi
export BLUESHELL_USER_DIR="${BLUESHELL_USER_DIR:-$HOME/.local/share/blueshell/experiments/$(basename "$RUN_DIR")-$$}"
echo "Run directory: $RUN_DIR"
echo "Persistent latest weights: $LATEST_WEIGHTS"
if (( ${#INIT_ARGS[@]} )); then
  echo "Initializing from: ${INIT_ARGS[1]}"
else
  echo "No existing weights found; starting a new agent."
fi
echo "Training: Luigi Circuit (up to $STEPS steps or $TRAIN_SECONDS seconds, $ENVS environments, YOLO $VISION_DEVICE)"
echo "Evaluation tracks: ${tracks[*]}"
echo "Training Dolphin user directory: ${BLUESHELL_USER_DIR}-train0"
echo "Training and visual evaluation can take a long time."

"$PYTHON" -u train.py "$GAME" "$STATE" --vision --steps "$STEPS" --max-seconds "$TRAIN_SECONDS" --envs "$ENVS" \
  --replay-size "$REPLAY_SIZE" --save-every "$SAVE_EVERY" --seed "$SEED" --out "$RUN_DIR" \
  --vision-device "$VISION_DEVICE" --vision-backend "$VISION_BACKEND" --yolo-weights "$YOLO_WEIGHTS" \
  --latest-weights "$LATEST_WEIGHTS" "${INIT_ARGS[@]}"

# Plot training even if evaluation is interrupted or fails later.
"$PYTHON" plots/plot_experiment.py "$RUN_DIR"
if ! "$PYTHON" -u evaluate.py "$GAME" "$RUN_DIR" --tracks "${tracks[@]}" --start "$START" \
  --every "$EVAL_EVERY" --episodes "$EPISODES" --max-frames "$EVAL_MAX_FRAMES" \
  --vision-device "$VISION_DEVICE"; then
  echo "Evaluation failed; plotting any rows already recorded." >&2
  "$PYTHON" plots/plot_experiment.py "$RUN_DIR" || true
  exit 1
fi
"$PYTHON" plots/plot_experiment.py "$RUN_DIR"
echo "Done: $RUN_DIR"
echo "Metrics: $RUN_DIR/log.csv, $RUN_DIR/train_stats.csv, $RUN_DIR/eval.csv"
echo "Plots: $RUN_DIR/plots/"