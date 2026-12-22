#!/usr/bin/env bash
# One-time setup on an iLab machine (run from the repo root): bash slurm/setup_ilab.sh
# Builds headless Dolphin, makes a Python venv with torch, checks the game files.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)

echo "== disk"
df -h "$REPO" | tail -1
quota -s 2>/dev/null | tail -2 || true

echo "== game files"
test -f "$REPO/RMCE01.wbfs" || { echo "missing $REPO/RMCE01.wbfs (rsync it over)" >&2; exit 1; }
# test -f "$REPO/tracks/luigi_circuit/go/RMCE01.s01" || { echo "missing tracks/ (rsync it over)" >&2; exit 1; }
test -f "$REPO/track_files/luigi_circuit/go/RMCE01.s01" || { echo "missing track_files/ save states (rsync it over)" >&2; exit 1; }
test -f "$REPO/tracks/luigi_circuit.csv" || { echo "missing tracks/luigi_circuit.csv (checkpoint CSVs are in git)" >&2; exit 1; }
echo "ok"

echo "== python venv"
if [ ! -x "$REPO/.venv/bin/python" ]; then
  python3 -m venv "$REPO/.venv"
fi
# /tmp has a 2 GB per-user quota on iLab; torch+CUDA wheels need several GB to unpack
export TMPDIR="$REPO/.pip-tmp"; mkdir -p "$TMPDIR"
PIP_NET="--timeout 120 --retries 10 --resume-retries 20"
# CUDA 12.6 wheels from PyTorch's index: the default PyPI torch is CUDA 13 (needs driver >= 580)
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
"$REPO/.venv/bin/pip" install --quiet $PIP_NET --upgrade pip
"$REPO/.venv/bin/python" -c "import torch, numpy" 2>/dev/null || \
  "$REPO/.venv/bin/pip" install $PIP_NET --index-url "$TORCH_INDEX" torch numpy
"$REPO/.venv/bin/python" -c "import torch, numpy; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
rm -rf "$TMPDIR"

echo "== dolphin"
if [ ! -x "$REPO/dolphin-src/build/Binaries/dolphin-emu-nogui" ]; then
  bash "$REPO/linux/build_dolphin.sh" "$REPO/dolphin-src"
fi
ls -l "$REPO/dolphin-src/build/Binaries/dolphin-emu-nogui"

echo
echo "Setup done. Smoke test (no GPU, ~1 min, then cancel if it is fine):"
echo "  sbatch --export=ALL,STEPS=3000 --time=00:20:00 slurm/train_luigi.sbatch"
echo "Real run:"
echo "  sbatch -G 1 slurm/train_luigi.sbatch"
