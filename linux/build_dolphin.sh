#!/usr/bin/env bash
# Build headless Dolphin; Requires gcc/g++ >= 12, cmake >= 3.25, git, make
set -euo pipefail
TAG=2609a
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -n "${1:-}" ]; then DEST=$1
elif [ -d "$HERE/../dolphin-src" ]; then DEST=$(cd "$HERE/../dolphin-src" && pwd)
else DEST=$HOME/dolphin-src; fi

ver() { [ "$(printf '%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # $1 >= $2

CMV=$(cmake --version | head -1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?')
GCCV=$("${CXX:-g++}" -dumpfullversion -dumpversion | head -1)
ver "$CMV" 3.25 || { echo "cmake $CMV < 3.25 (try: pip install --user cmake)" >&2; exit 1; }
ver "$GCCV" 12 || { echo "${CXX:-g++} $GCCV < 12 (try: module load gcc/12+, or set CXX/CC)" >&2; exit 1; }
echo "toolchain ok: cmake $CMV, ${CXX:-g++} $GCCV, $(nproc) cpus"

if [ ! -d "$DEST/.git" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/dolphin-emu/dolphin.git "$DEST"
fi
cd "$DEST"
git submodule update --init --recursive --depth 1 -j 8
cp "$HERE/PlatformHeadless.cpp" Source/Core/DolphinNoGUI/PlatformHeadless.cpp

mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DLINUX_LOCAL_DEV=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DENABLE_HEADLESS=ON -DENABLE_NOGUI=ON -DENABLE_QT=OFF -DENABLE_X11=OFF -DENABLE_EGL=OFF \
  -DENABLE_EVDEV=OFF -DENABLE_SDL=OFF -DENABLE_ALSA=OFF -DENABLE_PULSEAUDIO=OFF \
  -DENABLE_CUBEB=OFF -DENABLE_LLVM=OFF -DENABLE_TESTS=OFF -DENABLE_HWDB=OFF \
  -DUSE_DISCORD_PRESENCE=OFF -DUSE_MGBA=OFF -DENABLE_AUTOUPDATE=OFF \
  -DUSE_RETRO_ACHIEVEMENTS=OFF -DENABLE_ANALYTICS=OFF -DUSE_UPNP=OFF
make -j"$(nproc)" dolphin-nogui
ln -sfn ../../Data/Sys Binaries/Sys

echo
echo "Built: $DEST/build/Binaries/dolphin-emu-nogui" 
