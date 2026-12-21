#!/usr/bin/env bash
# Build Dolphin's Qt GUI; requires gcc/g++ >= 12, cmake >= 3.25, git, make,
# and Qt 6 (Core, Gui, Widgets, Svg) and X11/OpenGL development libraries.
set -euo pipefail
TAG=2609a
DEST=${1:-$HOME/dolphin-src-gui}
GUI_DEPS=${BLUESHELL_GUI_DEPS:-$HOME/.local/share/blueshell/dolphin-gui-deps}

# Optionally use a user-local dependency prefix instead of system packages.
if [ -d "$GUI_DEPS" ]; then
  export CMAKE_PREFIX_PATH="$GUI_DEPS${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  export PKG_CONFIG_PATH="$GUI_DEPS/lib/pkgconfig:$GUI_DEPS/share/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  export LD_LIBRARY_PATH="$GUI_DEPS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # Dolphin's bundled hidapi also uses a bare include and -ludev.
  export CPATH="$GUI_DEPS/include${CPATH:+:$CPATH}"
  export LIBRARY_PATH="$GUI_DEPS/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  echo "Using GUI dependencies in $GUI_DEPS"
fi

ver() { [ "$(printf '%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }

CMV=$(cmake --version | head -1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?')
GCCV=$("${CXX:-g++}" -dumpfullversion -dumpversion | head -1)
ver "$CMV" 3.25 || { echo "cmake $CMV < 3.25 (try: pip install --user cmake)" >&2; exit 1; }
ver "$GCCV" 12 || { echo "${CXX:-g++} $GCCV < 12 (try: module load gcc/12+, or set CXX/CC)" >&2; exit 1; }
echo "toolchain ok: cmake $CMV, ${CXX:-g++} $GCCV, $(nproc) cpus"

if [ ! -d "$DEST/.git" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/dolphin-emu/dolphin.git "$DEST"
fi
DEST=$(cd "$DEST" && pwd)
if ! git -C "$DEST" rev-parse --verify "$TAG^{commit}" >/dev/null 2>&1 ||
   [ "$(git -C "$DEST" rev-parse HEAD)" != "$(git -C "$DEST" rev-parse "$TAG^{commit}")" ]; then
  echo "Expected Dolphin $TAG in $DEST; use a different destination or check out that tag." >&2
  exit 1
fi
git -C "$DEST" submodule update --init --recursive --depth 1 -j 8

# Keep the GUI build separate from any existing headless build in this checkout.
cmake -S "$DEST" -B "$DEST/build-gui" \
  -DCMAKE_BUILD_TYPE=Release -DLINUX_LOCAL_DEV=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DENABLE_QT=ON -DENABLE_NOGUI=OFF -DENABLE_HEADLESS=OFF -DENABLE_X11=ON -DENABLE_EGL=ON \
  -DENABLE_LLVM=OFF -DENABLE_TESTS=OFF -DUSE_DISCORD_PRESENCE=OFF -DUSE_MGBA=OFF \
  -DENABLE_AUTOUPDATE=OFF -DUSE_RETRO_ACHIEVEMENTS=OFF -DENABLE_ANALYTICS=OFF -DUSE_UPNP=OFF
cmake --build "$DEST/build-gui" --parallel "${JOBS:-$(nproc)}" --target dolphin-emu
ln -sfn ../../Data/Sys "$DEST/build-gui/Binaries/Sys"

echo
echo "Built: $DEST/build-gui/Binaries/dolphin-emu"