# BlueShell AI
BlueShell is an AI agent trained to play Mario Kart Wii. It uses a Double DQN with multiple modifications to learn state and action values. 

## Possible Goals
- [✓] Complete time trial 
- [ ] Beat humans in time trial
- [ ] Complete versus race with CPUs, no items
- [ ] Complete versus race with CPUs, with items
- [ ] Win versus race with CPUs, with items
- [ ] Win versus race with Humans+CPUs, with items

## Files
- ```config.py``` contains static constants for agent training and memory offsets
- ```dolphin.py``` runs the game headlessly to lower processing demands and speed up simulation. 
- ```pipepad.py``` and ```xinput.py``` provide a programatic controller API for Dolphin on Linux and Windows 
- ```memory.py``` and ```mkwii.py``` address into Dolphin's RAM and extract game state values.
- ```game.py``` creates the agent game loop, with reset() and step(action)

The agent is presented with game information: 
```dolphin.py -> memory.py -> mkwii.py -> game.py -> Agent```

The agent chooses a game action:
```Agent -> game.py -> (pipepad.py or xinput.py) -> dolphin.py```


## Setup

**Linux / WSL**:

```bash
linux/build_dolphin.sh     # few mins, gcc 12+, cmake 3.25+, git, make 
```

The script clones Dolphin (2609a) into `~/dolphin-src`, patches it, and builds `dolphin-emu-nogui`. 

To build the regular Dolphin Qt GUI separately:

```bash
bash linux/build_dolphin_gui.sh  # optionally pass a Dolphin source directory
~/dolphin-src-gui/build-gui/Binaries/dolphin-emu
```

This also requires Qt 6 development packages (Core, Gui, Widgets and Svg), X11 and OpenGL/EGL development libraries, and a graphical desktop session. Qt 6.10 and later also require Qt's private development headers. The default source and build directories are separate from the headless build; when a source directory is supplied, the GUI is built in its `build-gui` subdirectory.

On Linux x86-64, the GUI dependencies can instead be installed in your home directory without root using micromamba:

```bash
mkdir -p "$HOME/.local/bin"
curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME/.local/bin" --strip-components=1 bin/micromamba
MAMBA_ROOT_PREFIX="$HOME/.local/share/micromamba" "$HOME/.local/bin/micromamba" create -y -p "$HOME/.local/share/blueshell/dolphin-gui-deps" -c conda-forge 'qt6-main<6.10' xorg-libxi libevdev libudev
JOBS=4 bash linux/build_dolphin_gui.sh
LD_LIBRARY_PATH="$HOME/.local/share/blueshell/dolphin-gui-deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ~/dolphin-src-gui/build-gui/Binaries/dolphin-emu
```

The build automatically detects that dependency directory. Set `BLUESHELL_GUI_DEPS` to use a different prefix, and adjust `LD_LIBRARY_PATH` accordingly when launching. `JOBS` controls build parallelism.

The GUI build is stock Dolphin: it does **not** implement BlueShell's headless control pipes, so it cannot currently be used with the Linux training or `--watch` workflow. Keep the patched headless build for those workflows.

**Windows**:

Unzip Dolphin (2609a) to `dolphin/Dolphin-x64/` and `pip install vgamepad` (needs the ViGEmBus driver). 

## Training and evaluating

You need `RMCE01.wbfs`, a save state per track at `track_files/<track>/<start>/RMCE01.s01` (`<start>` is `go` or `countdown`; not in git), and the track's checkpoint CSV at `tracks/<track>.csv` (in git).

The agent sees only kart-relative information, so the same features mean the same thing on any track: speed, velocity along/across/vertical to its facing, surface, drift and boost state, items, and the distance and angle to the next `TRACK_LOOKAHEAD` track checkpoints (the game's lines across the road, read from `tracks/<track>.csv`). See `OBSERVATIONS` in `config.py`.

```bash
python3 train.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01
python3 play.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01 --policy train.py --weights runs/<run>/latest.pt --episodes 5
```

`train.py` writes `config.json` (hyperparameters, seed, git commit), `log.csv` (one row per episode: progress, return, lap times, speed, offroad/drift fractions, action usage) and `train_stats.csv` (loss, Q values, gradient norm, throughput) next to the checkpoints. Column meanings are commented at the top of `train.py`.

### Experimental visual observations

Visual mode augments the existing RAM/track observations; it is **not** a vision-only agent. Each observation adds a downsampled 8×6 grayscale game image and, for each of six COCO classes (person, bicycle, car, motorcycle, bus, truck), the confidence and normalized bounding box of the strongest pretrained YOLO11 detection. Missing detections are zero. The YOLO weights are frozen; the DQN learns how to use these features. COCO is trained on real-world images, not Mario Kart objects, so detections may be poor or absent. Fine-tuned game-specific weights can be supplied with `--yolo-weights`.

Install the optional Python dependencies into the environment used for training, and rebuild the **headless** Dolphin to add the `FRAME` control command:

```bash
python -m pip install -r requirements-vision.txt
bash linux/build_dolphin.sh
python train.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01 --vision --envs 1 --replay-size 10000 --steps 10000 --out runs/vision-test
python play.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01 --policy train.py --weights runs/vision-test/latest.pt
python evaluate.py RMCE01.wbfs runs/vision-test
```

The first visual run downloads the pretrained `yolo11n.pt` if it is not already present. Ultralytics is distributed under AGPL-3.0 or a commercial license; review its terms before use. The detector weights and their SHA-256 are saved alongside the DQN checkpoint, and playback/evaluation automatically load and verify them. Keep that weights file with the run directory. State-only training and old checkpoints remain unchanged.

This mode uses headless Vulkan rather than the Null backend: it requires a working Vulkan device and can be much slower and use more memory than the original training. The GUI build is not needed. Each step requests a screenshot near the end of the frame skip and waits for PNG encoding; because Dolphin flushes at a later boundary, the image can lag the RAM state by approximately one frame. Reset advances two extra frames for the first image. `--vision-device 0` selects a CUDA device for YOLO (default: CPU); `--vision-backend` changes the Dolphin backend if supported. Start with one emulator, then increase `--envs` or `--replay-size` as resources permit. The short example produces `latest.pt`; `evaluate.py` evaluates numbered `model_*.pt` checkpoints, saved every 50,000 steps. Visual checkpoints currently cannot be used with `--watch`.

See [VISUAL_TRAINING.md](VISUAL_TRAINING.md) for the architecture, limitations, a live frame monitor, and the isolated training smoke tests in `linux/test_training.sh`.

`evaluate.py` runs every `model_<step>.pt` greedily on every track that has a save state and a checkpoint CSV, and writes `eval.csv` (marking which track was trained on), for clean learning curves and generalisation comparisons:

```bash
python3 evaluate.py RMCE01.wbfs runs/<run> --every 2       # or: sbatch --export=ALL,RUN_DIR=runs/<run> slurm/eval_checkpoints.sbatch
```

`play.py` writes `summary.json`, plus `ep*.json` (per-step trace) and `ep*.svg` (top-down path coloured by speed) for each episode. 

To watch on Windows, add `--watch`. Watching runs at about 0.4x realtime since stock Dolphin can only frame-by-frame with hotkey spam.

