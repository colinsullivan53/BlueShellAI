# Experimental visual training

## Overview

BlueShell previously trained a dueling Double DQN exclusively on Mario Kart Wii RAM and track-checkpoint measurements while Dolphin used the Null video backend. The optional `--vision` mode keeps those measurements and adds observations extracted from rendered game images. It does not replace the original agent with YOLO, and it is not vision-only.

The data path for each action is:

1. The agent sends controller input to the patched headless Dolphin.
2. Dolphin steps the game, rendering with Vulkan by default, and writes a requested screenshot.
3. Python waits for the PNG to be complete and extracts visual features.
4. The environment appends those features to its existing RAM/track observations.
5. The same dueling Double DQN chooses actions and learns from n-step replay transitions.

The original state-only mode remains the default. Its observation schema, network size, checkpoints, and Null backend remain compatible with existing runs.

## What the agent sees

The existing observation has 20 scalar values: kart motion, terrain, drift/boost, item state, and relative track checkpoint information. Visual mode appends 78 values:

- 48 grayscale pixel intensities, obtained by resizing the rendered image to 8×6 and scaling to [0, 1].
- 30 YOLO values: for each of the COCO classes person, bicycle, car, motorcycle, bus, and truck, the confidence and normalized center-x, center-y, width and height of the highest-confidence detection. All five values are zero when the class is absent.

The 98-value combined vector enters the existing DQN. The 48-pixel representation retains coarse scene information even when the detector finds nothing. It is intentionally small to keep replay storage practical; it loses fine detail and color. The pretrained YOLO11 nano detector is frozen and uses 320-pixel inference with a confidence threshold of 0.1. It is not trained on Mario Kart, and these COCO classes are not a complete set of game objects. Detection quality on the game is unknown and may be poor. `--yolo-weights` accepts other compatible Ultralytics detection weights, including weights fine-tuned on game images.

## Capture and synchronization

`linux/PlatformHeadless.cpp` adds a `FRAME n` control-pipe command. Like `STEP n`, it advances a paused emulator, but it requests a screenshot near the end of the advance. `blueshell/pipepad.py` exposes that command, and `blueshell/vision.py` deletes the previous screenshot, waits for the new PNG to decode completely, and reports a timeout or Dolphin exit instead of silently reusing an old file. The emulator's user directory separates concurrent workers' screenshots.

Dolphin's frame-dump pipeline is asynchronous: the code requests the image during the penultimate stepped frame and uses the next frame boundary to flush the readback. The image may lag the RAM observation by approximately one frame; exact frame synchronization is not guaranteed. Reset advances two extra frames after loading the save state to obtain the initial image. Visual mode requires a frame skip of at least two.

The Null backend cannot provide images. Visual mode needs a working rendering backend, normally Vulkan, and a compatible GPU/driver. The desktop Qt GUI build is not involved, and visual checkpoints currently cannot be played with `--watch`. PNG encoding, GPU readback, and detector inference add significant overhead compared with state-only training.

## Watch captured frames

While training with `--vision`, start the monitor in another terminal:

```bash
.venv/bin/python visual_monitor.py
```

Open <http://127.0.0.1:8765/> in a browser on the same machine. The left panel shows the latest screenshot sent to the visual encoder; the right panel shows the exact 8×6 grayscale pixel features, enlarged. YOLO receives the source screenshot, but its detection boxes are not drawn. The preview polls for the latest frame and may skip frames; its status reports when no recent frames are available. It does not record video or modify training. State-only training uses the Null renderer and produces no visual frames.

The monitor defaults to training environment 0. Use `--env 1` for the second environment, or `--user-dir /path/to/dolphin-user-train0` to specify its exact Dolphin user directory. If `BLUESHELL_USER_DIR` was set for training, set it to the same value for the monitor or pass `--user-dir`. Use `--port` if 8765 is already occupied. The server listens only on localhost; for a remote machine, use SSH local port forwarding to access it from your browser. The process displaying the browser does not need the Dolphin GUI.

## Training and checkpoints

Install the optional Python packages and rebuild the headless Dolphin once after updating its C++ patch:

```bash
python -m pip install -r requirements-vision.txt
bash linux/build_dolphin.sh
```

Then start a visual run, for example:

```bash
python train.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01 --vision --envs 1 --replay-size 10000 --steps 10000 --out runs/vision-test
```

The first run downloads `yolo11n.pt` if needed. The detector defaults to CPU; `--vision-device 0` selects CUDA device 0, and `--vision-backend` changes the Dolphin backend. `--envs`, `--replay-size`, and `--save-every` adjust worker count, replay capacity, and numbered-checkpoint interval. The defaults remain three workers, 500,000 replay entries, and a checkpoint every 50,000 steps. The visual replay's two observation arrays alone use about 392 MB at the default capacity, before other replay data and process overhead.

Training copies the YOLO weights into the run directory and records their SHA-256, observation schema, backend, and Ultralytics version in `config.json`. Keep the copied detector weights with the DQN checkpoints. Playback and evaluation recreate the visual encoder and verify the saved weights. They reject incompatible schemas or changed detector weights. The pretrained detector and Ultralytics are third-party software; Ultralytics offers AGPL-3.0 and commercial licensing, so review the applicable terms.

`play.py` loads `latest.pt` or another checkpoint. `evaluate.py` evaluates numbered `model_*.pt` checkpoints, not `latest.pt`. Both accept `--vision-device`; their `--max-frames` option limits episode length for short tests. Changing that limit also changes the resulting evaluation, so use the same setting for comparisons.

## Repeatable tests

After installing the game, save state, Python dependencies, pretrained weights, and patched Dolphin, run:

```bash
bash linux/test_training.sh
```

The script runs the unit tests, then starts isolated one-worker state-only and visual training runs, writes numbered and latest checkpoints, and exercises playback and evaluation with short episodes. It uses a fresh temporary directory and a separate `BLUESHELL_USER_DIR`, so it does not overwrite existing training runs or Dolphin user directories. Temporary outputs are deleted on exit; set `KEEP_TEST_OUTPUT=1` to retain them. `PYTHON`, `GAME`, `TRACK`, `START`, `DOLPHIN_EXE`, `YOLO_WEIGHTS`, and `VISION_DEVICE` can be overridden. Run with `--state-only` to skip the visual emulator run, though the Python unit tests still require the optional vision dependencies.

These are smoke tests, not evidence that the visual agent has learned to race. They run only two environment steps per mode; the normal learning threshold is 10,000 steps. A separate unit test performs an actual optimizer update on synthetic visual replay data. Longer experiments and comparisons against the state-only baseline are still needed to establish whether visual features improve performance.