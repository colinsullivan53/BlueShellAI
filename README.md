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

**Windows**:

Unzip Dolphin (2609a) to `dolphin/Dolphin-x64/` and `pip install vgamepad` (needs the ViGEmBus driver). 

## Training and evaluating

You need `RMCE01.wbfs`, a save state per track at `track_files/<track>/<start>/RMCE01.s01` (`<start>` is `go` or `countdown`; not in git), and the track's racing line CSV at `tracks/<track>.csv` (in git).

The agent sees only kart-relative information, so the same features mean the same thing on any track: speed, velocity along/across/vertical to its facing, surface, drift and boost state, items, and the angle to the racing line at fixed distances ahead (`LOOKAHEAD_DISTANCES`) plus the sideways offset from it (the CPU drivers' route, read from `tracks/<track>.csv`). See `OBSERVATIONS` in `config.py`.

```bash
python3 train.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01
python3 play.py RMCE01.wbfs track_files/luigi_circuit/go/RMCE01.s01 --policy train.py --weights runs/<run>/latest.pt --episodes 5
```

`train.py` writes `config.json` (hyperparameters, seed, git commit), `log.csv` (one row per episode: progress, return, lap times, speed, offroad/drift fractions, action usage) and `train_stats.csv` (loss, Q values, gradient norm, throughput) next to the checkpoints. Column meanings are commented at the top of `train.py`.

`evaluate.py` runs every `model_<step>.pt` greedily on every track that has a save state and a racing line CSV, and writes `eval.csv` (marking which track was trained on), for clean learning curves and generalisation comparisons:

```bash
python3 evaluate.py RMCE01.wbfs runs/<run> --every 2       # or: sbatch --export=ALL,RUN_DIR=runs/<run> slurm/eval_checkpoints.sbatch
```

`play.py` writes `summary.json`, plus `ep*.json` (per-step trace) and `ep*.svg` (top-down path coloured by speed) for each episode. 

To watch on Windows, add `--watch`. Watching runs at about 0.4x realtime since stock Dolphin can only frame-by-frame with hotkey spam.

