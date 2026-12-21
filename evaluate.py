# Greedy evaluation of every saved checkpoint of a training run, on one or more tracks.
# Gives clean learning curves (no epsilon noise) and, on tracks the agent never trained on,
# a measure of generalization.
#
#   python3 evaluate.py RMCE01.wbfs runs/<run>                       # every checkpoint, all tracks
#   (a track needs track_files/<track>/<start>/RMCE01.s01 and tracks/<track>.csv)
#   python3 evaluate.py RMCE01.wbfs runs/<run> --every 4 --tracks luigi_circuit mario_circuit
#
# Writes to the run directory:
#   eval.csv                     one row per (track, checkpoint, episode), columns in EVAL_COLUMNS
#   eval_traces/<track>.json     per-step trace of the last checkpoint on each track (path figures)
#   eval_traces/<track>.svg      top-down path coloured by speed, red dots = offroad
#
# Rows already in eval.csv are skipped, so an interrupted evaluation can be rerun to resume.
import argparse
import csv
import glob
import json
import os
import re

import torch

from blueshell.dolphin import default_user_dir
from blueshell.config import OBSERVATIONS
from blueshell.game import MKWiiEnv
from blueshell.track import TRACK_FILES_DIR, csv_path
from play import run_episode, svg
from train import ACTIONS, CsvLog, QNetwork, action_name, lap_times

EVAL_COLUMNS = [
    "step",            # training steps of the checkpoint (model_<step>.pt)
    # "track_files",           # track folder w/ game files name under tracks/
    "track",           # track name: save states in track_files/<track>/, racing line CSV at tracks/<track>.csv
    "trained_on",      # 1 if this is the track the run trained on, else 0 (unseen track)
    "episode",         # repeat index for this (track, checkpoint), from 0
    "why",             # how it ended: finished / stuck / timeout / error
    "progress_laps",   # laps of track covered (3.0 = full race)
    "return",          # undiscounted sum of rewards
    "length_steps",    # agent steps in the episode
    "finish_time_s",   # in-game race time if finished, else empty
    "lap1_s", "lap2_s", "lap3_s",   # time of each completed lap (not cumulative), else empty
    "mean_speed",      # average kart speed
    "offroad_frac",    # fraction of steps on grass/dirt
] + [action_name(a) for a in range(len(ACTIONS))]  # fraction of steps each action was chosen


def checkpoints(run_dir, every):
    # model_<step>.pt sorted by step; keep every Nth, always including the last one
    found = []
    for path in glob.glob(os.path.join(run_dir, "model_*.pt")):
        match = re.fullmatch(r"model_(\d+)\.pt", os.path.basename(path))
        if match:
            found.append((int(match.group(1)), path))
    found.sort()
    picked = found[::every]
    if found and found[-1] not in picked:
        picked.append(found[-1])
    return picked


def load_act(weights):
    # greedy policy: always the action with the highest Q value
    network = QNetwork()
    network.load_state_dict(torch.load(weights, map_location="cpu"))
    network.eval()

    def act(obs):
        with torch.no_grad():
            return int(network(torch.tensor([obs], dtype=torch.float32)).argmax())
    return act


def already_done(path):
    # (track, step, episode) triples already present in eval.csv
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path) as eval_file:
        return {(row["track"], int(row["step"]), int(row["episode"])) for row in csv.DictReader(eval_file)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("game")
    parser.add_argument("run_dir")
    # parser.add_argument("--tracks", nargs="+", help="track folder names (default: every folder in tracks/)")
    parser.add_argument("--tracks", nargs="+",
                        help="track names (default: every track with a save state in track_files/ and a CSV in tracks/)")
    parser.add_argument("--start", default="go", help="save state folder inside each track: go or countdown")
    parser.add_argument("--every", type=int, default=1, help="evaluate every Nth checkpoint (last always included)")
    parser.add_argument("--episodes", type=int, default=1,
                        help="episodes per (track, checkpoint); greedy + same save state should repeat "
                             "exactly, so run 2 once to confirm and then use 1")
    args = parser.parse_args()
    torch.set_num_threads(2)

    # tracks = args.tracks or sorted(
    #     name for name in os.listdir("tracks") if os.path.exists(os.path.join("tracks", name, args.start, "RMCE01.s01")))
    # a track needs its save state (track_files/<track>/<start>/RMCE01.s01) and its racing line CSV (tracks/<track>.csv)
    tracks = []
    for name in args.tracks or sorted(os.listdir(TRACK_FILES_DIR)):
        if not os.path.exists(os.path.join(TRACK_FILES_DIR, name, args.start, "RMCE01.s01")):
            print(f"skipping {name}: no save state in track_files/{name}/{args.start}/", flush=True)
        elif not os.path.exists(csv_path(name)):
            print(f"skipping {name}: no racing line CSV at tracks/{name}.csv", flush=True)
        else:
            tracks.append(name)
    models = checkpoints(args.run_dir, args.every)
    if not models:
        raise SystemExit(f"no model_*.pt in {args.run_dir}")

    # which track the run trained on, from the save state path in config.json
    trained_tracks = []
    config_path = os.path.join(args.run_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as config_file:
            # trained_state = os.path.normpath(json.load(config_file)["save_state"])
            run_config = json.load(config_file)
        trained_states = run_config["save_state"]
        if isinstance(trained_states, str):   # older runs trained on one save state
            trained_states = [trained_states]
        # save_state looks like .../track_files/<track>/<start>/RMCE01.s01
        trained_tracks = [os.path.normpath(state).split(os.sep)[-3] for state in trained_states]
        # checkpoints only work with the observations they were trained on
        if run_config.get("observations") != OBSERVATIONS:
            raise SystemExit(f"{args.run_dir} was trained with different observations than this code uses:\n"
                             f"  run:  {run_config.get('observations')}\n  code: {OBSERVATIONS}\n"
                             f"Check out the commit in its config.json (git.commit) to evaluate it.")

    out_csv = os.path.join(args.run_dir, "eval.csv")
    done = already_done(out_csv)
    log = CsvLog(out_csv, EVAL_COLUMNS)
    trace_dir = os.path.join(args.run_dir, "eval_traces")
    os.makedirs(trace_dir, exist_ok=True)
    print(f"{len(models)} checkpoints x {len(tracks)} tracks x {args.episodes} episodes -> {out_csv}", flush=True)

    try:
        for track in tracks:
            todo = [(step, path) for step, path in models
                    if any((track, step, e) not in done for e in range(args.episodes))]
            if not todo:
                continue
            # state = os.path.join("tracks", track, args.start, "RMCE01.s01")
            state = os.path.join(TRACK_FILES_DIR, track, args.start, "RMCE01.s01")
            trained_on = int(track in trained_tracks)

            # one Dolphin per track (the save state is fixed at launch), reused for every checkpoint
            user_dir = f"{default_user_dir()}-eval-{os.path.basename(os.path.normpath(args.run_dir))}"
            env = MKWiiEnv(args.game, save_state=state, speed=0, user_dir=user_dir)
            try:
                for step, path in todo:
                    act = load_act(path)
                    for episode in range(args.episodes):
                        if (track, step, episode) in done:
                            continue
                        result = run_episode(env, act)
                        trace = result["trace"]
                        n = max(len(trace), 1)
                        laps = (lap_times(result["lap_splits"]) + [None] * 3)[:3]
                        log.write({
                            "step": step, "track": track, "trained_on": trained_on, "episode": episode,
                            "why": result["why"], "progress_laps": result["progress"],
                            "return": result["return"], "length_steps": result["steps"],
                            "finish_time_s": result["finish_time"],
                            "lap1_s": laps[0], "lap2_s": laps[1], "lap3_s": laps[2],
                            "mean_speed": round(sum(t["speed"] for t in trace) / n, 3),
                            "offroad_frac": round(sum(t["offroad"] for t in trace) / n, 4),
                            **{action_name(a): round(sum(t["action"] == a for t in trace) / n, 4)
                               for a in range(len(ACTIONS))},
                        })
                        print(f"{track:<16} step {step:>9,}  ep{episode}  {result['why']:<8} "
                              f"progress {result['progress']:.3f}  finish {result['finish_time']}", flush=True)

                        # keep the path of the newest checkpoint for figures
                        if step == models[-1][0] and episode == 0:
                            with open(os.path.join(trace_dir, f"{track}.json"), "w") as trace_file:
                                json.dump(result, trace_file)
                            with open(os.path.join(trace_dir, f"{track}.svg"), "w") as svg_file:
                                svg_file.write(svg(trace, f"{track} model_{step}: {result['why']} "
                                                          f"{result['finish_time'] or ''}", env.track))
            finally:
                env.close()
    finally:
        log.close()


if __name__ == "__main__":
    main()
