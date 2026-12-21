# Run and evaluate a policy, or replay a saved run
# python3 play.py GAME STATE --policy POLICY.py [--weights FILE] [--episodes N] [--watch]
# python3 play.py GAME STATE --replay runs/x/ep0.json --watch
# policy file defines load(weights_path) -> act(obs) -> action index
import argparse
import importlib.util
import json
import os
import sys
import time

import torch

from blueshell.config import OBSERVATIONS
from blueshell.game import MKWiiEnv
from train import QNetwork

def load_policy(path, weights, obs_names=OBSERVATIONS):
    spec = importlib.util.spec_from_file_location("policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # weights only work with the observations they were trained on (config.json is saved next to them)
    config_path = os.path.join(os.path.dirname(weights), "config.json")
    if os.path.exists(config_path):
        with open(config_path) as config_file:
            trained_observations = json.load(config_file).get("observations")
        if trained_observations != obs_names:
            raise SystemExit(f"{weights} was trained with different observations than this code uses:\n"
                             f"  run:  {trained_observations}\n  code: {obs_names}\n"
                             f"Check out the commit in its config.json (git.commit) to play it.")

    network = QNetwork(len(obs_names))
    network.load_state_dict(torch.load(weights, map_location="cpu"))
    network.eval()

    def act(obs):
        with torch.no_grad():
            q_values = network(torch.tensor([obs], dtype=torch.float32))
        return int(q_values.argmax())
    return act


def run_episode(env, act=None, replay=None):
    obs = env.reset()
    trace = []
    progress = 0.0
    total_reward = 0.0
    info = {}
    done = False

    while not done:
        if replay is not None:
            if len(trace) >= len(replay):
                break
            action = replay[len(trace)]
        else:
            action = int(act(obs))

        obs, reward, done, info = env.step(action)
        progress += info["progress"]
        total_reward += reward
        if info.get("why") == "error":
            break
        trace.append({
            "frame": info["frame"],
            "action": action,
            "pos": [round(v, 1) for v in info["pos"]],
            "speed": round(info["speed"], 2),
            "offroad": info["offroad"],
            "checkpoint": info["checkpoint"],
        })

    return {
        "why": info.get("why") or "replay_end",
        "finish_time": info.get("finish_time"),
        "lap_splits": env.game.lap_splits(),
        "progress": round(progress, 4),   # laps
        "return": round(total_reward, 3), # undiscounted sum of rewards
        "steps": len(trace),
        "trace": trace,
    }


# def svg(trace, title):
def svg(trace, title, track=None):
    # top-down path, blue (slow) -> red (fast), red dots offroad; grey lines = track checkpoints if track given
    size, margin = 800, 30
    if not trace:
        return f"<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}'></svg>"
    xs = [step["pos"][0] for step in trace]
    zs = [step["pos"][2] for step in trace]
    if track is not None:   # widen the view so every checkpoint line fits
        for left, right in track.lines.values():
            xs += [left[0], right[0]]
            zs += [left[1], right[1]]
    span = max(max(xs) - min(xs), max(zs) - min(zs), 1.0)
    top_speed = max(max(step["speed"] for step in trace), 1.0)

    def point(step):
        x = margin + (step["pos"][0] - min(xs)) / span * (size - 2 * margin)
        y = margin + (step["pos"][2] - min(zs)) / span * (size - 2 * margin)
        return x, y

    lines = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size + 40}' style='background:#111'>",
        f"<text x='10' y='{size + 25}' fill='#ddd' font-family='monospace'>{title}</text>",
    ]
    if track is not None:
        for checkpoint, (left, right) in track.lines.items():
            x1, y1 = point({"pos": (left[0], 0, left[1])})
            x2, y2 = point({"pos": (right[0], 0, right[1])})
            lines.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='#555' stroke-width='1.5'/>")
            lines.append(f"<text x='{x1:.1f}' y='{y1:.1f}' fill='#888' font-family='monospace' font-size='11'>{checkpoint}</text>")
    for previous, step in zip(trace, trace[1:]):
        x1, y1 = point(previous)
        x2, y2 = point(step)
        fast = min(step["speed"] / top_speed, 1.0)
        color = f"rgb({int(255 * fast)},60,{int(255 * (1 - fast))})"
        lines.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' stroke-width='3'/>")
    for step in trace:
        if step["offroad"]:
            x, y = point(step)
            lines.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='2.5' fill='#f33'/>")
    lines.append("</svg>")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("game")
    parser.add_argument("state")
    parser.add_argument("--policy", help="policy .py file with load(weights) -> act(obs)")
    parser.add_argument("--weights")
    parser.add_argument("--replay", help="ep*.json from an earlier run")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=60 * 180, help="maximum frames per episode")
    parser.add_argument("--watch", action="store_true", help="visible window at realtime speed")
    parser.add_argument("--vision-device", default="cpu", help="YOLO inference device for visual checkpoints")
    parser.add_argument("--out")
    args = parser.parse_args()

    act = None
    replay = None
    vision = None
    vision_settings = None
    if args.replay:
        with open(args.replay) as replay_file:
            replay = [step["action"] for step in json.load(replay_file)["trace"]]
        name = "replay-" + os.path.splitext(os.path.basename(args.replay))[0]
    elif args.policy:
        if not args.weights:
            parser.error("--policy requires --weights")
        config_path = os.path.join(os.path.dirname(args.weights), "config.json")
        obs_names = OBSERVATIONS
        if os.path.exists(config_path):
            with open(config_path) as f:
                run_config = json.load(f)
            vision_settings = run_config.get("vision")
            if vision_settings:
                if args.watch:
                    parser.error("visual checkpoints currently require headless capture; --watch is unsupported")
                from blueshell.vision import load_run_vision, observations
                vision = load_run_vision(os.path.dirname(args.weights), run_config, args.vision_device)
                obs_names = observations(True)
        act = load_policy(args.policy, args.weights, obs_names)
        name = os.path.splitext(os.path.basename(args.policy))[0]
    else:
        parser.error("need --policy or --replay")

    out = args.out or os.path.join("runs", f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out, exist_ok=True)

    if vision:
        video, speed = vision_settings["backend"], 0
    elif not args.watch:
        video, speed = "Null", 0
    elif sys.platform == "win32":
        video, speed = "D3D11", 1.0
    else:
        video, speed = "OGL", 1.0

    env = MKWiiEnv(args.game, save_state=args.state, video=video, speed=speed, vision=vision,
                   max_frames=args.max_frames)
    results = []
    try:
        for episode in range(args.episodes):
            result = run_episode(env, act, replay)

            if result["finish_time"]:
                finish = f"{result['finish_time']:.3f}s"
            else:
                finish = "-"
            print(f"ep{episode}: {result['why']:<10} finish {finish:<9} laps {result['lap_splits']} "
                  f"progress {result['progress']:.3f}", flush=True)

            with open(os.path.join(out, f"ep{episode}.json"), "w") as json_file:
                json.dump(result, json_file)
            with open(os.path.join(out, f"ep{episode}.svg"), "w") as svg_file:
                # svg_file.write(svg(result["trace"], f"{name} ep{episode}: {result['why']} {finish}"))
                svg_file.write(svg(result["trace"], f"{name} ep{episode}: {result['why']} {finish}", env.track))

            del result["trace"]
            results.append(result)
    finally:
        env.close()

    finish_times = [result["finish_time"] for result in results if result["finish_time"]]
    summary = {
        "finished": f"{len(finish_times)}/{len(results)}",
        "best_time": min(finish_times) if finish_times else None,
        "mean_progress": round(sum(result["progress"] for result in results) / len(results), 4),
        "episodes": results,
    }
    with open(os.path.join(out, "summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=1)
    print(f"finished {summary['finished']}  best {summary['best_time']}  "
          f"mean progress {summary['mean_progress']}  -> {out}/")


if __name__ == "__main__":
    main()
