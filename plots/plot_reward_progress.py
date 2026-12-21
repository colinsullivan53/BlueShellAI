#!/usr/bin/env python3
"""Plot per-episode reward against progress from evaluate.py's eval.csv."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_points(csv_path, step):
    points = defaultdict(list)
    with open(csv_path, newline="") as source:
        reader = csv.DictReader(source)
        required = {"step", "track", "episode", "progress_laps", "return", "why"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"missing CSV columns: {', '.join(sorted(required - set(reader.fieldnames or [])))}")
        for row in reader:
            if int(row["step"]) != step:
                continue
            progress, reward = float(row["progress_laps"]), float(row["return"])
            if not math.isfinite(progress) or not math.isfinite(reward):
                raise ValueError("progress and reward must be finite")
            points[row["track"]].append((progress, reward, row["why"]))
    if not points:
        raise ValueError(f"no evaluation rows for checkpoint {step}")
    return dict(points)


def plot_points(points, step, output):
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for track, episodes in sorted(points.items()):
        ax.scatter([ep[0] for ep in episodes], [ep[1] for ep in episodes],
                   s=65, alpha=0.65, edgecolors="white", linewidths=0.6,
                   label=f"{track.replace('_', ' ').title()} (n={len(episodes)})")
    ax.set_xlabel("Progress (laps)")
    ax.set_ylabel("Episode reward (undiscounted return)")
    ax.set_title(f"Reward vs. progress — checkpoint {step:,}")
    ax.grid(alpha=0.2)
    ax.legend(title="Track", loc="best")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="evaluation CSV produced by evaluate.py")
    parser.add_argument("--step", type=int, required=True, help="checkpoint training step")
    parser.add_argument("--output", required=True, help="output plot path (e.g. scatter.png)")
    args = parser.parse_args()
    points = load_points(args.csv, args.step)
    plot_points(points, args.step, args.output)
    for track, episodes in sorted(points.items()):
        n = len(episodes)
        print(f"{track}: n={n}, mean progress={sum(e[0] for e in episodes)/n:.3f} laps, "
              f"mean reward={sum(e[1] for e in episodes)/n:.3f}, "
              f"finished={sum(e[2] == 'finished' for e in episodes)}, "
              f"errors={sum(e[2] == 'error' for e in episodes)}")
    print(f"Saved {args.output}; identical episode results may overlap.")


if __name__ == "__main__":
    main()