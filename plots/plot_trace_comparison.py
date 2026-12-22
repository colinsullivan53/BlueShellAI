#!/usr/bin/env python3
"""Compare evaluation trajectories side by side using a shared speed color scale."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from blueshell.track import Track, csv_path


def load_trace(path):
    path = Path(path)
    with path.open() as source:
        result = json.load(source)
    steps = result.get("trace", [])
    if not steps:
        raise ValueError(f"{path}: trace is empty")
    positions = np.asarray([step["pos"] for step in steps], dtype=float)
    speeds = np.asarray([step["speed"] for step in steps], dtype=float)
    if positions.shape != (len(steps), 3) or not np.isfinite(positions).all() or not np.isfinite(speeds).all():
        raise ValueError(f"{path}: invalid positions or speed values")
    return {"track": path.stem, "result": result, "positions": positions, "speeds": speeds}


def plot_traces(traces, output, title=None):
    if not traces:
        raise ValueError("at least one trace is required")
    all_speeds = np.concatenate([trace["speeds"] for trace in traces])
    low, high = float(all_speeds.min()), float(all_speeds.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    norm = Normalize(vmin=low, vmax=high)
    fig, axes = plt.subplots(1, len(traces), figsize=(4.3 * len(traces), 6.4), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, wspace=0.01)
    for ax, trace in zip(axes[0], traces):
        positions, speeds, result = trace["positions"], trace["speeds"], trace["result"]
        track_file = Path(csv_path(trace["track"]))
        if track_file.exists():
            track = Track(str(track_file))
            ax.add_collection(LineCollection(list(track.lines.values()), colors="#cbd5e1", linewidths=0.8,
                                             alpha=0.8, zorder=0))
            ax.autoscale_view()
        # Points, rather than connected segments, avoid drawing false lines across respawn jumps.
        ax.scatter(positions[:, 0], positions[:, 2], c=speeds, norm=norm, cmap="viridis",
                   s=5, linewidths=0, zorder=2, rasterized=True)
        ax.scatter(*positions[0, [0, 2]], marker="o", s=48, facecolor="white", edgecolor="black",
                   linewidths=1, zorder=3)
        ax.scatter(*positions[-1, [0, 2]], marker="X", s=55, facecolor="#ef4444", edgecolor="black",
                   linewidths=0.7, zorder=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("World X (game units)")
        ax.set_ylabel("World Z (game units)")
        ax.set_title(f"{trace['track'].replace('_', ' ').title()}\n"
                     f"{result.get('why', 'unknown')} · {result.get('progress', 0):.3f} laps · "
                     f"reward {result.get('return', 0):.1f}", fontsize=11)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(alpha=0.15)
    fig.suptitle(title or "Vision Model: evaluation trajectories", fontsize=16)
    scalar = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
    scalar.set_array([])
    fig.colorbar(scalar, ax=list(axes[0]), location="bottom", shrink=0.6, pad=0.08,
                 label="Kart speed (game units; negative = reverse)")
    fig.legend(handles=[Line2D([], [], marker="o", color="black", markerfacecolor="white", linestyle="None", label="Start"),
                        Line2D([], [], marker="X", color="black", markerfacecolor="#ef4444", linestyle="None", label="End"),
                        Line2D([], [], color="#cbd5e1", linewidth=1.5, label="Track checkpoint lines")],
               loc="outside lower center", ncols=3, frameon=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="evaluation trace JSON files; filenames identify tracks")
    parser.add_argument("--output", required=True, type=Path, help="output plot path")
    parser.add_argument("--title", help="optional figure title")
    args = parser.parse_args()
    plot_traces([load_trace(path) for path in args.traces], args.output, args.title)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()