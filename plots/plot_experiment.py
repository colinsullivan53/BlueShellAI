"""Plot the current training and greedy cross-track evaluation CSVs."""
import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    if not os.path.exists(path) or not os.path.getsize(path):
        return []
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def values(rows, key):
    points = [(number(row.get("step")), number(row.get(key))) for row in rows]
    return [(x, y) for x, y in points if x is not None and y is not None]


def series(ax, rows, key, title, ylabel):
    points = values(rows, key)
    if points:
        points.sort()
        ax.plot([p[0] for p in points], [p[1] for p in points], marker=".", linewidth=1.2)
    else:
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center", transform=ax.transAxes)
    ax.set(title=title, xlabel="Environment steps", ylabel=ylabel)
    ax.grid(alpha=0.25)


def training_figures(run_dir, out_dir):
    stats = read_rows(os.path.join(run_dir, "train_stats.csv"))
    episodes = read_rows(os.path.join(run_dir, "log.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, spec in zip(axes.flat, [
        ("loss", "DQN loss", "Mean Huber TD loss"),
        ("td_error", "TD error", "Mean absolute TD error"),
        ("mean_q", "Q-value", "Mean max Q"),
        ("grad_norm", "Gradient norm", "Mean norm before clipping"),
    ]):
        series(ax, stats, *spec)
    fig.suptitle("Training optimization (window averages)")
    fig.savefig(os.path.join(out_dir, "training_loss.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, spec in zip(axes.flat, [
        ("progress_laps", "Episode progress", "Laps progressed"),
        ("return", "Episode return", "Undiscounted return"),
        ("finish_time_s", "Finish time (finished episodes only)", "Seconds"),
        ("offroad_frac", "Off-road fraction", "Fraction of steps"),
    ]):
        series(ax, episodes, *spec)
    fig.suptitle("Luigi Circuit training episodes (exploratory policy)")
    fig.savefig(os.path.join(out_dir, "training_episodes.png"), dpi=150)
    plt.close(fig)
    if not stats:
        print("No training loss rows: learning may not have started (warmup is 10,000 transitions).")
    if not episodes:
        print("No completed training episodes were logged.")


def evaluation_series(rows, key):
    """Return per-track checkpoint means; finish times exclude non-finishers."""
    grouped = defaultdict(list)
    for row in rows:
        step = number(row.get("step"))
        if step is not None and row.get("track"):
            grouped[(row["track"], step)].append(row)
    result = {}
    for (track, step), group in sorted(grouped.items()):
        if key == "finish_rate":
            vals = [float(row.get("why") == "finished") for row in group]
        elif key == "error_rate":
            vals = [float(row.get("why") == "error") for row in group]
        else:
            eligible = [row for row in group if key != "finish_time_s" or row.get("why") == "finished"]
            vals = [v for row in eligible if (v := number(row.get(key))) is not None]
        entry = result.setdefault(track, {"trained": False, "points": []})
        entry["trained"] |= any(row.get("trained_on") == "1" for row in group)
        if vals:
            entry["points"].append((step, sum(vals) / len(vals)))
    return result


def evaluation_figure(run_dir, out_dir):
    rows = read_rows(os.path.join(run_dir, "eval.csv"))
    if not rows:
        print("No evaluation rows yet; skipping generalization plot.")
        return
    specs = [
        ("progress_laps", "Progress", "Mean laps progressed"),
        ("return", "Return", "Mean undiscounted return"),
        ("finish_rate", "Finish rate", "Fraction of episodes"),
        ("finish_time_s", "Finish time (finished only)", "Mean seconds"),
        ("mean_speed", "Speed", "Mean speed"),
        ("offroad_frac", "Off-road", "Mean fraction of steps"),
        ("error_rate", "Errors", "Fraction of episodes"),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), layout="constrained")
    for ax, (key, title, ylabel) in zip(axes.flat, specs):
        drew = False
        for track, result in evaluation_series(rows, key).items():
            points = result["points"]
            if points:
                label = track.replace("_", " ") + (" (trained)" if result["trained"] else " (unseen)")
                ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", markersize=3,
                        linewidth=1.3, label=label)
                drew = True
        if not drew:
            ax.text(0.5, 0.5, "No data yet", ha="center", va="center", transform=ax.transAxes)
        ax.set(title=title, xlabel="Training steps", ylabel=ylabel)
        ax.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle("Greedy evaluation by track (mean over episodes)")
    fig.savefig(os.path.join(out_dir, "generalization.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="plot directory (default: RUN_DIR/plots)")
    args = parser.parse_args()
    if not os.path.isdir(args.run_dir):
        parser.error("run directory does not exist")
    out = args.out or os.path.join(args.run_dir, "plots")
    os.makedirs(out, exist_ok=True)
    training_figures(args.run_dir, out)
    evaluation_figure(args.run_dir, out)
    print(f"Plots written to {out}")


if __name__ == "__main__":
    main()