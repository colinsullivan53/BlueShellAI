# Report figures for every runs/luigi_circuit-go-* run. Each figure is one function: to drop a figure,
# comment out its line in main().
#   python3 plots/report-figures.py        -> plots/figures/*.png and *.pdf
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

REPO = Path(__file__).resolve().parent.parent      # BlueShellAI/, wherever the script is run from
sys.path.insert(0, str(REPO))                       # so `blueshell` imports work from plots/
from blueshell.track import Track, csv_path         # noqa: E402  (checkpoint lines for the path figure)

RUNS_DIR = REPO / "runs"
RUN_PREFIX = "luigi_circuit-go-"
OUT_DIR = REPO / "plots" / "figures"
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]   # one color per run, in order
TABLE_RUN = "luigi_circuit-go-2041916"   # run summarized in the best-models table (track-checkpoint agent)


# ---- finding and loading runs ---------------------------------------------------------------

def find_runs():
    # every runs/luigi_circuit-go-* folder that has a log.csv, oldest job first
    return sorted(d for d in RUNS_DIR.glob(RUN_PREFIX + "*") if (d / "log.csv").exists())


def run_config(run_dir):
    return json.loads((run_dir / "config.json").read_text())


def run_label(run_dir):
    # legend name: which observations the run used, plus its job id
    kind = "track checkpoints" if "cp1_dist" in run_config(run_dir)["observations"] else "world coordinates"
    return f"{kind} ({run_dir.name.removeprefix(RUN_PREFIX)})"


def load_logs(runs):
    # every run's log.csv stacked into one table, with a "run" column saying which run each row is from
    frames = []
    for run_dir in runs:
        frames.append(pd.read_csv(run_dir / "log.csv").assign(run=run_label(run_dir)))
    return pd.concat(frames, ignore_index=True)


def load_evals(runs):
    # same for eval.csv; runs without one (not evaluated yet) are skipped
    frames = [pd.read_csv(d / "eval.csv").assign(run=run_label(d)) for d in runs if (d / "eval.csv").exists()]
    return pd.concat(frames, ignore_index=True)


def smooth(series, window):
    # rolling mean over the last `window` episodes; min_periods=1 so the first few aren't blank
    return series.rolling(window=window, min_periods=1).mean()


def save(fig, name):
    # write PNG (slides) and PDF (sharp in the paper), then free the figure's memory
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT_DIR / f"{name}.png")
    return OUT_DIR / f"{name}.png"


# ---- figure 1 ---------------------------------------------------------------------------------
# Graph 1: Training curve (old observations vs new) on Luigi Circuit from log.csv.
# Two panels side by side
# Left: Laps completed per episode
# Right: finish time, using only episodes that finished
# Axes: training steps in millions
# Lines: one per run, smoothed with rolling mean; raw episodes as faint dots behind
# Marker: a dashed vertical line at 0.5M steps

def plot_training_curve(logs, colors, epsilon_floor_step):
    fig, (ax_laps, ax_time) = plt.subplots(1, 2, figsize=(12, 4.5))

    for label, run in logs.groupby("run", sort=False):
        steps = run["step"] / 1e6
        ax_laps.scatter(steps, run["progress_laps"], s=2, alpha=0.12, color=colors[label])
        ax_laps.plot(steps, smooth(run["progress_laps"], 50), color=colors[label], linewidth=2, label=label)

        finished = run[run["why"] == "finished"]
        ax_time.scatter(finished["step"] / 1e6, finished["finish_time_s"], s=2, alpha=0.12, color=colors[label])
        ax_time.plot(finished["step"] / 1e6, smooth(finished["finish_time_s"], 20),
                     color=colors[label], linewidth=2, label=label)

    for ax in (ax_laps, ax_time):
        ax.axvline(epsilon_floor_step / 1e6, linestyle="--", color="gray", linewidth=1)
        ax.grid(alpha=0.3)
    ax_laps.text(epsilon_floor_step / 1e6, 0.1, " exploration\n reaches 5%", color="gray", fontsize=8)
    ax_laps.set(title="Luigi Circuit: laps completed per training episode",
                xlabel="training steps (millions)", ylabel="laps completed (3 = full race)", ylim=(0, 3.15))
    ax_time.set(title="Luigi Circuit: race time of finished episodes",
                xlabel="training steps (millions)", ylabel="race time (s)")
    ax_laps.legend(loc="lower right")
    return save(fig, "1_training_curve")


# ---- figure 2 ---------------------------------------------------------------------------------
# Generalization: greedy evaluation of each saved model on every track (eval.csv).
# One panel per track (trained track first); laps completed vs the model's training step; one line per run.

def plot_generalization(evals, colors):
    trained = evals.loc[evals["trained_on"] == 1, "track"].iloc[0]
    tracks = [trained] + sorted(t for t in evals["track"].unique() if t != trained)
    fig, axes = plt.subplots(1, len(tracks), figsize=(4 * len(tracks), 4), sharey=True)

    for ax, track in zip(axes, tracks):
        for label, run in evals[evals["track"] == track].groupby("run", sort=False):
            run = run.sort_values("step")
            ax.plot(run["step"] / 1e6, run["progress_laps"], marker="o", markersize=4,
                    color=colors[label], label=label)
            done = run[run["why"] == "finished"]   # ring the models that finished the race
            ax.scatter(done["step"] / 1e6, done["progress_laps"], s=90, facecolors="none",
                       edgecolors=colors[label], linewidths=1.5)
        ax.axhline(3, color="gray", linewidth=0.8, linestyle=":")
        name = track.replace("_", " ").title()
        ax.set(title=f"{name} (trained)" if track == trained else f"{name} (unseen)",
               xlabel="training steps of model (millions)", ylim=(-0.05, 3.2))
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("laps completed (greedy, 3 = full race)")
    axes[0].legend(loc="center right", fontsize=8)
    fig.suptitle("Generalization: each saved model driven on every track (rings = finished race)", y=1.02)
    return save(fig, "2_generalization")


# ---- figure 3 ---------------------------------------------------------------------------------
# Driving paths of each run's final model (eval_traces/<track>.json), top-down, colored by speed,
# with the track checkpoint lines in grey. Rows = runs, columns = tracks.

def plot_paths(runs, tracks):
    fig, axes = plt.subplots(len(runs), len(tracks), figsize=(3.6 * len(tracks), 3.6 * len(runs)), squeeze=False)
    norm = plt.Normalize(0, 120)   # same speed -> color mapping in every panel, so one colorbar fits all
    collection = None

    for row, run_dir in zip(axes, runs):
        for ax, track in zip(row, tracks):
            ax.set_aspect("equal")
            ax.axis("off")
            for (lx, lz), (rx, rz) in Track(csv_path(track)).lines.values():
                ax.plot([lx, rx], [lz, rz], color="lightgray", linewidth=0.8, zorder=1)

            path = run_dir / "eval_traces" / f"{track}.json"
            if not path.exists():
                ax.set_title(f"{track}\n(no trace)", fontsize=9)
                continue
            result = json.loads(path.read_text())
            trace = pd.DataFrame(result["trace"])
            x, z = trace["pos"].str[0].to_numpy(), trace["pos"].str[2].to_numpy()

            points = np.column_stack([x, z])
            segments = np.stack([points[:-1], points[1:]], axis=1)   # step i -> step i+1
            collection = LineCollection(segments, cmap="plasma", norm=norm, linewidths=2, zorder=2)
            collection.set_array(trace["speed"].to_numpy()[1:])
            ax.add_collection(collection)
            ax.scatter(x[0], z[0], color="black", s=20, zorder=3)      # start position
            ax.autoscale()
            ax.invert_yaxis()                                         # same orientation as the SVGs
            outcome = (f"finished {result['finish_time']:.1f}s" if result["why"] == "finished"
                       else f"{result['why']} after {result['progress']:.2f} laps")
            ax.set_title(f"{track.replace('_', ' ').title()}\n{run_label(run_dir)}\n{outcome}", fontsize=9)

    if collection is not None:
        fig.colorbar(collection, ax=axes, shrink=0.6, label="kart speed")
    fig.suptitle("Final model's path on each track (dot = start, grey = track checkpoints)")
    return save_no_layout(fig, "3_paths")


def save_no_layout(fig, name):
    # like save(), but without tight_layout, which can't place a colorbar shared by many panels
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT_DIR / f"{name}.png")
    return OUT_DIR / f"{name}.png"


# ---- figure 4 ---------------------------------------------------------------------------------
# Behaviour over training (log.csv): offroad fraction for every run, and each run's mix of actions,
# with the 13 actions grouped into 6 kinds.

ACTION_KINDS = ["straight", "turn", "drift", "coast", "brake", "item"]
KIND_COLORS = ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#937860", "#ccb974"]


def action_kind(column):
    # "act_AR_-1.0" -> buttons "AR", stick -1.0 -> "drift"
    buttons, stick = column.removeprefix("act_").rsplit("_", 1)
    if "R" in buttons:
        return "drift"
    if "L" in buttons:
        return "item"
    if "B" in buttons:
        return "brake"
    if buttons == "none":
        return "coast"
    return "straight" if float(stick) == 0 else "turn"


def plot_behavior(logs, colors):
    labels = list(logs["run"].unique())
    fig, axes = plt.subplots(1, 1 + len(labels), figsize=(5 * (1 + len(labels)), 4.2))
    action_columns = list(logs.filter(like="act_").columns)

    for label, run in logs.groupby("run", sort=False):
        axes[0].plot(run["step"] / 1e6, smooth(run["offroad_frac"], 100), color=colors[label], label=label)
    axes[0].set(title="Time spent offroad", xlabel="training steps (millions)",
                ylabel="fraction of episode offroad (smoothed)", ylim=(0, None))
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    for ax, label in zip(axes[1:], labels):
        run = logs[logs["run"] == label]
        shares = [smooth(run[[c for c in action_columns if action_kind(c) == kind]].sum(axis=1), 100)
                  for kind in ACTION_KINDS]
        ax.stackplot(run["step"] / 1e6, shares, labels=ACTION_KINDS, colors=KIND_COLORS)
        ax.set(title=f"Actions chosen: {label}", xlabel="training steps (millions)",
               ylabel="share of actions (smoothed)", ylim=(0, 1), xlim=(0, run["step"].max() / 1e6))
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    return save(fig, "4_behavior")


# ---- table: best model per track ---------------------------------------------------------------
# For one run, each track's first model to finish and its best model. "Best" = fastest finisher if any
# model finished (every finished race ends slightly above 3 laps, so laps can't rank finishers),
# otherwise the model with the most laps. Ties go to the earliest model.

def best_models_table(evals, run_dir):
    run = evals[evals["run"] == run_label(run_dir)].sort_values("step")   # sorted, so ties pick the earliest
    trained = run.loc[run["trained_on"] == 1, "track"].iloc[0]
    tracks = [trained] + sorted(t for t in run["track"].unique() if t != trained)

    rows = []
    for track in tracks:
        g = run[run["track"] == track]
        finished = g[g["why"] == "finished"]
        if len(finished) > 0:
            best = finished.loc[finished["finish_time_s"].idxmin()]   # row of the fastest finish
        else:
            best = g.loc[g["progress_laps"].idxmax()]                 # row with the most laps
        rows.append({
            "track": track.replace("_", " ").title() + (" (trained)" if track == trained else ""),
            "first_finish": finished["step"].min() if len(finished) > 0 else None,
            "best_step": best["step"],
            "laps": best["progress_laps"],
            "time": best["finish_time_s"] if best["why"] == "finished" else None,
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    # LaTeX (booktabs): steps in units of 10^5 to match the text; "---" where there is no value
    def steps(s):
        return "---" if pd.isna(s) else f"{s / 1e5:g}"
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Track & First finish & Best model & Laps & Time (s) \\",
        r"          & ($\times10^5$ steps) & ($\times10^5$ steps) & & \\",
        r"    \midrule",
    ]
    for r in table.itertuples():
        time = "---" if pd.isna(r.time) else f"{r.time:.2f}"
        lines.append(f"    {r.track} & {steps(r.first_finish)} & {steps(r.best_step)} & {r.laps:.2f} & {time} \\\\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Track-checkpoint agent: for each track, the first saved model to finish the race and the"
        r" best model (fastest finish, or most laps if none finished), driven greedily.}",
        r"  \label{tab:best_models}",
        r"\end{table}",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "best_models.tex"
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path)
    return path


def main():
    runs = find_runs()
    print("runs:", [d.name for d in runs])
    logs = load_logs(runs)
    colors = {run_label(d): PALETTE[i % len(PALETTE)] for i, d in enumerate(runs)}
    epsilon_floor_step = run_config(runs[0])["hyperparameters"]["EPSILON_DECAY_STEPS"]

    plot_training_curve(logs, colors, epsilon_floor_step)
    evals = load_evals(runs)
    plot_generalization(evals, colors)
    plot_paths(runs, ["luigi_circuit", "mario_circuit", "moo_moo_meadows", "mushroom_gorge"])
    plot_behavior(logs, colors)
    best_models_table(evals, RUNS_DIR / TABLE_RUN)


if __name__ == "__main__":
    main()
