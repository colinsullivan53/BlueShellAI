import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cols = ["steps", "episode", "progress", "why", "finish", "epsilon"]
runs = {
    "Run A: original actions (always gas)": "/common/home/ad1876/BlueShellAI_runA/runs/20261205-1128/log.csv", # change 
    "Run B: + no gas / brake": "/common/home/ad1876/BlueShellAI/runs/20261205-1551/log.csv", # change
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for label, path in runs.items():
    df = pd.read_csv(path, names=cols)
    df["completion"] = df["progress"].clip(upper=3) / 3 * 100
    ax1.plot(df["episode"], df["completion"].rolling(50, min_periods=1).mean(), label=label)
    done = df[df["why"] == "finished"].copy()
    done["finish"] = pd.to_numeric(done["finish"], errors="coerce")
    ax2.plot(done["steps"] / 1e6, done["finish"].rolling(20, min_periods=1).mean(), label=label)

ax1.set(title="Mario Circuit: race completion during training", # change title if you want to plot a different track
        xlabel="episode", ylabel="race completion % (mean of last 50 episodes)", ylim=(0, 105))
ax2.set(title="Mario Circuit: race time (finished races)", # change title if you want to plot a different track
        xlabel="training steps (millions)", ylabel="race time (s, mean of last 20 finishes)") 
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig("/common/home/ad1876/mario_circuit_A_vs_B.png", dpi=150) # change path if you want to save it somewhere else
print("saved ~/mario_circuit_A_vs_B.png") # change path if you want to save it somewhere else