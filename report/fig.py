"""Learning curves for the report. Reads report/curves.json and monitor CSVs for fine-tuning runs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE.parent / "runs"


def bin_monitors(run_name, max_env_steps=3_000_000, n_bins=30):
    """Bin monitor CSVs of a run by cumulative 60 Hz env steps across all parallel envs."""
    run_dir = RUNS_DIR / run_name
    files = sorted(run_dir.glob("*.monitor.csv"))
    if not files:
        return None
    episodes = []
    for path in files:
        with open(path, newline="") as f:
            lines = [line for line in f if not line.startswith("#")]
        for row in csv.DictReader(lines):
            episodes.append((float(row["t"]), float(row["steps"]), float(row["score"])))
    if not episodes:
        return None
    episodes.sort(key=lambda r: r[0])
    cum_steps = np.cumsum([e[1] for e in episodes])
    scores = np.array([e[2] for e in episodes], float)
    edges = np.linspace(0, max_env_steps, n_bins + 1)
    out = np.full(n_bins, np.nan)
    for i in range(n_bins):
        mask = (cum_steps >= edges[i]) & (cum_steps < edges[i + 1])
        if mask.any():
            out[i] = scores[mask].mean()
    return out


def main():
    d = json.load(open(HERE / "curves.json"))
    C = {"Frame stack, RBF": "#257de0", "Ego-centered, RBF": "#f47230", "Ego-centered, RBF + perception": "#00b894"}
    RUNS = {"Frame stack, RBF": "ppo_rbf_seed%d", "Ego-centered, RBF": "ppo_ego_rbf_scratch_seed%d",
            "Ego-centered, RBF + perception": "ppo_ego_rbf_scratch_perception_seed%d"}
    x = (np.arange(30) + 0.5) * 0.1  # million env steps

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4))
    ax0, ax1, ax2, ax3 = axes.flat

    for key, title, a in (("seconds", "Episode length in training (s)", ax0),
                          ("food", "Food per episode in training (from scratch)", ax1)):
        for name, pattern in RUNS.items():
            curves = np.array([[np.nan if v is None else v for v in d["ppo"][pattern % s][key]] for s in range(3)], float)
            for c in curves:
                a.plot(x, c, color=C[name], lw=0.6, alpha=0.35)
            a.plot(x, np.nanmean(curves, 0), color=C[name], lw=2, label=name)
        a.set_title(title, fontsize=8, loc="left")
        a.set_xlabel("Environment steps (millions)")
        a.grid(axis="y", color="#e5e5e5", lw=0.5)
    ax1.set_ylim(0, 0.1)
    ax0.legend(frameon=False, fontsize=6.5, loc="lower right")

    rounds = np.arange(1, 17)
    food = np.array([[f for f, _ in d["dagger"][k]] for k in d["dagger"]])
    for c in food:
        ax2.plot(rounds, c, color="#257de0", lw=0.6, alpha=0.35)
    ax2.plot(rounds, food.mean(0), color="#257de0", lw=2)
    ax2.set_title("Food per episode in DAgger rounds", fontsize=8, loc="left")
    ax2.set_xlabel("DAgger round")
    ax2.set_ylim(0, 12)
    ax2.grid(axis="y", color="#e5e5e5", lw=0.5)

    # Panel 4: PPO fine-tuning on the cloned policy (sampled training food vs 60 Hz env steps)
    ft_groups = [
        ("60 Hz PPO on cloned", "ppo_ego_rbf_sym_pool4_seed%d", "#f47230"),
        ("Cell-move KL-PPO on cloned", "cell_ppo_ego_rbf_sym_pool4_seed%d", "#00b894"),
    ]
    for label, pattern, color in ft_groups:
        curves = [c for s in range(3) if (c := bin_monitors(pattern % s)) is not None]
        if not curves:
            continue
        arr = np.array(curves, float)
        for c in arr:
            ax3.plot(x, c, color=color, lw=0.7, alpha=0.35)
        ax3.plot(x, np.nanmean(arr, 0), color=color, lw=2, label=f"{label} (n={len(curves)})")
    ax3.set_title("PPO fine-tuning on cloned policy (sampled food)", fontsize=8, loc="left")
    ax3.set_xlabel("Environment steps (millions)")
    ax3.set_ylim(0, 10)
    ax3.grid(axis="y", color="#e5e5e5", lw=0.5)
    ax3.legend(frameon=False, fontsize=6.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(HERE / "curves.pdf")
    fig.savefig(HERE / "curves.png", dpi=200)


if __name__ == "__main__":
    main()
