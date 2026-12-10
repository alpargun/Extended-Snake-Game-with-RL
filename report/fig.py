import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("curves.json"))
C = {"Frame stack, RBF": "#257de0", "Ego-centered, RBF": "#f47230", "Ego-centered, RBF + perception": "#00b894"}
RUNS = {"Frame stack, RBF": "ppo_rbf_seed%d", "Ego-centered, RBF": "ppo_ego_rbf_scratch_seed%d",
        "Ego-centered, RBF + perception": "ppo_ego_rbf_scratch_perception_seed%d"}
x = (np.arange(30) + 0.5) * 0.1  # million steps
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
for key, title, a in (("seconds", "Episode length in training (s)", ax[0]), ("food", "Food per episode in training", ax[1])):
    for name, pattern in RUNS.items():
        curves = np.array([[np.nan if v is None else v for v in d["ppo"][pattern % s][key]] for s in range(3)], float)
        for c in curves:
            a.plot(x, c, color=C[name], lw=0.6, alpha=0.35)
        a.plot(x, np.nanmean(curves, 0), color=C[name], lw=2, label=name)
    a.set_title(title, fontsize=8, loc="left")
    a.set_xlabel("Environment steps (millions)")
    a.grid(axis="y", color="#e5e5e5", lw=0.5)
ax[1].set_ylim(0, 0.1)
ax[0].legend(frameon=False, fontsize=6.5, loc=(0.36, 0.2))
rounds = np.arange(1, 17)
food = np.array([[f for f, _ in d["dagger"][k]] for k in d["dagger"]])
for c in food:
    ax[2].plot(rounds, c, color="#257de0", lw=0.6, alpha=0.35)
ax[2].plot(rounds, food.mean(0), color="#257de0", lw=2)
ax[2].set_title("Food per episode in DAgger rounds", fontsize=8, loc="left")
ax[2].set_xlabel("DAgger round")
ax[2].set_ylim(0, 12)
ax[2].grid(axis="y", color="#e5e5e5", lw=0.5)
fig.tight_layout()
fig.savefig("curves.pdf")
fig.savefig("curves.png", dpi=200)
