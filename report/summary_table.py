"""Reads results/*.csv and writes summary tables to report/new_results.md for pasting into report.docx."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

GROUPS = [
    ("Random actions", ["random"]),
    ("Scripted BFS expert", ["expert"]),
    ("Frame-stack PPO, raw RGB (3M)", ["ppo_raw_seed0", "ppo_raw_seed1", "ppo_raw_seed2"]),
    ("Frame-stack PPO, RBF (3M)", ["ppo_rbf_seed0", "ppo_rbf_seed1", "ppo_rbf_seed2"]),
    ("Ego PPO from scratch, raw RGB (3M)", ["ppo_ego_raw_scratch_seed0"]),
    ("Ego PPO from scratch, RBF (3M)", ["ppo_ego_rbf_scratch_seed0", "ppo_ego_rbf_scratch_seed1", "ppo_ego_rbf_scratch_seed2"]),
    ("Ego perception + PPO (3M)", ["ppo_ego_rbf_scratch_perception_seed0", "ppo_ego_rbf_scratch_perception_seed1", "ppo_ego_rbf_scratch_perception_seed2"]),
    ("Cell-move PPO from scratch, RBF (500k moves)", ["cell_ppo_ego_rbf_scratch_pool4_shaping2_seed0"]),
    ("Cloning + 16 DAgger (E42 settings)", ["clone_rbf_sym_pool4", "clone_rbf_sym_pool4_seed1", "clone_rbf_sym_pool4_seed2"]),
    ("60 Hz PPO on cloned (3M, lr 1e-5)", ["ppo_ego_rbf_sym_pool4_seed0", "ppo_ego_rbf_sym_pool4_seed1", "ppo_ego_rbf_sym_pool4_seed2"]),
    ("Cell-move KL-PPO on cloned (500k moves)", ["cell_ppo_ego_rbf_sym_pool4_seed0", "cell_ppo_ego_rbf_sym_pool4_seed1", "cell_ppo_ego_rbf_sym_pool4_seed2"]),
    ("Latent WM search, margin 0.1", ["plan_latent_world_model_depth6_margin0.1"]),
    ("Latent WM search, margin 0.1, pw 0.3", ["plan_latent_world_model_depth6_margin0.1_pw0.3"]),
    ("Latent WM search, margin 0.1, pw 0.6", ["plan_latent_world_model_depth6_margin0.1_pw0.6"]),
    ("Latent WM clean-value search, margin 0.1, pw 0.3", ["plan_latent_world_model_cleanval_depth6_margin0.1_pw0.3"]),
]


def load_csv(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for proto in ("default", "random"):
        r = [x for x in rows if x["protocol"] == proto]
        if not r:
            continue
        out[proto] = dict(
            n=len(r),
            food_mean=float(np.mean([float(x["food"]) for x in r])),
            food_std=float(np.std([float(x["food"]) for x in r])),
            ret_mean=float(np.mean([float(x["ret"]) for x in r])),
            time_mean=float(np.mean([float(x["time_s"]) for x in r])),
            ends=Counter(x["end"] for x in r),
        )
    return out


def fmt_group(label, names):
    loaded = [(n, load_csv(n)) for n in names]
    loaded = [(n, d) for n, d in loaded if d is not None]
    if not loaded:
        return None, []
    per_seed = []
    for n, d in loaded:
        df, rf = d["default"], d["random"]
        to = df["ends"]["timeout"] + rf["ends"]["timeout"]
        body = df["ends"]["body"] + rf["ends"]["body"]
        wall = df["ends"]["wall"] + rf["ends"]["wall"]
        bnd = df["ends"]["boundary"] + rf["ends"]["boundary"]
        per_seed.append(
            f"| {label} | `{n}` | {df['food_mean']:.2f} ± {df['food_std']:.2f} / {rf['food_mean']:.2f} ± {rf['food_std']:.2f} "
            f"| {df['ret_mean']:.2f} / {rf['ret_mean']:.2f} | {df['time_mean']:.1f} / {rf['time_mean']:.1f} "
            f"| {to} | {body} / {wall} / {bnd} |"
        )
    if len(loaded) == 1:
        _, d = loaded[0]
        df, rf = d["default"], d["random"]
        to = df["ends"]["timeout"] + rf["ends"]["timeout"]
        body = df["ends"]["body"] + rf["ends"]["body"]
        wall = df["ends"]["wall"] + rf["ends"]["wall"]
        bnd = df["ends"]["boundary"] + rf["ends"]["boundary"]
        summary = (
            f"| {label} | 1 | {df['food_mean']:.2f} ± {df['food_std']:.2f} / {rf['food_mean']:.2f} ± {rf['food_std']:.2f} "
            f"| {df['ret_mean']:.2f} / {rf['ret_mean']:.2f} | {df['time_mean']:.1f} / {rf['time_mean']:.1f} "
            f"| {to} | {body} / {wall} / {bnd} |"
        )
    else:
        d_foods = [d["default"]["food_mean"] for _, d in loaded]
        r_foods = [d["random"]["food_mean"] for _, d in loaded]
        d_rets = [d["default"]["ret_mean"] for _, d in loaded]
        r_rets = [d["random"]["ret_mean"] for _, d in loaded]
        d_times = [d["default"]["time_mean"] for _, d in loaded]
        r_times = [d["random"]["time_mean"] for _, d in loaded]
        tos = [d["default"]["ends"]["timeout"] + d["random"]["ends"]["timeout"] for _, d in loaded]
        bodies = [d["default"]["ends"]["body"] + d["random"]["ends"]["body"] for _, d in loaded]
        walls = [d["default"]["ends"]["wall"] + d["random"]["ends"]["wall"] for _, d in loaded]
        bnds = [d["default"]["ends"]["boundary"] + d["random"]["ends"]["boundary"] for _, d in loaded]
        summary = (
            f"| {label} | {len(loaded)} | {np.mean(d_foods):.2f} ± {np.std(d_foods):.2f} / {np.mean(r_foods):.2f} ± {np.std(r_foods):.2f} "
            f"| {np.mean(d_rets):.2f} / {np.mean(r_rets):.2f} | {np.mean(d_times):.1f} / {np.mean(r_times):.1f} "
            f"| {np.mean(tos):.1f} | {np.mean(bodies):.1f} / {np.mean(walls):.1f} / {np.mean(bnds):.1f} |"
        )
    return summary, per_seed


def main():
    lines = [
        "# Summary tables from results/*.csv",
        "",
        "Held-out evaluation on seeds 10000 to 10049 (50 episodes per protocol, default / random start).",
        "Multi-seed rows report mean ± std across training seeds. Single-seed rows report mean ± std across episodes.",
        "",
        "## Method summary",
        "",
        "| Method | Seeds | Food (default / random) | Return (default / random) | Survival s (default / random) | Timeouts (/100) | Deaths (body / wall / boundary) |",
        "|---|---|---|---|---|---|---|",
    ]
    all_seed_rows = []
    for label, names in GROUPS:
        summary, per_seed = fmt_group(label, names)
        if summary:
            lines.append(summary)
            all_seed_rows.extend(per_seed)

    lines += [
        "",
        "## Per-seed breakdown",
        "",
        "| Method | Run | Food (default / random) | Return (default / random) | Survival s (default / random) | Timeouts (/100) | Deaths (body / wall / boundary) |",
        "|---|---|---|---|---|---|---|",
    ] + all_seed_rows

    perc = RUNS / "perception_ego_rbf_stack4_prepool" / "metrics.json"
    if perc.exists():
        m = json.loads(perc.read_text())
        t = m["test"]
        lines += [
            "",
            "## Temporal ego perception (4-frame stack + pre-pool, seed 0)",
            "",
            f"Pretraining time: {m.get('train_minutes', 0):.1f} min (5,000 steps).",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Head error (cells) | {t['head_error_cells']:.2f} (mean baseline {t['head_error_of_the_mean_cells']:.2f}) |",
            f"| Direction accuracy | {t['direction_accuracy']:.3f} (majority {t['direction_majority']:.3f}) |",
            f"| Speed error (cells/s) | {t['speed_error_cells_per_s']:.2f} (mean baseline {t['speed_error_of_the_mean_cells_per_s']:.2f}) |",
            f"| Acceleration error (cells/s^2) | {t['accel_error_cells_per_s2']:.2f} (mean baseline {t['accel_error_of_the_mean_cells_per_s2']:.2f}) |",
            f"| Collision recall (none / wall / body / boundary) | {t['collision_recall_None']:.3f} / {t['collision_recall_wall']:.3f} / {t['collision_recall_body']:.3f} / {t['collision_recall_boundary']:.3f} |",
            f"| Collision precision (none / wall / body / boundary) | {t['collision_precision_None']:.3f} / {t['collision_precision_wall']:.3f} / {t['collision_precision_body']:.3f} / {t['collision_precision_boundary']:.3f} |",
        ]

    out = HERE / "new_results.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
