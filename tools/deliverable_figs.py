"""Two presentation figures from results/test/{summary,per_run}.csv (no new data). Run: python3 tools/deliverable_figs.py .
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / "deliverables" / "figures"
summary = pd.read_csv(root / "results/test/summary.csv")
per_run = pd.read_csv(root / "results/test/per_run.csv")

POLICY_COLOR = {"random": "#7f7f7f", "rule_based": "#E69F00", "dqn": "#0072B2"}
POLICY_LABEL = {"random": "Random", "rule_based": "Rule-based", "dqn": "DQN main (mean; dots = 3 seeds)"}
EXP_COLOR = {"pen0": "#009E73", "main": "#0072B2", "pen3": "#D55E00", "pen10": "#CC79A7"}
DENS = ["light", "moderate", "dense"]
DENS_STYLE = {"light": ("o", "#56B4E9"), "moderate": ("s", "#0072B2"), "dense": ("^", "#002b4d")}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.constrained_layout.use": True,
})


def row(pol, exp, dens, metric):
    r = summary[(summary.policy == pol) & (summary.experiment == exp)
                & (summary.density == dens) & (summary.metric == metric)]
    assert len(r) == 1, (pol, exp, dens, metric)
    return r.iloc[0]


# ---------------------------------------------------------------- figure 1
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
for ax, dens in zip(axes, DENS):
    for pol, exp in (("random", "baseline"), ("rule_based", "baseline")):
        c, d = row(pol, exp, dens, "collision"), row(pol, exp, dens, "distance_m")
        ax.errorbar(d["mean"], 100 * c["mean"],
                    xerr=[[d["mean"] - d["ci_low"]], [d["ci_high"] - d["mean"]]],
                    yerr=[[100 * (c["mean"] - c["ci_low"])], [100 * (c["ci_high"] - c["mean"])]],
                    fmt="o", ms=9, color=POLICY_COLOR[pol], ecolor=POLICY_COLOR[pol], elinewidth=1.2,
                    capsize=3, label=POLICY_LABEL[pol], zorder=3)
    s = per_run[(per_run.policy == "dqn") & (per_run.experiment == "main") & (per_run.density == dens)]
    ax.scatter(s["distance_m"], 100 * s["collision"], s=28, facecolor="white",
               edgecolor=POLICY_COLOR["dqn"], linewidth=1.2, zorder=4)
    c, d = row("dqn", "main", dens, "collision"), row("dqn", "main", dens, "distance_m")
    ax.scatter(d["mean"], 100 * c["mean"], s=110, marker="D", color=POLICY_COLOR["dqn"],
               edgecolor="white", linewidth=0.8, label=POLICY_LABEL["dqn"], zorder=5)
    if dens == "moderate":  # rule-based and DQN seed 2 nearly coincide: zoom in
        ins = ax.inset_axes([0.08, 0.30, 0.50, 0.50])
        c_, d_ = row("rule_based", "baseline", dens, "collision"), row("rule_based", "baseline", dens, "distance_m")
        ins.errorbar(d_["mean"], 100 * c_["mean"], xerr=[[d_["mean"] - d_["ci_low"]], [d_["ci_high"] - d_["mean"]]],
                     yerr=[[100 * (c_["mean"] - c_["ci_low"])], [100 * (c_["ci_high"] - c_["mean"])]],
                     fmt="o", ms=8, color=POLICY_COLOR["rule_based"], capsize=3, zorder=3)
        ins.scatter(s["distance_m"], 100 * s["collision"], s=26, facecolor="white",
                    edgecolor=POLICY_COLOR["dqn"], linewidth=1.2, zorder=4)
        ins.scatter(d["mean"], 100 * c["mean"], s=90, marker="D", color=POLICY_COLOR["dqn"],
                    edgecolor="white", linewidth=0.8, zorder=5)
        ins.set_xlim(615, 670)
        ins.set_ylim(-2, 20)
        ins.tick_params(labelsize=8)
        ins.set_title("zoom: 615-670 m, 0-20 %", fontsize=8, loc="left")
        ax.indicate_inset_zoom(ins, edgecolor="#888")
    ax.set_title(f"{dens.capitalize()} traffic" + (" (training density)" if dens == "moderate" else ""),
                 loc="left", fontsize=11)
    ax.set_xlabel("Distance travelled per episode (m)")
    ax.set_xlim(100, 830)
    ax.set_ylim(-4, 104)
axes[0].set_ylabel("Collision rate (%)")
axes[0].legend(loc="upper right", fontsize=9)
fig.suptitle("Safety vs. progress on the test split (100 episodes per density; baselines: 95% bootstrap CI; "
             "lower right is better)", x=0.01, ha="left", fontsize=10)
fig.savefig(out / "tradeoff_by_density.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
EXPS = [("pen0", 0.0), ("main", -1.0), ("pen3", -3.0), ("pen10", -10.0)]
xlab = ["0", "-1\n(main)", "-3", "-10"]
x = np.arange(len(EXPS))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))

ax = axes[0]
crash = [-c / (0.5 - c) for _, c in EXPS]
speed = [0.4 / (0.5 - c) for _, c in EXPS]
w = 0.38
b1 = ax.bar(x - w / 2, crash, w, color="#D55E00", label="crash-step penalty  -c/(0.5-c)")
b2 = ax.bar(x + w / 2, speed, w, color="#E69F00", label="speed weight  0.4/(0.5-c)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Weight in the normalised step reward")
ax.set_title("Training reward after normalisation", loc="left", fontsize=11)
ax.legend(loc="upper left", fontsize=8.5)

for ax, metric, scale, ylabel, title in (
        (axes[1], "collision", 100, "Collision rate (%)", "Test collision rate"),
        (axes[2], "avg_speed_mps", 1, "Average speed (m/s)", "Test average speed")):
    for dens in DENS:
        mk, col = DENS_STYLE[dens]
        means = [row("dqn", e, dens, metric)["mean"] * scale for e, _ in EXPS]
        ax.plot(x, means, marker=mk, color=col, lw=1.8, ms=7, label=dens.capitalize(), zorder=3)
        for i, (e, _) in enumerate(EXPS):
            s = per_run[(per_run.policy == "dqn") & (per_run.experiment == e) & (per_run.density == dens)]
            ax.scatter(np.full(len(s), i) + {"light": -0.12, "moderate": 0.0, "dense": 0.12}[dens],
                       s[metric] * scale, s=12, facecolor="white", edgecolor=col, linewidth=0.9, zorder=4)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
axes[1].set_ylim(-4, 104)
axes[1].legend(title="Density", fontsize=8.5, title_fontsize=8.5, loc="upper right")
for ax in axes:
    ax.set_xticks(x, xlab)
    ax.set_xlabel("Training collision reward c")
fig.suptitle("Collision-penalty experiment: evaluation always uses the common reward (c = -1); lines = mean of 3 seeds, dots = seeds",
             x=0.01, ha="left", fontsize=10)
fig.savefig(out / "penalty_reward_weights.png", dpi=160)
plt.close(fig)
print("ok")
