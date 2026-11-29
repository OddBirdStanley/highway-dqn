"""Figures from the run CSVs and the evaluation episodes (proposal role C)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DENSITIES = ["light", "moderate", "dense"]
ACTION_NAMES = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]
CRASH_TYPES = ["rear_end", "struck_from_behind", "lane_change", "side", "unknown"]
# Okabe-Ito, colour-blind safe; one colour per policy and per penalty everywhere.
POLICY_COLOR = {"random": "#7f7f7f", "rule_based": "#E69F00", "dqn": "#0072B2"}
POLICY_LABEL = {"random": "Random", "rule_based": "Rule-based", "dqn": "DQN (main)"}
EXP_COLOR = {"pen0": "#009E73", "main": "#0072B2", "pen3": "#D55E00", "pen10": "#CC79A7"}
EXP_LABEL = {"pen0": "0", "main": "-1 (main)", "pen3": "-3", "pen10": "-10"}
EXP_ORDER = ["pen0", "main", "pen3", "pen10"]
ACTION_COLOR = ["#56B4E9", "#999999", "#0072B2", "#E69F00", "#D55E00"]
CRASH_COLOR = ["#D55E00", "#E69F00", "#009E73", "#56B4E9", "#999999"]
DPI = 160

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.constrained_layout.use": True,
})


def _note(msg):
    print(f"[plots] skipped: {msg}")


def _read(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except Exception as e:  # empty or corrupt file
        _note(f"{path} unreadable ({e})")
        return None
    return df if len(df) else None


def _save(fig, out_dir, name):
    paths = []
    for ext in ("png", "pdf"):
        p = Path(out_dir) / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI)
        paths.append(p)
    plt.close(fig)
    return paths


def _exp_label(exp):
    return EXP_LABEL.get(exp, exp)


def _exp_color(exp, i=0):
    return EXP_COLOR.get(exp, plt.cm.tab20(i % 20))


def load_runs(runs_dir):
    """{experiment: {seed_name: {'train','val','loss'}}} for every run directory found."""
    out = {}
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return out
    for exp_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name != "scratch"):
        seeds = {}
        for sd in sorted(p for p in exp_dir.glob("seed*") if p.name[4:].isdigit()):
            d = {"train": _read(sd / "train_episodes.csv"), "val": _read(sd / "validation.csv"),
                 "loss": _read(sd / "losses.csv")}
            if any(v is not None for v in d.values()):
                seeds[sd.name] = d
        if seeds:
            out[exp_dir.name] = seeds
    return out


def _ordered(exps):
    known = [e for e in EXP_ORDER if e in exps]
    return known + sorted(e for e in exps if e not in EXP_ORDER)


# ---- 1. learning curves -------------------------------------------------------------

def _mean_curve(curves, n=200):
    """Average (x, y) curves on a common grid over the steps all seeds cover."""
    curves = [(np.asarray(x, float), np.asarray(y, float)) for x, y in curves if len(x) > 1]
    if not curves:
        return None
    lo, hi = max(c[0].min() for c in curves), min(c[0].max() for c in curves)
    if hi <= lo:
        return None
    g = np.linspace(lo, hi, n)
    return g, np.mean([np.interp(g, x, y) for x, y in curves], axis=0)


def _learning_curves(runs, out_dir, window=50):
    # Returns use each run's own training reward, so only main's return is plotted;
    # collision rate and distance are comparable across penalties.
    panels = [("train", "collision", "Training collision rate (moving avg.)", "Collision rate", None),
              ("val", "collision", "Validation collision rate", "Collision rate", None),
              ("val", "distance_m", "Validation distance", "Distance (m)", None),
              ("val", "return", "Validation return (main reward only)", "Return per episode", "main")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    drawn = False
    for ax, (kind, col, title, ylab, only) in zip(axes, panels):
        for i, exp in enumerate(_ordered(runs)):
            if only and exp != only and only in runs:
                continue
            color, curves = _exp_color(exp, i), []
            for d in runs[exp].values():
                df = d[kind]
                if df is None or col not in df or "step" not in df:
                    continue
                df = df.sort_values("step")
                y = df[col].rolling(window, min_periods=max(1, window // 5)).mean() if kind == "train" else df[col]
                ax.plot(df["step"], y, color=color, lw=0.7, alpha=0.35)
                curves.append((df["step"], y.ffill().bfill()))
                drawn = True
            m = _mean_curve(curves)
            if m is not None:
                label = f"collision reward {_exp_label(exp)}" if exp in EXP_LABEL else exp
                ax.plot(*m, color=color, lw=2.2, label=label)
        ax.set_title(title if only in runs else title.replace(f" ({only} reward only)", ""), loc="left")
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_formatter(matplotlib.ticker.EngFormatter())
    if not drawn:
        plt.close(fig)
        _note("learning curves (no run CSVs)")
        return []
    axes[0].legend(fontsize=8)
    return _save(fig, out_dir, "learning_curves")


# ---- shared helpers for evaluation figures ----------------------------------------------

def _boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


METRICS = {  # column, axis label, scale
    "collision": ("Collision rate (%)", 100.0),
    "completion": ("Completion rate (%)", 100.0),
    "distance_m": ("Distance travelled (m)", 1.0),
    "avg_speed_mps": ("Average speed (m/s)", 1.0),
    "lane_changes_per_min": ("Lane changes (per min)", 1.0),
    "return": ("Episode return (default reward)", 1.0),
}


def _seed_means(df, col):
    """Per (experiment, train_seed, density) mean of `col` over episodes."""
    return df.groupby(["experiment", "train_seed", "density"])[col].mean().reset_index()


def _bars(ax, groups, col, scale, df, width=0.8):
    """groups: list of (key, colour, label, selector). Grouped bars per density."""
    n = len(groups)
    w = width / n
    for gi, (color, label, sel, per_seed) in enumerate(groups):
        sub = df[sel(df)]
        for di, dens in enumerate(DENSITIES):
            x = di - width / 2 + w * (gi + 0.5)
            d = sub[sub["density"] == dens]
            if d.empty:
                continue
            if per_seed:
                sm = d.groupby("train_seed")[col].mean() * scale
                ax.bar(x, sm.mean(), w * 0.92, color=color, label=label if di == 0 else None, alpha=0.9)
                ax.scatter(np.full(len(sm), x) + np.linspace(-w * 0.2, w * 0.2, len(sm)) * (len(sm) > 1),
                           sm.values, s=14, color="white", edgecolor="black", linewidth=0.7, zorder=3)
            else:
                v = d[col].values * scale
                lo, hi = _boot_ci(v)
                ax.bar(x, v.mean(), w * 0.92, color=color, label=label if di == 0 else None, alpha=0.9)
                if np.isfinite(lo):
                    ax.errorbar(x, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], color="black", lw=1, capsize=2)
    ax.set_xticks(range(len(DENSITIES)), [d.capitalize() for d in DENSITIES])
    ax.set_xlabel("Traffic density")


def _main_comparison(ep, split, out_dir):
    groups = []
    for pol in ("random", "rule_based"):
        if (ep["policy"] == pol).any():
            groups.append((POLICY_COLOR[pol], POLICY_LABEL[pol], lambda d, p=pol: d["policy"] == p, False))
    if ((ep["policy"] == "dqn") & (ep["experiment"] == "main")).any():
        groups.append((POLICY_COLOR["dqn"], POLICY_LABEL["dqn"],
                       lambda d: (d["policy"] == "dqn") & (d["experiment"] == "main"), True))
    if not groups:
        _note("main comparison (no random/rule_based/dqn-main episodes)")
        return []
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, (col, (lab, scale)) in zip(axes.ravel(), METRICS.items()):
        if col not in ep:
            ax.set_visible(False)
            continue
        _bars(ax, groups, col, scale, ep)
        ax.set_ylabel(lab)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Policies by traffic density ({split} split). Baselines: mean with 95% bootstrap CI over episodes. "
                 "DQN: mean over training seeds, dots = seeds.", fontsize=9, x=0.01, ha="left")
    return _save(fig, out_dir, f"{split}_main_comparison")


def _penalty(ep, split, out_dir):
    d = ep[(ep["policy"] == "dqn") & ep["experiment"].isin(EXP_ORDER)]
    exps = [e for e in EXP_ORDER if (d["experiment"] == e).any()]
    if not exps:
        _note("penalty experiment (no dqn episodes)")
        return []
    groups = [(EXP_COLOR[e], f"collision reward {EXP_LABEL[e]}", lambda x, e=e: x["experiment"] == e, True)
              for e in exps]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, col in zip(axes.ravel()[:3], ["collision", "distance_m", "avg_speed_mps"]):
        lab, scale = METRICS[col]
        _bars(ax, groups, col, scale, d)
        ax.set_ylabel(lab)
    axes[0, 0].legend(fontsize=8)
    ax = axes[1, 1]
    sm = d.groupby(["experiment", "train_seed", "density"])[["distance_m", "collision"]].mean().reset_index()
    markers = dict(zip(DENSITIES, ["o", "s", "^"]))
    for e in exps:
        for dens in DENSITIES:
            s = sm[(sm["experiment"] == e) & (sm["density"] == dens)]
            ax.scatter(s["distance_m"], s["collision"] * 100, color=EXP_COLOR[e], marker=markers[dens],
                       s=36, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean distance travelled (m)")
    ax.set_ylabel("Collision rate (%)")
    ax.set_title("Safety vs. efficiency (one point per run)", loc="left", fontsize=9)
    ax.legend([plt.Line2D([], [], marker=m, ls="", color="#444") for m in markers.values()],
              [k.capitalize() for k in markers], fontsize=8, title="Density", title_fontsize=8)
    fig.suptitle(f"Collision-penalty experiment ({split} split); dots = training seeds", fontsize=9, x=0.01, ha="left")
    return _save(fig, out_dir, f"{split}_penalty")


def _actions(ep, split, out_dir):
    m = ep[(ep["density"] == "moderate")]
    acols = [f"a{i}" for i in range(5)]
    if not set(acols) <= set(m.columns):
        _note("action distribution (no a0..a4)")
        return []
    rows = []
    for pol in ("random", "rule_based"):
        s = m[m["policy"] == pol]
        if len(s):
            rows.append((POLICY_LABEL[pol], s))
    for e in EXP_ORDER:
        s = m[(m["policy"] == "dqn") & (m["experiment"] == e)]
        if len(s):
            rows.append((f"DQN, collision reward {EXP_LABEL[e]}", s))
    if not rows:
        _note("action distribution (no moderate-density episodes)")
        return []
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(rows) + 1.6))
    left = np.zeros(len(rows))
    shares = np.array([s[acols].sum().values / max(s[acols].values.sum(), 1) for _, s in rows]) * 100
    for i, name in enumerate(ACTION_NAMES):
        ax.barh(range(len(rows)), shares[:, i], left=left, color=ACTION_COLOR[i], label=name, height=0.7)
        left += shares[:, i]
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of decisions (%), moderate density")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    return _save(fig, out_dir, f"{split}_actions_moderate")


def _crashes(ep, split, out_dir):
    if "crash_type" not in ep:
        _note("crash types (no crash_type column)")
        return []
    ep = ep.assign(crash_type=ep["crash_type"].fillna(""))
    pols = [("random", None), ("rule_based", None), ("dqn", "main")]
    pols = [(p, e) for p, e in pols if ((ep["policy"] == p) & ((ep["experiment"] == e) if e else True)).any()]
    if not pols:
        _note("crash types (no episodes)")
        return []
    fig, ax = plt.subplots(figsize=(9, 4))
    n = len(pols)
    w = 0.8 / n
    for pi, (p, e) in enumerate(pols):
        sub = ep[ep["policy"] == p] if e is None else ep[(ep["policy"] == p) & (ep["experiment"] == e)]
        for di, dens in enumerate(DENSITIES):
            d = sub[sub["density"] == dens]
            if d.empty:
                continue
            x = di - 0.4 + w * (pi + 0.5)
            bottom = 0.0
            for ci, ct in enumerate(CRASH_TYPES):
                v = (d["crash_type"] == ct).mean() * 100
                ax.bar(x, v, w * 0.92, bottom=bottom, color=CRASH_COLOR[ci], label=ct if (pi == 0 and di == 0) else None)
                bottom += v
            ax.text(x, bottom + 0.8, POLICY_LABEL[p].split(" ")[0], ha="center", fontsize=7, rotation=90, va="bottom")
    ax.set_xticks(range(3), [d.capitalize() for d in DENSITIES])
    ax.set_xlabel("Traffic density")
    ax.set_ylabel("Episodes ending in this crash type (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(fontsize=8, title="Crash type", title_fontsize=8)
    return _save(fig, out_dir, f"{split}_crash_types")


def make_all(runs_dir, results_dir, split):
    """Write every figure (PNG + PDF) to results_dir/figures and return the paths."""
    runs_dir, results_dir = Path(runs_dir), Path(results_dir)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def run(name, fn, *args):
        try:
            paths.extend(fn(*args))
        except Exception as e:  # a bad input must not take the other figures down
            _note(f"{name} ({type(e).__name__}: {e})")

    runs = load_runs(runs_dir)
    if runs:
        run("learning curves", _learning_curves, runs, out_dir)
    else:
        _note(f"learning curves (no runs in {runs_dir})")
    ep = _read(results_dir / split / "episodes.csv")
    if ep is None:
        _note(f"evaluation figures (no {results_dir / split / 'episodes.csv'})")
        return paths
    for name, fn in [("main comparison", _main_comparison), ("penalty", _penalty),
                     ("actions", _actions), ("crash types", _crashes)]:
        run(name, fn, ep, split, out_dir)
    return paths
