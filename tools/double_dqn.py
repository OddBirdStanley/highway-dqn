"""Double DQN versus existing DQN controls under moderate-only and mixed training.

python -m tools.double_dqn --jobs 6
Only the six Double DQN models are newly trained. All twelve selected checkpoints
are evaluated on identical development scenarios under the current inference code.
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from hdqn import dqn, envs, evaluate, experiment
from . import mixed_density

ALGORITHMS = ("dqn", "ddqn")
TRAIN_DENSITIES = mixed_density.FAMILIES
METRICS = ("collision", "completion", "distance_m", "avg_speed_mps", "lane_changes_per_min", "return")


def baseline_specs(root, seeds):
    specs = mixed_density.policy_specs(root, seeds)
    for spec in specs:
        config = experiment.read_json(Path(spec["checkpoint"]).parent / "config.json")
        if dqn.DQNConfig(**config["dqn"]).double_dqn:
            raise ValueError("DQN controls must have double_dqn=False")
        if config.get("versions") != dqn.library_versions():
            raise ValueError("control runtime versions differ; reproduce the controls in the current runtime first")
    return specs


def training_jobs(reference_runs, runs_dir, seeds, smoke=False):
    """Clone the completed density protocol, changing only the Double DQN flag."""
    baseline_specs(reference_runs, seeds)
    jobs = mixed_density.training_jobs(Path(reference_runs) / "moderate", runs_dir, seeds, smoke)
    for job in jobs:
        job["overrides"]["double_dqn"] = True
        job["experiment"] = f"ddqn_{job['experiment']}"
    return jobs


def comparison_specs(control_runs, ddqn_runs, seeds):
    controls = baseline_specs(control_runs, seeds)
    candidates = mixed_density.policy_specs(ddqn_runs, seeds)
    control_configs = {}
    specs = []
    for algorithm, items in zip(ALGORITHMS, (controls, candidates)):
        for original in items:
            spec = original.copy()
            family = spec["experiment"]
            config = experiment.read_json(Path(spec["checkpoint"]).parent / "config.json")
            cfg = dqn.DQNConfig(**config["dqn"])
            if cfg.double_dqn != (algorithm == "ddqn"):
                raise ValueError(f"{spec['checkpoint']}: incorrect algorithm flag")
            if config.get("versions") != dqn.library_versions():
                raise ValueError(f"{spec['checkpoint']}: runtime versions differ")
            setup = {k: v for k, v in asdict(cfg).items() if k not in ("double_dqn", "device")}
            key = (family, spec["train_seed"])
            if algorithm == "dqn":
                control_configs[key] = setup
            elif setup != control_configs[key]:
                raise ValueError(f"{spec['checkpoint']}: hyperparameters differ beyond double_dqn")
            spec["label"] = f"{algorithm}_{spec['label']}"
            spec["experiment"] = f"{algorithm}_{family}"
            specs.append(spec)
    return specs


def comparison_tables(episodes):
    expected = {f"{a}_{d}" for a in ALGORITHMS for d in TRAIN_DENSITIES}
    if set(episodes["experiment"]) != expected:
        raise ValueError("comparison requires all four algorithm/training-density conditions")
    per_run = experiment.per_run_table(episodes)
    summary = experiment.summary_table(episodes, per_run)
    paired = []
    for training_density in TRAIN_DENSITIES:
        names = [f"{a}_{training_density}" for a in ALGORITHMS]
        subset = per_run[per_run.experiment.isin(names)]
        for metric in METRICS:
            wide = subset.pivot(index=["train_seed", "density"], columns="experiment", values=metric)
            if wide.isna().any().any() or set(wide.columns) != set(names):
                raise ValueError("comparison requires matched training seeds and evaluation densities")
            for (seed, density), values in wide.iterrows():
                paired.append({"training_density": training_density, "train_seed": seed,
                               "density": density, "metric": metric, "dqn": values[names[0]],
                               "ddqn": values[names[1]], "ddqn_minus_dqn": values[names[1]] - values[names[0]]})
    paired = pd.DataFrame(paired)
    delta = (paired.groupby(["training_density", "density", "metric"])["ddqn_minus_dqn"]
             .agg(["mean", "std", "count"]).reset_index())
    return per_run, summary, paired, delta


def plot_comparison(summary, per_run, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    densities = list(envs.DENSITIES)
    for row, training_density in enumerate(TRAIN_DENSITIES):
        for col, (metric, title, scale) in enumerate([
                ("collision", "Collision rate (%)", 100), ("distance_m", "Distance travelled (m)", 1),
                ("return", "Episode return", 1)]):
            ax = axes[row, col]
            for algorithm, label, offset, color in zip(ALGORITHMS, ["DQN", "Double DQN"],
                                                        [-0.06, 0.06], ["#0072B2", "#D55E00"]):
                name = f"{algorithm}_{training_density}"
                values = summary[(summary.experiment == name) & (summary.metric == metric)]
                values = values.set_index("density").loc[densities]
                x = np.arange(3) + offset
                ax.errorbar(x, values["mean"] * scale, yerr=values["std"] * scale,
                            fmt="o-", color=color, capsize=4, label=label)
                for i, density in enumerate(densities):
                    individual = per_run[(per_run.experiment == name) & (per_run.density == density)][metric]
                    ax.scatter(np.full(len(individual), x[i]), individual * scale, color=color, alpha=0.5, s=12)
            ax.set_title(f"{mixed_density.LABELS[training_density]}\n{title}", fontsize=10)
            ax.set_xticks(range(3), densities)
            ax.grid(alpha=0.2)
            if metric == "collision":
                ax.set_ylim(0, 100)
                ax.legend(fontsize=8)
    fig.suptitle("Development scenarios; mean ± SD across training seeds", fontsize=11)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"comparison.{extension}", dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--baseline-runs", type=Path, default=Path("runs/density"))
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--phase", choices=["all", "train", "evaluate", "report"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if min(args.jobs, args.episodes) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("jobs/episodes must be positive and seeds unique")
    runs_dir = args.runs_dir or Path("runs/scratch/ddqn_smoke/ddqn" if args.smoke else "runs/double_dqn")
    results_dir = args.results_dir or Path("runs/scratch/ddqn_smoke_results" if args.smoke else "results/double_dqn")
    control_runs = Path("runs/scratch/ddqn_smoke/dqn") if args.smoke else args.baseline_runs
    out = results_dir / "development"
    try:
        jobs = training_jobs(args.baseline_runs, runs_dir, args.seeds, args.smoke)
        if args.smoke:
            controls = mixed_density.training_jobs(args.baseline_runs / "moderate", control_runs, args.seeds, True)
            for job in controls:
                job["experiment"] = f"dqn_{job['experiment']}"
            jobs = controls + jobs
        if args.phase in ("all", "train"):
            references = baseline_specs(args.baseline_runs, args.seeds)
            results_dir.mkdir(parents=True, exist_ok=True)
            protocol = {"training_jobs": jobs, "control_checkpoints": references,
                        "treatment": "online argmax; target network evaluates the chosen next action",
                        "validation": "equal macro return over all densities; earliest checkpoint on ties",
                        "evaluation_split": "development", "evaluation_episodes_per_density": args.episodes,
                        "versions": dqn.library_versions(),
                        "source_sha256": {p: experiment.sha256_file(Path(p)) for p in
                                          [__file__, dqn.__file__, envs.__file__, evaluate.__file__,
                                           experiment.__file__, mixed_density.__file__]}}
            experiment.write_json(results_dir / "protocol.json", protocol)
            for job in jobs:
                print(f"Queue {job['experiment']} seed {job['seed']}: {job['run_dir']}", flush=True)
            failures = []
            for job, result, error in experiment.run_jobs(experiment.train_job, jobs, args.jobs, fresh_process=True):
                if error or result["status"] != "ok":
                    failures.append(error or result["error"])
                else:
                    print(f"Completed {job['run_dir']} in {result['elapsed_s']} s", flush=True)
            if failures:
                raise RuntimeError("\n".join(failures))
        if args.phase in ("all", "evaluate"):
            specs = comparison_specs(control_runs, runs_dir, args.seeds)
            seeds = envs.seeds("development", args.episodes)
            eval_jobs = experiment.eval_jobs(specs, "development", seeds, out)
            todo = [job for job in eval_jobs if not experiment._job_done(job)]
            for job, result, error in experiment.run_jobs(experiment.eval_job, todo, args.jobs):
                if error:
                    raise RuntimeError(error)
                print(f"Evaluated {job['label']} {job['density']}: collision={result['collision']:.2f}", flush=True)
            evaluate.write_csv_atomic(experiment.read_parts(eval_jobs), out / "episodes.csv")
            experiment.write_json(out / "manifest.json", experiment.build_manifest("development", seeds, specs, eval_jobs))
        if args.phase in ("all", "evaluate", "report"):
            episodes = experiment.read_episodes(out / "episodes.csv")
            per_run, summary, paired, delta = comparison_tables(episodes)
            for name, table in [("per_run", per_run), ("summary", summary), ("paired_by_seed", paired),
                                ("paired_differences", delta), ("crash_types", experiment.crash_type_table(episodes))]:
                evaluate.write_csv_atomic(table, out / f"{name}.csv")
            plot_comparison(summary, per_run, out)
            print(per_run[["experiment", "train_seed", "density", "collision", "distance_m", "return"]].to_string(index=False))
            print(f"Wrote comparison to {out}", flush=True)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
