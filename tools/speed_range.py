"""Matched mixed-density DQN experiment: 20/25/30 versus 15/20/25/30 m/s."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from hdqn import dqn, envs, evaluate, experiment, validation

FAMILIES = ("standard", "lower")
LOWER_SPEEDS = (15., 20., 25., 30.)
METRICS = ("collision", "completion", "distance_m", "avg_speed_mps", "lane_changes_per_min", "return")


def reference_configs(root, seeds):
    configs = {}
    for seed in seeds:
        path = Path(root) / f"seed{seed}"
        raw = experiment.read_json(path / "config.json")
        if not raw or not (path / "complete.json").exists() or not (path / "best.pt").exists():
            raise ValueError(f"{path}: completed control missing")
        cfg = dqn.DQNConfig(**raw["dqn"])
        if (cfg.train_density != "mixed" or cfg.validation_density != "all"
                or cfg.double_dqn or cfg.target_speeds is not None or raw["collision_reward"] != -1):
            raise ValueError(f"{path}: expected mixed vanilla DQN with standard controls and all-density validation")
        if (raw["env"] != envs.env_config()
                or raw.get("train_env_configs") != {d: envs.env_config(d) for d in envs.DENSITIES}
                or raw.get("versions") != dqn.library_versions() or raw["seed"] != seed):
            raise ValueError(f"{path}: control environment, seed or runtime mismatch")
        configs[seed] = cfg
    if len(set(configs.values())) != 1:
        raise ValueError("reference seeds differ in hyperparameters")
    return configs


def training_jobs(reference, runs_dir, seeds, workers, smoke=False):
    configs = reference_configs(reference, seeds)
    jobs = []
    for seed, original in configs.items():
        if smoke:
            original = replace(original, total_steps=128, learning_starts=64, batch_size=32,
                               val_every=64, val_episodes=1)
        for family in FAMILIES if smoke else ("lower",):
            cfg = replace(original, target_speeds=LOWER_SPEEDS if family == "lower" else None)
            jobs.append({"experiment": family, "seed": seed, "collision_reward": -1.,
                         "overrides": asdict(cfg), "validation_workers": workers,
                         "run_dir": str(Path(runs_dir) / family / f"seed{seed}")})
    return jobs


def policy_specs(reference, runs_dir, seeds, smoke=False):
    specs = []
    for seed in seeds:
        control = (Path(runs_dir) / "standard" if smoke else Path(reference)) / f"seed{seed}"
        expected = dqn.DQNConfig(**experiment.read_json(control / "config.json")["dqn"])
        for family in FAMILIES:
            root = control if family == "standard" else Path(runs_dir) / "lower" / f"seed{seed}"
            raw = experiment.read_json(root / "config.json")
            cfg = dqn.DQNConfig(**raw["dqn"])
            speeds = LOWER_SPEEDS if family == "lower" else None
            if (cfg != replace(expected, target_speeds=speeds)
                    or raw["env"] != envs.env_config(target_speeds=speeds)
                    or raw.get("train_env_configs") != {d: envs.env_config(d, target_speeds=speeds)
                                                        for d in envs.DENSITIES}
                    or raw.get("versions") != dqn.library_versions()
                    or raw["collision_reward"] != -1 or raw["seed"] != seed
                    or not (root / "complete.json").exists()):
                raise ValueError(f"{root}: mismatched experiment condition")
            best = root / "best.pt"
            specs.append({"label": f"{family}_seed{seed}", "policy": "dqn", "experiment": family,
                          "train_seed": seed, "kind": "dqn", "checkpoint": str(best),
                          "sha256": experiment.sha256_file(best),
                          "code": experiment.code_hash("envs", "dqn", "evaluate")})
    return specs


def comparison_tables(episodes):
    per_run = experiment.per_run_table(episodes)
    summary = experiment.summary_table(episodes, per_run)
    paired = []
    for metric in METRICS:
        wide = per_run.pivot(index=["train_seed", "density"], columns="experiment", values=metric)
        if set(wide.columns) != set(FAMILIES) or wide.isna().any().any():
            raise ValueError("need matched standard/lower training seeds and evaluation densities")
        for (seed, density), values in wide.iterrows():
            paired.append({"train_seed": seed, "density": density, "metric": metric,
                           "standard": values["standard"], "lower": values["lower"],
                           "lower_minus_standard": values["lower"] - values["standard"]})
    paired = pd.DataFrame(paired)
    delta = paired.groupby(["density", "metric"])["lower_minus_standard"].agg(["mean", "std", "count"]).reset_index()
    return per_run, summary, paired, delta


def plot_comparison(summary, per_run, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    densities = list(envs.DENSITIES)
    for ax, metric, title, scale in zip(axes, ["collision", "distance_m", "return"],
                                       ["Collision rate (%)", "Distance travelled (m)", "Episode return"], [100, 1, 1]):
        for family, offset, color, label in zip(FAMILIES, [-.07, .07], ["#0072B2", "#009E73"],
                                               ["20/25/30 m/s", "15/20/25/30 m/s"]):
            values = summary[(summary.experiment == family) & (summary.metric == metric)].set_index("density").loc[densities]
            x = np.arange(3) + offset
            ax.errorbar(x, values["mean"]*scale, yerr=values["std"]*scale, fmt="o-", capsize=4,
                        color=color, label=label)
            for i, density in enumerate(densities):
                points = per_run[(per_run.experiment == family) & (per_run.density == density)][metric]
                ax.scatter(np.full(len(points), x[i]), points*scale, s=12, color=color, alpha=.5)
        ax.set_xticks(range(3), densities)
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=8)
    fig.suptitle("Mixed-density DQN; development scenarios; mean ± SD across training seeds", fontsize=10)
    for suffix in ["png", "pdf"]:
        fig.savefig(out / f"comparison.{suffix}", dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--validation-workers", type=int, default=3)
    parser.add_argument("--eval-jobs", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--reference-runs", type=Path, default=Path("runs/density/mixed"))
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--phase", choices=["all", "train", "evaluate", "report"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if min(args.jobs, args.validation_workers, args.eval_jobs, args.episodes) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("worker counts and episodes must be positive; seeds must be unique")
    runs = args.runs_dir or Path("runs/scratch/speed_smoke" if args.smoke else "runs/speed_range")
    results = args.results_dir or Path("runs/scratch/speed_smoke_results" if args.smoke else "results/speed_range")
    out = results / "development"
    try:
        jobs = training_jobs(args.reference_runs, runs, args.seeds, args.validation_workers, args.smoke)
        if args.phase in ("all", "train"):
            controls = [{"checkpoint": str(args.reference_runs/f"seed{s}"/"best.pt"),
                         "sha256": experiment.sha256_file(args.reference_runs/f"seed{s}"/"best.pt")}
                        for s in args.seeds]
            experiment.write_json(results/"protocol.json", {
                "training_jobs": jobs, "control_checkpoints": controls,
                "treatment": {"standard": [20, 25, 30], "lower": list(LOWER_SPEEDS)},
                "validation": "same seeds per density; equal macro return; earliest on ties",
                "validation_episodes_per_density": jobs[0]["overrides"]["val_episodes"],
                "validation_every": jobs[0]["overrides"]["val_every"],
                "evaluation_split": "development", "evaluation_episodes_per_density": args.episodes,
                "versions": dqn.library_versions(), "validation_workers": args.validation_workers,
                "source_sha256": {p: experiment.sha256_file(Path(p)) for p in
                                  [__file__, dqn.__file__, envs.__file__, evaluate.__file__,
                                   experiment.__file__, validation.__file__]}})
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
            specs = policy_specs(args.reference_runs, runs, args.seeds, args.smoke)
            seeds = envs.seeds("development", args.episodes)
            eval_jobs = experiment.eval_jobs(specs, "development", seeds, out)
            for job, result, error in experiment.run_jobs(experiment.eval_job,
                    [j for j in eval_jobs if not experiment._job_done(j)], args.eval_jobs):
                if error:
                    raise RuntimeError(error)
                print(f"Evaluated {job['label']} {job['density']}: collision={result['collision']:.2f}", flush=True)
            evaluate.write_csv_atomic(experiment.read_parts(eval_jobs), out/"episodes.csv")
            manifest = experiment.build_manifest("development", seeds, specs, eval_jobs)
            manifest["env_configs"] = {s["label"]: experiment.read_json(Path(s["checkpoint"]).parent/"config.json")["env"]
                                       for s in specs}
            experiment.write_json(out/"manifest.json", manifest)
        if args.phase in ("all", "evaluate", "report"):
            episodes = experiment.read_episodes(out/"episodes.csv")
            per_run, summary, paired, delta = comparison_tables(episodes)
            for name, table in [("per_run", per_run), ("summary", summary), ("paired_by_seed", paired),
                                ("paired_differences", delta), ("crash_types", experiment.crash_type_table(episodes))]:
                evaluate.write_csv_atomic(table, out/f"{name}.csv")
            plot_comparison(summary, per_run, out)
            print(per_run[["experiment", "train_seed", "density", "collision", "distance_m", "return"]].to_string(index=False))
            print(f"Wrote comparison to {out}", flush=True)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
