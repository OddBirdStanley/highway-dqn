"""Matched moderate-only / mixed-density training and development evaluation.

python -m tools.mixed_density --jobs 6
The reference hyperparameters come from runs/main/seed*/config.json. Both arms
select checkpoints by equal-weight validation return over all three densities.
"""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from hdqn import dqn, envs, evaluate, experiment

FAMILIES = ("moderate", "mixed")
LABELS = {"moderate": "Moderate-only training", "mixed": "Mixed-density training"}


def training_jobs(reference_runs, runs_dir, seeds, smoke=False):
    configs = []
    for seed in seeds:
        raw = experiment.read_json(Path(reference_runs) / f"seed{seed}" / "config.json")
        if not raw:
            raise ValueError(f"missing reference config for seed {seed}")
        cfg = dqn.DQNConfig(**raw["dqn"])
        if cfg.train_density != "moderate" or raw["collision_reward"] != -1:
            raise ValueError("reference must use moderate-only training and collision reward -1")
        configs.append(cfg)
    if any(c != configs[0] for c in configs):
        raise ValueError("reference seeds must share hyperparameters")
    cfg = replace(configs[0], validation_density="all")
    if smoke:
        cfg = replace(cfg, total_steps=128, learning_starts=64, batch_size=32,
                      val_every=64, val_episodes=1)
    jobs = []
    for family in FAMILIES:
        overrides = asdict(replace(cfg, train_density=family))
        family_jobs = experiment.train_jobs(["main"], seeds, runs_dir, overrides, tag=family)
        for job in family_jobs:
            job["experiment"] = family
        jobs.extend(family_jobs)
    return jobs


def policy_specs(runs_dir, seeds):
    runs = [run for run in experiment.discover_runs(runs_dir, FAMILIES) if run[1] in seeds]
    if {(exp, seed) for exp, seed, _ in runs} != {(exp, seed) for exp in FAMILIES for seed in seeds}:
        raise ValueError("both arms must have completed runs for every requested training seed")
    experiment.check_run_configs(runs)
    setups = []
    specs = []
    for exp, seed, best in runs:
        cfg = experiment.read_json(best.parent / "config.json")
        expected = exp
        if cfg["dqn"].get("train_density") != expected or cfg["dqn"].get("validation_density") != "all":
            raise ValueError(f"{best}: wrong training or validation density")
        if cfg["collision_reward"] != -1 or cfg["env"] != envs.env_config():
            raise ValueError(f"{best}: reward or environment changed")
        normalized = asdict(dqn.DQNConfig(**cfg["dqn"]))
        setups.append({k: v for k, v in normalized.items() if k not in ("train_density", "device")})
        specs.append({"label": f"{exp}_seed{seed}", "policy": "dqn", "experiment": exp,
                      "train_seed": seed, "kind": "dqn", "checkpoint": str(best),
                      "sha256": experiment.sha256_file(best),
                      "code": experiment.code_hash("envs", "evaluate", "dqn")})
    if any(s != setups[0] for s in setups):
        raise ValueError("comparison arms differ in hyperparameters beyond training density")
    return specs


def comparison_tables(episodes):
    per_run = experiment.per_run_table(episodes)
    summary = experiment.summary_table(episodes, per_run)
    paired = []
    for metric in ("collision", "completion", "distance_m", "avg_speed_mps", "lane_changes_per_min", "return"):
        wide = per_run.pivot(index=["train_seed", "density"], columns="experiment", values=metric)
        if wide.isna().any().any() or set(wide.columns) != set(FAMILIES):
            raise ValueError("comparison needs matched training seeds in both arms")
        for (seed, density), values in wide.iterrows():
            paired.append({"train_seed": seed, "density": density, "metric": metric,
                           "moderate": values["moderate"], "mixed": values["mixed"],
                           "mixed_minus_moderate": values["mixed"] - values["moderate"]})
    paired = pd.DataFrame(paired)
    delta = (paired.groupby(["density", "metric"])["mixed_minus_moderate"]
             .agg(["mean", "std", "count"]).reset_index())
    return per_run, summary, paired, delta


def plot_comparison(summary, per_run, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    densities = tuple(envs.DENSITIES)
    for ax, metric, title, scale in zip(axes, ["collision", "distance_m", "return"],
                                      ["Collision rate (%)", "Distance travelled (m)", "Episode return"],
                                      [100, 1, 1]):
        for family, offset, color in zip(FAMILIES, [-0.09, 0.09], ["#0072B2", "#D55E00"]):
            rows = summary[(summary.experiment == family) & (summary.metric == metric)].set_index("density").loc[list(densities)]
            x = np.arange(3) + offset
            ax.errorbar(x, rows["mean"] * scale, yerr=rows["std"] * scale,
                        fmt="o-", color=color, capsize=4, label=LABELS[family])
            for index, density in enumerate(densities):
                values = per_run[(per_run.experiment == family) & (per_run.density == density)][metric]
                ax.scatter(np.full(len(values), x[index]), values * scale, color=color, s=12, alpha=0.45)
        ax.set_xticks(range(3), densities)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        if metric == "collision":
            ax.set_ylim(0, 100)
    axes[0].legend(fontsize=8)
    fig.suptitle("Development scenarios; mean ± SD across training seeds", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"comparison.{extension}", dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--reference-runs", type=Path, default=Path("runs/main"))
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--phase", choices=["all", "train", "evaluate", "report"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if min(args.jobs, args.episodes) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("jobs/episodes must be positive and seeds unique")
    runs_dir = args.runs_dir or Path("runs/scratch/density_smoke" if args.smoke else "runs/density")
    results_dir = args.results_dir or Path("runs/scratch/density_smoke_results" if args.smoke else "results/density")
    out = results_dir / "development"
    try:
        jobs = training_jobs(args.reference_runs, runs_dir, args.seeds, args.smoke)
        if args.phase in ("all", "train"):
            results_dir.mkdir(parents=True, exist_ok=True)
            protocol = {"training_jobs": jobs, "sampling": "uniform per episode; steps need not be equally split",
                        "validation": "equal macro mean return over all densities, earliest checkpoint on ties",
                        "validation_episodes_per_density": jobs[0]["overrides"]["val_episodes"],
                        "evaluation_split": "development", "versions": dqn.library_versions(),
                        "source_sha256": {p: experiment.sha256_file(Path(p))
                                          for p in [__file__, dqn.__file__, envs.__file__, evaluate.__file__]}}
            experiment.write_json(results_dir / "protocol.json", protocol)
            for job in jobs:
                print(f"Queue {job['experiment']} seed {job['seed']}: {job['run_dir']}", flush=True)
            failed = []
            for job, result, error in experiment.run_jobs(experiment.train_job, jobs, args.jobs, fresh_process=True):
                if error or result["status"] != "ok":
                    failed.append(error or result["error"])
                else:
                    print(f"Completed {job['run_dir']} in {result['elapsed_s']} s", flush=True)
            if failed:
                raise RuntimeError("\n".join(failed))
        if args.phase in ("all", "evaluate"):
            specs = policy_specs(runs_dir, args.seeds)
            seeds = envs.seeds("development", args.episodes)
            eval_jobs = experiment.eval_jobs(specs, "development", seeds, out)
            todo = [job for job in eval_jobs if not experiment._job_done(job)]
            for job, result, error in experiment.run_jobs(experiment.eval_job, todo, args.jobs):
                if error:
                    raise RuntimeError(error)
                print(f"Evaluated {job['label']} {job['density']}: collision={result['collision']:.2f}", flush=True)
            episodes = experiment.read_parts(eval_jobs)
            evaluate.write_csv_atomic(episodes, out / "episodes.csv")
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
