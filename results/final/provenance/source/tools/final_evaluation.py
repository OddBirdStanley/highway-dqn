"""Freeze and evaluate existing checkpoints on fresh scenarios, then record matched demos.

    python -m tools.final_evaluation
    python -m tools.final_evaluation --phase videos

No training occurs. An existing protocol cannot be changed in place. Identical runs
resume completed evaluation jobs; --phase report/videos uses the frozen results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd

from hdqn import dqn, envs, evaluate, experiment, video
from tools import mp4_to_gif, speed_range

TRAIN_SEEDS = (0, 1, 2)
SEED_START = 3_000_000_000
SOURCE_FILES = ("tools/final_evaluation.py", "tools/speed_range.py", "tools/mp4_to_gif.py",
                "hdqn/envs.py", "hdqn/dqn.py", "hdqn/evaluate.py", "hdqn/experiment.py", "hdqn/video.py")
DEMO_RULES = {
    "improvement": "Candidate completes and control crashes; dense first, then moderate/light; lowest training/scenario seed.",
    "remaining_failure": "Candidate crashes; control completion first, then light/moderate/dense; lowest training/scenario seed.",
}


def json_seed_values(value):
    """Read explicit seed fields in existing manifests, without treating metrics as seeds."""
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("scenario_seed", "scenario_seeds", "seeds"):
                values = item if isinstance(item, list) else [item]
                found.update(int(v) for v in values if isinstance(v, int) and not isinstance(v, bool))
            found.update(json_seed_values(item))
    elif isinstance(value, list):
        for item in value:
            found.update(json_seed_values(item))
    return found


def audit_fresh_seeds(seeds, roots, exclude):
    """Check saved scenario evidence, in addition to keeping clear of reserved seed ranges."""
    proposed = set(seeds)
    if not proposed or min(proposed) < SEED_START or max(proposed) >= 2**32:
        raise ValueError("Final scenarios must be in [3,000,000,000, 2**32) to avoid existing split ranges")
    evidence = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or exclude.resolve() in path.resolve().parents:
                continue
            used = set()
            if path.suffix == ".json":
                used = json_seed_values(json.loads(path.read_text(encoding="utf-8-sig")))
            elif path.name.endswith((".csv", ".csv.gz")):
                header = pd.read_csv(path, nrows=0)
                if "scenario_seed" in header:
                    for chunk in pd.read_csv(path, usecols=["scenario_seed"], chunksize=100_000):
                        used.update(int(v) for v in chunk.scenario_seed.dropna().unique())
            if used:
                overlap = proposed & used
                if overlap:
                    raise ValueError(f"Previously used scenario seeds in {path}: {sorted(overlap)[:10]}")
                evidence.append({"path": str(path), "sha256": experiment.sha256_file(path),
                                 "unique_seed_count": len(used), "min": min(used), "max": max(used)})
    return {"scope": "Saved CSV/CSV.GZ scenario_seed columns and JSON seed fields in runs/results/deliverables/appendix; excludes this output folder. Training reset seeds are below 1e9.",
            "files": evidence, "overlap_count": 0}


def checkpoint_provenance(spec):
    root = Path(spec["checkpoint"]).parent
    raw = experiment.read_json(root / "config.json")
    complete = experiment.read_json(root / "complete.json")
    policy = experiment.make_policy(spec)
    checkpoint = policy.checkpoint
    validation = pd.read_csv(root / "validation.csv", float_precision="round_trip")
    best = validation.sort_values(["return", "step"], ascending=[False, True]).iloc[0]
    if (dqn.DQNConfig(**checkpoint["config"]) != dqn.DQNConfig(**raw["dqn"])
            or checkpoint["seed"] != spec["train_seed"]
            or checkpoint["env_config"] != raw["env"]
            or checkpoint["collision_reward"] != raw["collision_reward"]
            or checkpoint["train_env_configs"] != raw["train_env_configs"]
            or checkpoint["versions"] != raw["versions"]
            or checkpoint["step"] != int(best["step"])
            or checkpoint["step"] != complete["best_step"]
            or not math.isclose(checkpoint["validation"]["return"], best["return"], abs_tol=1e-12)
            or not math.isclose(complete["best_return"], best["return"], abs_tol=1e-12)):
        raise ValueError(f"{root}: checkpoint does not match its configuration and validation-selected best step")
    return {"path": spec["checkpoint"], "sha256": spec["sha256"], "configuration": raw,
            "selected_step": checkpoint["step"], "validation": checkpoint["validation"],
            "training_complete": complete,
            "files": {name: experiment.sha256_file(root / name)
                      for name in ("config.json", "complete.json", "validation.csv", "validation_by_density.csv")}}


def freeze_protocol(out, specs, seeds, can_create):
    checkpoints = {s["label"]: checkpoint_provenance(s) for s in specs}
    identity = {
        "schema_version": 1, "split": "final", "training_seeds": list(TRAIN_SEEDS),
        "scenario_seeds": seeds, "episodes_per_density_per_checkpoint": len(seeds),
        "total_episodes": len(specs) * len(envs.DENSITIES) * len(seeds),
        "candidate": {"experiment": "lower", "target_speeds_mps": list(speed_range.LOWER_SPEEDS)},
        "control": {"experiment": "standard", "target_speeds_mps": [20, 25, 30]},
        "checkpoints": checkpoints,
        "evaluation_environments": {s["label"]: {
            density: envs.env_config(density, target_speeds=checkpoints[s["label"]]["configuration"]["dqn"].get("target_speeds"))
            for density in envs.DENSITIES} for s in specs},
        "versions": experiment.library_versions(),
        "media_versions": {p: metadata.version(p) for p in ("imageio", "imageio-ffmpeg", "Pillow")},
        "ffmpeg_sha256": experiment.sha256_file(mp4_to_gif.find_ffmpeg()),
        "source_sha256": {p: experiment.sha256_file(p) for p in SOURCE_FILES},
        "checkpoint_selection": "Highest equal-density macro validation return; earliest step on ties. Existing best.pt only; no training or final-set selection.",
        "demo_selection": DEMO_RULES,
        "interpretation": "Demos are selected illustrations, not representative estimates. Report every density and training seed. Final outcomes must not retune this frozen candidate.",
    }
    protocol_path = out / "protocol.json"
    previous = experiment.read_json(protocol_path)
    if previous is not None:
        if previous["identity"] != identity:
            raise ValueError("Frozen protocol differs from current inputs/code. Restore the frozen inputs or use a new output folder and unused scenario seeds.")
        return previous
    if not can_create:
        raise ValueError("No frozen protocol; run the evaluate phase first")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is nonempty without a valid protocol; choose a fresh output folder")
    audit = audit_fresh_seeds(seeds, [Path(p) for p in ("runs", "results", "deliverables", "appendix")], out)
    protocol = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "identity": identity,
                "freshness_audit": audit}
    for path in SOURCE_FILES:
        destination = out / "provenance" / "source" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    for spec in specs:
        for name in checkpoints[spec["label"]]["files"]:
            destination = out / "provenance" / spec["label"] / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(spec["checkpoint"]).parent / name, destination)
    experiment.write_json(protocol_path, protocol)
    print(f"Frozen {len(seeds)} fresh scenarios per density; {identity['total_episodes']} episodes", flush=True)
    return protocol


def validate_episodes(episodes, specs, seeds):
    keys = ["experiment", "train_seed", "density", "scenario_seed"]
    expected = {(s["experiment"], s["train_seed"], density, seed)
                for s in specs for density in envs.DENSITIES for seed in seeds}
    actual = set(episodes[keys].itertuples(index=False, name=None))
    if len(episodes) != len(expected) or actual != expected or episodes.duplicated(keys).any():
        raise ValueError("Evaluation grid has missing, duplicate or unexpected episodes")
    if not np.isfinite(episodes[evaluate.METRICS].to_numpy(dtype=float)).all():
        raise ValueError("Evaluation contains nonfinite metrics")
    if set(episodes.split) != {"final"}:
        raise ValueError("Evaluation contains a different split")


def matched_cases(episodes):
    keys = ["train_seed", "density", "scenario_seed"]
    standard = episodes[episodes.experiment == "standard"]
    lower = episodes[episodes.experiment == "lower"]
    paired = lower.merge(standard, on=keys, suffixes=("_lower", "_standard"), validate="one_to_one")
    selections = []
    for kind in DEMO_RULES:
        if kind == "improvement":
            candidates = paired[(paired.completion_lower == 1) & (paired.collision_standard == 1)].copy()
            order = {"dense": 0, "moderate": 1, "light": 2}
        else:
            candidates = paired[paired.collision_lower == 1].copy()
            order = {"light": 0, "moderate": 1, "dense": 2}
        candidates["density_order"] = candidates.density.map(order)
        candidates["regression_order"] = -candidates.completion_standard if kind == "remaining_failure" else 0
        candidates = candidates.sort_values(["regression_order", "density_order", "train_seed", "scenario_seed"])
        case = {"kind": kind, "eligible_pairs": len(candidates), "selection_rule": DEMO_RULES[kind]}
        if len(candidates):
            first = candidates.iloc[0]
            case.update(train_seed=int(first.train_seed), density=first.density,
                        scenario_seed=int(first.scenario_seed), status="selected")
        else:
            case["status"] = "no_matching_case"
        selections.append(case)
    return selections


def check_replay(expected, recorded):
    for key in evaluate.ROW_COLUMNS:
        a, b = expected[key], recorded[key]
        equal = a == b if isinstance(a, str) else math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-9)
        if not equal:
            raise ValueError(f"Recorded replay differs from evaluation for {key}: {a} vs {b}")


def record_demos(out, specs, episodes):
    selections = matched_cases(episodes)
    by_label = {s["label"]: s for s in specs}
    clips, comparisons = [], []
    ffmpeg = mp4_to_gif.find_ffmpeg()
    gif_options = argparse.Namespace(width=1000, fps=5, start=0, duration=None, overwrite=True)
    for case in selections:
        if case["status"] != "selected":
            print(f"No matching demo: {case['kind']}", flush=True)
            continue
        paths = []
        for family in speed_range.FAMILIES:
            label = f"{family}_seed{case['train_seed']}"
            spec = by_label[label]
            stem = f"{case['kind']}_{label}_{case['density']}_{case['scenario_seed']}"
            path = out / "videos" / f"{stem}.mp4"
            speeds = "20/25/30" if family == "standard" else "15/20/25/30"
            title = f"{family} {speeds} m/s | seed {case['train_seed']} | {case['density']} | scenario {case['scenario_seed']}"
            got = video.record_episode(experiment.make_policy(spec), case["density"], case["scenario_seed"], path, title=title)
            expected = episodes[(episodes.experiment == family) & (episodes.train_seed == case["train_seed"])
                                & (episodes.density == case["density"]) & (episodes.scenario_seed == case["scenario_seed"])].iloc[0]
            check_replay(expected, got)
            gif_path = path.with_suffix(".gif")
            mp4_to_gif.convert(path, gif_path, ffmpeg, gif_options)
            metrics = {key: got[key] for key in evaluate.ROW_COLUMNS}
            clips.append({**case, "experiment": family, "checkpoint": spec["checkpoint"],
                          "checkpoint_sha256": spec["sha256"], "metrics": metrics,
                          "evaluation_metrics_match": True, "mp4": str(path.relative_to(out)),
                          "gif": str(gif_path.relative_to(out)), "mp4_sha256": experiment.sha256_file(path),
                          "gif_sha256": experiment.sha256_file(gif_path)})
            paths.append(path)
            print(f"Recorded and verified {stem}", flush=True)
        comparison = out / "videos" / f"{case['kind']}_comparison.mp4"
        # Framesync holds the final state of the shorter episode; time stays aligned.
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                   "-i", str(paths[0]), "-i", str(paths[1]), "-filter_complex",
                   "[0:v]setpts=PTS-STARTPTS[top];[1:v]setpts=PTS-STARTPTS[bottom];[top][bottom]vstack=inputs=2:shortest=0[out]",
                   "-map", "[out]", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(comparison)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        mp4_to_gif.convert(comparison, comparison.with_suffix(".gif"), ffmpeg, gif_options)
        comparisons.append({**case, "layout": "standard on top; lower-speed candidate below; real time; shorter episode holds its final state",
                            "mp4": str(comparison.relative_to(out)), "gif": str(comparison.with_suffix(".gif").relative_to(out)),
                            "mp4_sha256": experiment.sha256_file(comparison),
                            "gif_sha256": experiment.sha256_file(comparison.with_suffix(".gif"))})
    manifest = {"protocol_sha256": experiment.sha256_file(out / "protocol.json"),
                "episodes_sha256": experiment.sha256_file(out / "episodes.csv"),
                "selections": selections, "clips": clips, "comparisons": comparisons}
    experiment.write_json(out / "videos" / "manifest.json", manifest)
    return manifest


def write_report(out, episodes):
    per_run, summary, paired, delta = speed_range.comparison_tables(episodes)
    for name, table in (("per_run", per_run), ("summary", summary), ("paired_by_seed", paired),
                        ("paired_differences", delta), ("crash_types", experiment.crash_type_table(episodes))):
        evaluate.write_csv_atomic(table, out / f"{name}.csv")
    lines = ["# Frozen final evaluation", "", f"{len(episodes)} held-out episodes across three densities, three training seeds and two conditions.",
             "Existing validation-selected checkpoints; no retraining or selection on final outcomes.", "",
             "Collision rates are mean +/- sample SD across three training seeds (100 = 100%).", "",
             "| Density | Standard collisions (%) | Candidate collisions (%) | Candidate minus standard (pp) | Standard distance (m) | Candidate distance (m) |",
             "|---|---:|---:|---:|---:|---:|"]
    for density in envs.DENSITIES:
        a = per_run[(per_run.density == density) & (per_run.experiment == "standard")]
        b = per_run[(per_run.density == density) & (per_run.experiment == "lower")]
        lines.append(f"| {density} | {100*a.collision.mean():.1f} +/- {100*a.collision.std():.1f} | {100*b.collision.mean():.1f} +/- {100*b.collision.std():.1f} | {100*(b.collision.mean()-a.collision.mean()):+.1f} | {a.distance_m.mean():.1f} | {b.distance_m.mean():.1f} |")
    lines += ["", "The candidate uses 15/20/25/30 m/s targets; the control uses 20/25/30. Both use mixed-density vanilla DQN and unchanged rewards/observations.",
              "All seeds and density rows remain in episodes.csv and per_run.csv. The summary includes return, speed, completion and lane-change metrics.",
              "Three training seeds limit generalization. A selected success clip does not establish an overall safety improvement; assess light, moderate and dense traffic separately.", "",
              "## Matched demonstrations", "", "Selection rules were frozen before evaluation. Clips illustrate outcomes and are not unbiased performance estimates.",
              "The comparison videos show the standard control above the candidate, synchronized in real time; the shorter episode holds its final state.", ""]
    for case in matched_cases(episodes):
        if case["status"] == "selected":
            lines.append(f"- {case['kind']}: training seed {case['train_seed']}, {case['density']}, scenario {case['scenario_seed']}. [MP4](videos/{case['kind']}_comparison.mp4), [GIF](videos/{case['kind']}_comparison.gif). Eligible pairs: {case['eligible_pairs']}.")
        else:
            lines.append(f"- {case['kind']}: no qualifying pair in the frozen evaluation set.")
    lines += ["", "protocol.json freezes configurations, checkpoint/source hashes, exact scenarios, versions and the freshness audit. provenance/ archives the source and run metadata. videos/manifest.json binds replay metrics and media hashes to the evaluation.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return per_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/final"))
    parser.add_argument("--phase", choices=("all", "evaluate", "report", "videos"), default="all")
    args = parser.parse_args(argv)
    if min(args.episodes, args.jobs) < 1 or args.seed_start < SEED_START or args.seed_start + args.episodes > 2**32:
        parser.error("Need positive episodes/jobs and final scenario seeds in [3,000,000,000, 2**32)")
    try:
        experiment._init_worker()
        reference, runs = Path("runs/density/mixed"), Path("runs/speed_range")
        speed_range.reference_configs(reference, TRAIN_SEEDS)
        specs = speed_range.policy_specs(reference, runs, TRAIN_SEEDS)
        seeds = list(range(args.seed_start, args.seed_start + args.episodes))
        freeze_protocol(args.out, specs, seeds, args.phase in ("all", "evaluate"))
        jobs = experiment.eval_jobs(specs, "final", seeds, args.out)
        if args.phase in ("all", "evaluate"):
            todo = [job for job in jobs if not experiment._job_done(job)]
            print(f"Evaluation: {len(todo)} jobs pending, {len(jobs)-len(todo)} reused", flush=True)
            for job, result, error in experiment.run_jobs(experiment.eval_job, todo, args.jobs):
                if error:
                    raise RuntimeError(error)
                print(f"Evaluated {job['label']} {job['density']}: collision={result['collision']:.3f} ({result['elapsed_s']:.1f}s)", flush=True)
            episodes = experiment.read_parts(jobs)
            validate_episodes(episodes, specs, seeds)
            evaluate.write_csv_atomic(episodes, args.out / "episodes.csv")
        if not all(experiment._job_done(job) for job in jobs):
            raise ValueError("Evaluation is incomplete; finish the evaluate phase")
        episodes = experiment.read_episodes(args.out / "episodes.csv")
        validate_episodes(episodes, specs, seeds)
        # Validate published episodes against the completed job outputs on every reuse.
        pd.testing.assert_frame_equal(episodes, experiment.read_parts(jobs), check_exact=True, check_dtype=False)
        per_run = write_report(args.out, episodes)
        if args.phase in ("all", "videos"):
            record_demos(args.out, specs, episodes)
        artifacts = {str(p.relative_to(args.out)): experiment.sha256_file(p)
                     for p in sorted(args.out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
        manifest = experiment.build_manifest("final", seeds, specs, jobs)
        manifest.update(protocol_sha256=experiment.sha256_file(args.out / "protocol.json"), artifacts=artifacts,
                        demo_manifest_sha256=experiment.sha256_file(args.out / "videos/manifest.json")
                        if (args.out / "videos/manifest.json").exists() else None)
        experiment.write_json(args.out / "manifest.json", manifest)
        print(per_run[["experiment", "train_seed", "density", "collision", "distance_m", "return"]].to_string(index=False))
        print(f"Saved final evaluation to {args.out}", flush=True)
    except (ValueError, RuntimeError, OSError, AssertionError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
