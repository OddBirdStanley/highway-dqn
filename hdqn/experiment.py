"""Experiment orchestration CLI (proposal role C).

    python3 -m hdqn.experiment train     [--experiments main pen0 ...] [--seeds 0 1 2]
                                         [--tag NAME] [--set key=value ...]
    python3 -m hdqn.experiment pilot     --tag NAME ...   (train with a required tag)
    python3 -m hdqn.experiment tune-rule [--episodes 50]
    python3 -m hdqn.experiment evaluate  --split development|test [--episodes 100] [--experiments ...]
    python3 -m hdqn.experiment aggregate --split ...
    python3 -m hdqn.experiment figures   --split ...
    python3 -m hdqn.experiment videos    --split ...

Every command takes --jobs N (parallel processes) where it runs simulations, and skips work
whose inputs (seeds, checkpoint hashes, parameters, code) match what is already on disk.
"""
import argparse
import ast
import dataclasses
import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import envs, evaluate

EXPERIMENTS = {"main": -1.0, "pen0": 0.0, "pen3": -3.0, "pen10": -10.0}
TRAIN_SEEDS = (0, 1, 2)
EVAL_COLLISION_REWARD = envs.DEFAULT_COLLISION_REWARD  # common evaluation reward
RANDOM_POLICY_SEED = 0
N_BOOT, BOOT_SEED = 10_000, 20_261_128
RUN_DIR_RE = re.compile(r"^seed(\d+)$")
VIDEO_DENSITIES = ("moderate", "dense")
VIDEO_FAILURES = 2
BASELINE, NO_SEED = "baseline", -1
PKG = Path(__file__).resolve().parent

# Markdown tables: column -> (label, scale, decimals).
TABLE_METRICS = {
    "collision": ("Collision rate (%)", 100.0, 1),
    "completion": ("Collision-free completion rate (%)", 100.0, 1),
    "distance_m": ("Distance travelled (m)", 1.0, 0),
    "avg_speed_mps": ("Average speed (m/s)", 1.0, 2),
    "lane_changes_per_min": ("Lane changes per minute", 1.0, 2),
    "return": ("Episode return (common reward)", 1.0, 2),
}
POLICY_LABEL = {"random": "Random", "rule_based": "Rule-based", "dqn": "DQN"}


# ---- small helpers -----------------------------------------------------------------------

class UsageError(ValueError):
    """Bad command-line input; reported without a traceback."""


def _log(msg):
    print(f"[experiment] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash(*modules):
    """Hash of package source files: evaluation results depend on this code."""
    h = hashlib.sha256()
    for m in modules:
        h.update((PKG / f"{m}.py").read_bytes())
    return h.hexdigest()[:16]


def _jsonable(obj):
    return json.loads(json.dumps(obj))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def library_versions():
    out = {}
    for name in ("highway-env", "gymnasium", "torch", "numpy", "pandas"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "missing"
    out["python"] = sys.version.split()[0]
    return out


def _init_worker():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def run_jobs(fn, jobs, n_jobs, fresh_process=False):
    """Yield (job, result, error_text) for each job; in-process when n_jobs <= 1."""
    if n_jobs <= 1 or len(jobs) <= 1:
        for job in jobs:
            try:
                yield job, fn(job), None
            except Exception:
                yield job, None, traceback.format_exc()
        return
    ctx = multiprocessing.get_context("spawn")
    kw = {"max_tasks_per_child": 1} if fresh_process else {}
    with ProcessPoolExecutor(min(n_jobs, len(jobs)), mp_context=ctx, initializer=_init_worker,
                             **kw) as ex:
        futures = {ex.submit(fn, job): job for job in jobs}
        for fut in as_completed(futures):
            try:
                yield futures[fut], fut.result(), None
            except Exception:
                yield futures[fut], None, traceback.format_exc()


# ---- --set parsing -------------------------------------------------------------------------

def _parse_literal(raw):
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _coerce(key, raw, value, default):
    if isinstance(default, bool):
        if isinstance(value, bool) or value in (0, 1):
            return bool(value)
    elif isinstance(default, int):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
    elif isinstance(default, float):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif isinstance(default, tuple):
        if isinstance(value, (list, tuple)):
            return tuple(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (value,)
    elif isinstance(default, str):
        return raw
    else:  # None or another type: keep the parsed literal
        return value
    raise UsageError(f"--set {key}={raw}: expected {type(default).__name__}")


def parse_overrides(items, cls=None):
    """['total_steps=400', 'lr=1e-3', 'hidden=64,64'] -> typed kwargs for `cls` (DQNConfig)."""
    if cls is None:
        from .dqn import DQNConfig as cls
    fields = {f.name: f for f in dataclasses.fields(cls)}
    out = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not sep or not raw:
            raise UsageError(f"--set expects key=value, got {item!r}")
        if key not in fields:
            raise UsageError(f"--set {key}: unknown {cls.__name__} field; known: {sorted(fields)}")
        f = fields[key]
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        else:
            default = None
        out[key] = _coerce(key, raw, _parse_literal(raw), default)
    return out


# ---- train ----------------------------------------------------------------------------------

class RunLog(io.TextIOBase):
    """stdout/stderr sink for one training run, written to <run_dir>/train.log.

    Text is buffered until dqn.train has prepared the run directory (config.json exists), so
    the log file never makes a fresh directory look like an interrupted run.
    """

    def __init__(self, run_dir):
        super().__init__()
        self.run_dir, self.buf, self.fh = Path(run_dir), [], None

    def writable(self):
        return True

    def _open(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.run_dir / "train.log", "a", buffering=1)
        self.fh.write("".join(self.buf))
        self.buf = []

    def write(self, s):
        if self.fh is None and (self.run_dir / "config.json").exists():
            self._open()
        if self.fh is None:
            self.buf.append(s)
        else:
            self.fh.write(s)
        return len(s)

    def flush(self):
        if self.fh is not None:
            self.fh.flush()

    def finish(self):
        if self.fh is None and self.buf:
            self._open()
        if self.fh is not None:
            self.fh.close()
        self.fh, self.buf = None, []


def move_aside(run_dir, reason):
    """Same convention as dqn.train: <run_dir>_<reason>_<ns> (never matched by RUN_DIR_RE)."""
    aside = Path(f"{run_dir}_{reason}_{time.time_ns()}")
    Path(run_dir).rename(aside)
    return aside


def train_job(job):
    """One (experiment, seed) training run; stdout/stderr go to <run_dir>/train.log."""
    from . import dqn
    _init_worker()
    run_dir = Path(job["run_dir"])
    if run_dir.exists() and any(run_dir.iterdir()) and not (run_dir / "complete.json").exists():
        aside = move_aside(run_dir, "interrupted")
        notes = [f"moved incomplete run aside to {aside}\n"]
    else:
        notes = []
    log, t0 = RunLog(run_dir), time.time()
    log.buf.extend(notes)
    result = {"run_dir": str(run_dir), "status": "ok", "best": None, "error": None}
    try:
        with redirect_stdout(log), redirect_stderr(log):
            cfg = dqn.DQNConfig(**job["overrides"])
            args = (cfg, job["seed"], job["collision_reward"], run_dir)
            execution = ({"validation_workers": job["validation_workers"]}
                         if "validation_workers" in job else {})
            header = (f"train experiment={job['experiment']} seed={job['seed']} "
                      f"collision_reward={job['collision_reward']:g} overrides={job['overrides']}")
            print(header)
            try:
                best = dqn.train(*args, **execution)
            except FileExistsError:
                if not (run_dir / "complete.json").exists():
                    raise
                log.finish()  # its train.log moves with the old run
                aside = move_aside(run_dir, "superseded")
                print(f"completed run with a different config moved to {aside}; retraining")
                print(header)
                best = dqn.train(*args, **execution)
            result["best"] = str(best)
    except Exception:
        result.update(status="failed", error=traceback.format_exc())
        log.write(result["error"])
    finally:
        log.finish()
    result["elapsed_s"] = round(time.time() - t0, 1)
    return result


def train_jobs(experiments, seeds, runs_dir, overrides, tag=None):
    if tag and len(experiments) != 1:
        raise UsageError("--tag names one run family: give exactly one experiment")
    jobs = []
    for exp in experiments:
        if exp not in EXPERIMENTS:
            raise UsageError(f"unknown experiment {exp!r}; known: {list(EXPERIMENTS)}")
        for seed in dict.fromkeys(int(s) for s in seeds):
            jobs.append({"experiment": exp, "seed": seed, "collision_reward": EXPERIMENTS[exp],
                         "overrides": overrides,
                         "run_dir": str(Path(runs_dir) / (tag or exp) / f"seed{seed}")})
    return jobs


def cmd_train(args):
    from . import dqn
    overrides = parse_overrides(args.set)
    try:
        dqn.DQNConfig(**overrides)  # fail here, not in every worker
    except (TypeError, ValueError) as e:
        raise UsageError(f"invalid DQNConfig: {e}") from None
    experiments = args.experiments or (["main"] if args.tag else list(EXPERIMENTS))
    jobs = train_jobs(experiments, args.seeds, args.runs_dir, overrides, args.tag)
    for j in jobs:
        _log(f"queue {j['experiment']} seed{j['seed']} -> {j['run_dir']}/train.log")
    failed = 0
    for job, res, err in run_jobs(train_job, jobs, args.jobs, fresh_process=True):
        if err or res["status"] != "ok":
            failed += 1
            text = err or res["error"]
            _log(f"FAILED {job['run_dir']}: {text.strip().splitlines()[-1]}")
        else:
            _log(f"done {job['run_dir']} ({res['elapsed_s']} s) -> {res['best']}")
    return 1 if failed else 0


# ---- tune-rule ------------------------------------------------------------------------------

def load_rule_params(results_dir):
    """dict of RuleParams fields from results/rule_params.json, or None."""
    from .policies import RuleParams
    data = read_json(Path(results_dir) / "rule_params.json")
    if data is None:
        return None
    names = {f.name for f in dataclasses.fields(RuleParams)}
    return dataclasses.asdict(RuleParams(**{k: v for k, v in data.items() if k in names}))


def cmd_tune_rule(args):
    from . import policies
    results = Path(args.results_dir)
    spec = {"n_episodes": args.episodes, "density": envs.TRAIN_DENSITY,
            "seeds": envs.seeds("validation", args.episodes),
            "code": code_hash("envs", "evaluate", "policies")}
    params_path, table_path, spec_path = (results / "rule_params.json",
                                          results / "rule_tuning.csv", results / "rule_tuning.json")
    if (not args.force and read_json(spec_path) == spec and params_path.exists()
            and table_path.exists()):
        _log(f"rule tuning up to date: {params_path} = {read_json(params_path)}")
        return 0
    t0 = time.time()
    params, table = policies.tune_rule_based(n_episodes=args.episodes, density=envs.TRAIN_DENSITY,
                                             n_jobs=args.jobs)
    evaluate.write_csv_atomic(table, table_path)
    write_json(params_path, dataclasses.asdict(params))
    write_json(spec_path, spec)
    _log(f"rule tuning: {len(table)} combinations x {args.episodes} episodes in "
         f"{time.time() - t0:.0f} s; best {dataclasses.asdict(params)} -> {params_path}")
    return 0


# ---- evaluate -------------------------------------------------------------------------------

def discover_runs(runs_dir, experiments):
    """[(experiment, train_seed, best.pt)] for completed runs only (seed<k> folders)."""
    found = []
    for exp in experiments:
        exp_dir = Path(runs_dir) / exp
        if not exp_dir.is_dir():
            _log(f"no runs for {exp} in {exp_dir}")
            continue
        for d in sorted(exp_dir.iterdir(), key=lambda p: p.name):
            m = RUN_DIR_RE.match(d.name)
            if not (m and d.is_dir()):
                continue
            best = d / "best.pt"
            if (d / "complete.json").exists() and best.exists():
                found.append((exp, int(m.group(1)), best))
            else:
                _log(f"skip incomplete run {d}")
    return sorted(found, key=lambda r: (r[0], r[1]))


def check_run_configs(runs):
    """Refuse runs that would be mislabelled or pooled unfairly: a known experiment's runs must
    use its collision reward; seeds of one experiment, and all known experiments (equal
    budgets), must share the DQN and env config (collision reward and device aside)."""
    groups = {}
    for exp, seed, best in runs:
        run_dir = Path(best).parent
        cfg = read_json(run_dir / "config.json")
        if not isinstance(cfg, dict) or not {"dqn", "env", "collision_reward"} <= set(cfg):
            raise UsageError(f"{run_dir}: config.json missing or incomplete")
        if exp in EXPERIMENTS and cfg["collision_reward"] != EXPERIMENTS[exp]:
            raise UsageError(f"{run_dir}: trained with collision_reward {cfg['collision_reward']}, "
                             f"but {exp} means {EXPERIMENTS[exp]}")
        from .dqn import normalize_run_identity
        normalized = normalize_run_identity(cfg)
        setup = {"dqn": {k: v for k, v in normalized["dqn"].items() if k != "device"},
                 "env": {k: v for k, v in cfg["env"].items() if k != "collision_reward"}}
        groups.setdefault(None if exp in EXPERIMENTS else exp, []).append((run_dir, setup))
    for items in groups.values():
        ref_dir, ref = items[0]
        for run_dir, setup in items[1:]:
            if setup != ref:
                diff = sorted(f"{part}.{k}" for part in ref for k in set(ref[part]) | set(setup[part])
                              if ref[part].get(k) != setup[part].get(k))
                raise UsageError(f"{run_dir} and {ref_dir} differ in {diff}; "
                                 "retrain so pooled runs share one config")


def policy_specs(runs_dir, results_dir, experiments):
    specs = [{"label": "random", "policy": "random", "experiment": BASELINE, "train_seed": NO_SEED,
              "kind": "random", "seed": RANDOM_POLICY_SEED,
              "code": code_hash("envs", "evaluate", "policies")}]
    rule = load_rule_params(results_dir)
    if rule is None:
        _log(f"WARNING: {Path(results_dir) / 'rule_params.json'} missing (run tune-rule); "
             "rule-based baseline skipped")
    else:
        specs.append({"label": "rule_based", "policy": "rule_based", "experiment": BASELINE,
                      "train_seed": NO_SEED, "kind": "rule", "params": rule,
                      "code": code_hash("envs", "evaluate", "policies")})
    runs = discover_runs(runs_dir, experiments)
    check_run_configs(runs)
    for exp, seed, best in runs:
        specs.append({"label": f"{exp}_seed{seed}", "policy": "dqn", "experiment": exp,
                      "train_seed": seed, "kind": "dqn", "checkpoint": str(best),
                      "sha256": sha256_file(best), "code": code_hash("envs", "evaluate", "dqn")})
    return specs


def make_policy(spec):
    if spec["kind"] == "random":
        from .policies import RandomPolicy
        return RandomPolicy(spec["seed"])
    if spec["kind"] == "rule":
        from .policies import RuleBasedPolicy, RuleParams
        return RuleBasedPolicy(RuleParams(**spec["params"]))
    if spec["kind"] == "dqn":
        from .dqn import load_policy
        return load_policy(spec["checkpoint"])
    raise ValueError(f"unknown policy kind {spec['kind']!r}")


KEY_FIELDS = ("label", "policy", "experiment", "train_seed", "kind", "seed", "params", "sha256",
              "code", "split", "density", "density_value", "collision_reward", "seeds")


def eval_jobs(specs, split, seeds, out_dir):
    out_dir = Path(out_dir)
    jobs = []
    for spec in specs:
        for density, value in envs.DENSITIES.items():
            name = f"{spec['label']}_{density}"
            job = dict(spec, split=split, density=density, density_value=value,
                       collision_reward=EVAL_COLLISION_REWARD, seeds=list(seeds),
                       part=str(out_dir / "parts" / f"{name}.csv"),
                       log_path=str(out_dir / "logs" / f"{name}.csv.gz"))
            job["key"] = _jsonable({k: job.get(k) for k in KEY_FIELDS})
            jobs.append(job)
    return jobs


def _job_done(job):
    part = Path(job["part"])
    return (part.exists() and Path(job["log_path"]).exists()
            and read_json(part.with_suffix(".json")) == job["key"])


def eval_job(job):
    """Evaluate one (policy, density); writes the part CSV, its key and the step log."""
    _init_worker()
    t0 = time.time()
    Path(job["log_path"]).parent.mkdir(parents=True, exist_ok=True)
    df = evaluate.run_episodes(make_policy(job), job["seeds"], density=job["density"],
                               collision_reward=job["collision_reward"], log_path=job["log_path"])
    ident = {"policy": job["policy"], "experiment": job["experiment"],
             "train_seed": job["train_seed"], "split": job["split"]}
    df = pd.concat([pd.DataFrame(ident, index=df.index), df], axis=1)
    part = Path(job["part"])
    evaluate.write_csv_atomic(df, part)
    write_json(part.with_suffix(".json"), job["key"])
    return {"collision": float(df["collision"].mean()), "return": float(df["return"].mean()),
            "distance_m": float(df["distance_m"].mean()), "elapsed_s": time.time() - t0}


def read_parts(jobs):
    frames = [read_episodes(job["part"]) for job in jobs]
    df = pd.concat(frames, ignore_index=True)
    return df[evaluate.IDENTITY_COLUMNS + evaluate.EPISODE_COLUMNS]


def build_manifest(split, seeds, specs, jobs):
    rule = next((s["params"] for s in specs if s["kind"] == "rule"), None)
    return _jsonable({
        "split": split, "episodes": len(seeds), "seeds": list(seeds),
        "densities": envs.DENSITIES, "collision_reward": EVAL_COLLISION_REWARD,
        "random_policy_seed": RANDOM_POLICY_SEED, "rule_params": rule,
        "checkpoints": {s["label"]: {"experiment": s["experiment"], "train_seed": s["train_seed"],
                                     "path": s["checkpoint"], "sha256": s["sha256"]}
                        for s in specs if s["kind"] == "dqn"},
        "code": {s["label"]: s["code"] for s in specs},
        "env_config": envs.env_config(envs.TRAIN_DENSITY, EVAL_COLLISION_REWARD),
        "versions": library_versions(), "jobs": len(jobs)})


def cmd_evaluate(args):
    split, results = args.split, Path(args.results_dir)
    out_dir = results / split
    seeds = envs.seeds(split, args.episodes)
    experiments = args.experiments or list(EXPERIMENTS)
    specs = policy_specs(args.runs_dir, results, experiments)
    jobs = eval_jobs(specs, split, seeds, out_dir)
    todo = [j for j in jobs if args.force or not _job_done(j)]
    _log(f"evaluate {split}: {len(specs)} policies x {len(envs.DENSITIES)} densities x "
         f"{len(seeds)} episodes; {len(jobs) - len(todo)} jobs up to date, {len(todo)} to run")
    failed = 0
    for job, res, err in run_jobs(eval_job, todo, args.jobs):
        tag = f"{job['label']} {job['density']}"
        if err:
            failed += 1
            _log(f"FAILED {tag}: {err.strip().splitlines()[-1]}")
        else:
            _log(f"{tag}: collision {res['collision']:.2f} return {res['return']:.2f} "
                 f"distance {res['distance_m']:.0f} m ({res['elapsed_s']:.0f} s)")
    if failed:
        _log(f"{failed} jobs failed; {out_dir / 'episodes.csv'} not updated")
        return 1
    df = read_parts(jobs)
    evaluate.write_csv_atomic(df, out_dir / "episodes.csv")
    write_json(out_dir / "manifest.json", build_manifest(split, seeds, specs, jobs))
    _log(f"wrote {out_dir / 'episodes.csv'} ({len(df)} episodes) and manifest.json")
    return 0


# ---- aggregate ------------------------------------------------------------------------------

def _sort_key_frame(df):
    order = {"random": 0, "rule_based": 1, "dqn": 2}
    exp_order = {e: i for i, e in enumerate(EXPERIMENTS)}
    dens_order = {d: i for i, d in enumerate(envs.DENSITIES)}
    return (df["policy"].map(order).fillna(9), df["experiment"].map(exp_order).fillna(9),
            df["experiment"], df["density"].map(dens_order).fillna(9))


def _sorted(df, extra=()):
    keys = _sort_key_frame(df)
    tmp = df.assign(_p=keys[0], _e=keys[1], _en=keys[2], _d=keys[3])
    cols = ["_p", "_e", "_en", *extra, "_d"]
    return tmp.sort_values(cols, kind="stable").drop(columns=["_p", "_e", "_en", "_d"]) \
              .reset_index(drop=True)


def per_run_table(episodes):
    by = ["policy", "experiment", "train_seed", "density", "density_value"]
    return _sorted(evaluate.summarize(episodes, by), extra=("train_seed",))


def t_interval(values, level=0.95):
    from scipy import stats
    x = np.asarray(values, float)
    n = len(x)
    mean = float(x.mean())
    if n < 2:
        return mean, float("nan"), float("nan"), float("nan")
    std = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * std / math.sqrt(n)
    return mean, std, mean - half, mean + half


def bootstrap_means(matrix, n_boot=N_BOOT, seed=BOOT_SEED, level=0.95):
    """Percentile interval of column means; one resampling of rows shared by all columns."""
    x = np.asarray(matrix, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = np.stack([x[:, j][idx].mean(axis=1) for j in range(x.shape[1])], axis=1)
    lo, hi = np.percentile(means, [50 * (1 - level), 50 * (1 + level)], axis=0)
    return lo, hi


def summary_table(episodes, per_run=None, n_boot=N_BOOT, seed=BOOT_SEED):
    """Long table: one row per (policy, experiment, density, metric).

    DQN: mean, std and 95% t-interval over training-seed means (n = seeds).
    Baselines: mean and 95% percentile bootstrap interval over episodes (n = episodes).
    """
    per_run = per_run_table(episodes) if per_run is None else per_run
    metrics = [m for m in evaluate.METRICS if m in episodes.columns]
    rows = []
    for (pol, exp, dens), ep in episodes.groupby(["policy", "experiment", "density"], sort=False):
        dval = float(ep["density_value"].iloc[0])
        base = {"policy": pol, "experiment": exp, "density": dens, "density_value": dval,
                "episodes": len(ep)}
        if pol == "dqn":
            pr = per_run[(per_run["policy"] == pol) & (per_run["experiment"] == exp)
                         & (per_run["density"] == dens)]
            for m in metrics:
                mean, std, lo, hi = t_interval(pr[m])
                rows.append(dict(base, metric=m, mean=mean, std=std, ci_low=lo, ci_high=hi,
                                 seed_min=float(pr[m].min()), seed_max=float(pr[m].max()),
                                 n=len(pr), ci_method="t95_train_seeds"))
        else:
            x = ep[metrics].to_numpy(float)
            lo, hi = bootstrap_means(x, n_boot, seed) if len(x) > 1 else (
                np.full(len(metrics), np.nan), np.full(len(metrics), np.nan))
            for i, m in enumerate(metrics):
                rows.append(dict(base, metric=m, mean=float(x[:, i].mean()), std=float("nan"),
                                 ci_low=float(lo[i]), ci_high=float(hi[i]), n=len(x),
                                 ci_method="bootstrap95_episodes"))
    out = pd.DataFrame(rows)
    return _sorted(out, extra=()) if len(out) else out


def crash_type_table(episodes):
    ep = episodes.assign(crash_type=episodes["crash_type"].fillna(""))
    rows = []
    for (pol, exp, dens), g in ep.groupby(["policy", "experiment", "density"], sort=False):
        row = {"policy": pol, "experiment": exp, "density": dens, "episodes": len(g),
               "train_seeds": g["train_seed"].nunique(), "collisions": int(g["collision"].sum())}
        row.update({ct: int((g["crash_type"] == ct).sum()) for ct in evaluate.CRASH_TYPES})
        rows.append(row)
    out = pd.DataFrame(rows)
    return _sorted(out) if len(out) else out


def _fmt(row, scale, dec):
    mean = row["mean"] * scale
    if row.get("ci_method") == "t95_train_seeds" and np.isfinite(row.get("std", np.nan)):
        return (f"{mean:.{dec}f} ± {row['std'] * scale:.{dec}f} "
                f"({row['seed_min'] * scale:.{dec}f}–{row['seed_max'] * scale:.{dec}f})")
    if not np.isfinite(row["ci_low"]):
        return f"{mean:.{dec}f} (n={int(row['n'])})"
    return f"{mean:.{dec}f} [{row['ci_low'] * scale:.{dec}f}, {row['ci_high'] * scale:.{dec}f}]"


def _row_label(pol, exp, n):
    if pol != "dqn":
        return POLICY_LABEL.get(pol, pol)
    cr = EXPERIMENTS.get(exp)
    reward = f"collision reward {cr:g}" if cr is not None else exp
    return f"DQN {exp} ({reward}; {n} seed{'s' if n != 1 else ''})"


def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _metric_tables(summary, groups):
    """groups: [(policy, experiment)] in row order."""
    out = []
    densities = [d for d in envs.DENSITIES if (summary["density"] == d).any()]
    for metric, (label, scale, dec) in TABLE_METRICS.items():
        rows = []
        for pol, exp in groups:
            sel = summary[(summary["policy"] == pol) & (summary["experiment"] == exp)
                          & (summary["metric"] == metric)]
            if sel.empty:
                continue
            cells = []
            for d in densities:
                r = sel[sel["density"] == d]
                cells.append(_fmt(r.iloc[0], scale, dec) if len(r) else "-")
            rows.append([_row_label(pol, exp, int(sel["n"].iloc[0])), *cells])
        if rows:
            out.append(f"### {label}\n\n" + _md_table(["Policy", *[d.capitalize() for d in densities]],
                                                      rows))
    return out


def _crash_md(crashes, groups):
    rows = []
    for pol, exp in groups:
        sel = crashes[(crashes["policy"] == pol) & (crashes["experiment"] == exp)]
        for _, r in sel.iterrows():
            rows.append([_row_label(pol, exp, int(r["train_seeds"])), r["density"],
                         f"{int(r['collisions'])}/{int(r['episodes'])}",
                         *[str(int(r[ct])) for ct in evaluate.CRASH_TYPES]])
    if not rows:
        return None
    return _md_table(["Policy", "Density", "Collisions", *evaluate.CRASH_TYPES], rows)


def tables_markdown(summary, crashes, split, n_episodes):
    main_groups = [("random", BASELINE), ("rule_based", BASELINE), ("dqn", "main")]
    pen_groups = [("dqn", e) for e in sorted(EXPERIMENTS, key=lambda e: -EXPERIMENTS[e])]
    parts = [f"# Evaluation results ({split} split)",
             f"Common evaluation reward (collision reward {EVAL_COLLISION_REWARD:g}) for every policy; "
             f"{n_episodes} episodes per policy and density on the same scenario seeds.",
             "DQN rows: mean ± SD across training seeds (each seed's mean over episodes), with the "
             "per-seed range in parentheses; 95% t-intervals across seeds are in summary.csv. "
             "Baseline rows: mean over episodes [95% percentile bootstrap interval, "
             f"{N_BOOT} resamples, seed {BOOT_SEED}].",
             "## Main comparison"]
    parts += _metric_tables(summary, main_groups) or ["No data."]
    crash_main = _crash_md(crashes, main_groups)
    if crash_main:
        parts += ["### Crash types (episode counts, summed over training seeds)", crash_main]
    parts.append("## Collision-penalty experiment (training reward varies; evaluation reward fixed)")
    parts += _metric_tables(summary, pen_groups) or ["No data."]
    crash_pen = _crash_md(crashes, pen_groups)
    if crash_pen:
        parts += ["### Crash types (episode counts, summed over training seeds)", crash_pen]
    return "\n\n".join(parts) + "\n"


def aggregate(episodes, n_boot=N_BOOT, seed=BOOT_SEED):
    episodes = episodes.assign(crash_type=episodes["crash_type"].fillna(""))
    per_run = per_run_table(episodes)
    summary = summary_table(episodes, per_run, n_boot, seed)
    crashes = crash_type_table(episodes)
    n_episodes = int(per_run["episodes"].max()) if len(per_run) else 0
    split = ",".join(sorted(episodes["split"].astype(str).unique()))
    return {"per_run": per_run, "summary": summary, "crash_types": crashes,
            "tables_md": tables_markdown(summary, crashes, split, n_episodes)}


def read_episodes(path):
    """Episode CSV with exact floats (round-trip parser) and "" for no crash."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")
    df["crash_type"] = df["crash_type"].fillna("")
    return df


def cmd_aggregate(args):
    out_dir = Path(args.results_dir) / args.split
    path = out_dir / "episodes.csv"
    if not path.exists():
        _log(f"{path} missing: run evaluate --split {args.split} first")
        return 1
    res = aggregate(read_episodes(path))
    evaluate.write_csv_atomic(res["per_run"], out_dir / "per_run.csv")
    evaluate.write_csv_atomic(res["summary"], out_dir / "summary.csv")
    evaluate.write_csv_atomic(res["crash_types"], out_dir / "crash_types.csv")
    (out_dir / "tables.md").write_text(res["tables_md"])
    _log(f"wrote per_run.csv, summary.csv, crash_types.csv, tables.md in {out_dir}")
    return 0


# ---- figures --------------------------------------------------------------------------------

def cmd_figures(args):
    from . import plots
    paths = plots.make_all(args.runs_dir, args.results_dir, args.split)
    for p in paths:
        _log(f"figure {p}")
    return 0


# ---- videos ---------------------------------------------------------------------------------

def median_seed(per_seed_return):
    """Training seed whose value is the median (lower median for even counts; ties -> lower seed)."""
    items = sorted(per_seed_return.items(), key=lambda kv: (kv[1], kv[0]))
    return int(items[(len(items) - 1) // 2][0])


def select_video_episodes(episodes):
    """Deterministic picks: DQN-main median-return seed and the rule-based baseline; per density
    in VIDEO_DENSITIES the first collision-free episode and the first VIDEO_FAILURES crashes."""
    sources = []
    dqn = episodes[(episodes["policy"] == "dqn") & (episodes["experiment"] == "main")]
    mod = dqn[dqn["density"] == "moderate"]
    if len(mod):
        sources.append(("dqn", "main", median_seed(mod.groupby("train_seed")["return"].mean().to_dict())))
    if (episodes["policy"] == "rule_based").any():
        sources.append(("rule_based", BASELINE, NO_SEED))
    picks = []
    for pol, exp, ts in sources:
        sub = episodes[(episodes["policy"] == pol) & (episodes["experiment"] == exp)
                       & (episodes["train_seed"] == ts)]
        for dens in VIDEO_DENSITIES:
            d = sub[sub["density"] == dens].sort_values("episode")
            chosen = [("success", d[d["collision"] == 0].head(1)),
                      ("failure", d[d["collision"] == 1].head(VIDEO_FAILURES))]
            for kind, rows in chosen:
                for i, (_, r) in enumerate(rows.iterrows(), start=1):
                    picks.append({"policy": pol, "experiment": exp, "train_seed": int(ts),
                                  "density": dens, "kind": kind, "rank": i,
                                  "episode": int(r["episode"]),
                                  "scenario_seed": int(r["scenario_seed"]),
                                  "collision": int(r["collision"]),
                                  "distance_m": float(r["distance_m"]),
                                  "crash_type": r["crash_type"] or ""})
    return pd.DataFrame(picks)


def video_job(job):
    from . import video
    _init_worker()
    row = video.record_episode(make_policy(job), job["density"], job["scenario_seed"], job["path"],
                               title=job["title"])
    return {"video_collision": int(row["collision"]), "video_distance_m": float(row["distance_m"]),
            "video_crash_type": row.get("crash_type", "")}


INDEX_COLUMNS = ["split", "policy", "experiment", "train_seed", "density", "kind", "rank",
                 "episode", "scenario_seed", "collision", "distance_m", "crash_type",
                 "video_collision", "video_distance_m", "video_crash_type", "match", "source",
                 "path"]


def cmd_videos(args):
    results = Path(args.results_dir)
    split_dir, vid_dir = results / args.split, results / "videos"
    manifest = read_json(split_dir / "manifest.json")
    if manifest is None or not (split_dir / "episodes.csv").exists():
        _log(f"run evaluate --split {args.split} first")
        return 1
    picks = select_video_episodes(read_episodes(split_dir / "episodes.csv"))
    if picks.empty:
        _log("no DQN-main or rule-based episodes to record")
        return 1
    index_path = vid_dir / "index.csv"
    old = pd.read_csv(index_path, keep_default_na=False, na_values=[""],
                      float_precision="round_trip") \
        if index_path.exists() else pd.DataFrame(columns=INDEX_COLUMNS)
    jobs, rows = [], []
    for p in picks.to_dict("records"):
        if p["policy"] == "dqn":
            label = f"{p['experiment']}_seed{p['train_seed']}"
            ck = manifest["checkpoints"][label]
            if not Path(ck["path"]).exists() or sha256_file(ck["path"]) != ck["sha256"]:
                _log(f"{ck['path']} changed since evaluate; re-run evaluate --split {args.split}")
                return 1
            spec = {"kind": "dqn", "checkpoint": ck["path"]}
            source, name = ck["sha256"][:16], f"dqn_{label}"
            title = f"DQN {p['experiment']} seed {p['train_seed']} | {p['density']}"
        else:
            spec = {"kind": "rule", "params": manifest["rule_params"]}
            source = json.dumps(manifest["rule_params"], sort_keys=True)
            name, title = "rule_based", f"Rule-based | {p['density']}"
        path = vid_dir / f"{args.split}_{name}_{p['density']}_{p['kind']}{p['rank']}_{p['scenario_seed']}.mp4"
        row = dict(p, split=args.split, source=source, path=str(path))
        prev = old[old["path"] == str(path)] if len(old) else old
        if (not args.force and path.exists() and len(prev)
                and str(prev.iloc[0]["source"]) == source
                and str(prev.iloc[0]["match"]).lower() == "true"):
            row.update({k: prev.iloc[0][k] for k in ("video_collision", "video_distance_m",
                                                      "video_crash_type", "match")})
            rows.append(row)
            continue
        jobs.append(dict(spec, row=row, density=p["density"], scenario_seed=p["scenario_seed"],
                         path=str(path), title=title))
    _log(f"videos: {len(picks)} selected, {len(jobs)} to record")
    failed = 0
    for job, res, err in run_jobs(video_job, jobs, args.jobs):
        row = job["row"]
        if err:
            failed += 1
            _log(f"FAILED {row['path']}: {err.strip().splitlines()[-1]}")
            continue
        row.update(res)
        row["match"] = bool(res["video_collision"] == row["collision"]
                            and abs(res["video_distance_m"] - row["distance_m"]) <= 1e-6
                            and res["video_crash_type"] == row["crash_type"])
        rows.append(row)
        _log(f"{Path(row['path']).name}: collision {row['collision']} "
             f"distance {row['distance_m']:.1f} m crash_type {row['crash_type'] or '-'} "
             f"{'matches log' if row['match'] else 'MISMATCH with logged episode'}")
    keep = old[old["split"].astype(str) != args.split] if len(old) else old
    rows.sort(key=lambda r: (r["policy"] != "dqn", VIDEO_DENSITIES.index(r["density"]),
                             r["kind"] != "success", r["rank"]))
    index = pd.concat([keep, pd.DataFrame(rows, columns=INDEX_COLUMNS)], ignore_index=True)
    evaluate.write_csv_atomic(index[INDEX_COLUMNS], index_path)
    mismatches = sum(1 for r in rows if str(r.get("match")).lower() != "true")
    _log(f"wrote {index_path} ({len(rows)} videos for {args.split}, {mismatches} mismatches)")
    return 1 if failed or mismatches else 0


# ---- CLI ------------------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(prog="python3 -m hdqn.experiment", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, split=False, jobs=True):
        sp.add_argument("--runs-dir", default="runs")
        sp.add_argument("--results-dir", default="results")
        if jobs:
            sp.add_argument("--jobs", type=int, default=1, help="parallel processes")
        if split:
            sp.add_argument("--split", choices=["development", "test"], required=True)

    for name in ("train", "pilot"):
        sp = sub.add_parser(name, help="train DQN runs" if name == "train"
                            else "train with --tag required (pilot variants)")
        common(sp)
        sp.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS))
        sp.add_argument("--seeds", nargs="+", type=int, default=list(TRAIN_SEEDS))
        sp.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="DQNConfig overrides, e.g. total_steps=20000 hidden=64,64")
        sp.add_argument("--tag", required=name == "pilot",
                        help="write to runs_dir/<tag>/seed<k> instead of runs_dir/<experiment>/")
        sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("tune-rule", help="grid-search rule-based thresholds on validation seeds")
    common(sp)
    sp.add_argument("--episodes", type=int, default=50)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_tune_rule)

    sp = sub.add_parser("evaluate", help="evaluate baselines and completed runs at every density")
    common(sp, split=True)
    sp.add_argument("--episodes", type=int, default=100)
    sp.add_argument("--experiments", nargs="+",
                    help="run folders under runs_dir (default: main pen0 pen3 pen10)")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("aggregate", help="per-run, across-seed and crash-type tables")
    common(sp, split=True, jobs=False)
    sp.set_defaults(func=cmd_aggregate)

    sp = sub.add_parser("figures", help="plots.make_all")
    common(sp, split=True, jobs=False)
    sp.set_defaults(func=cmd_figures)

    sp = sub.add_parser("videos", help="record selected successes and failures")
    common(sp, split=True)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_videos)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except UsageError as e:
        _log(f"error: {e}")
        return 2


if __name__ == "__main__":
    # Re-import under the package name so worker functions pickle as hdqn.experiment.*.
    from hdqn.experiment import main as _main
    sys.exit(_main())
