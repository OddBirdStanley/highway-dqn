import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hdqn import dqn, envs, evaluate, experiment
from hdqn.dqn import DQNConfig


# ---- --set parsing ----------------------------------------------------------------------------

def test_parse_overrides_dqnconfig():
    o = experiment.parse_overrides(["total_steps=400", "lr=1e-3", "hidden=64,64", "gamma=0.99",
                                    "learning_starts=2e2", "device=cpu", "val_episodes=1_000"])
    assert o == {"total_steps": 400, "lr": 0.001, "hidden": (64, 64), "gamma": 0.99,
                 "learning_starts": 200, "device": "cpu", "val_episodes": 1000}
    assert type(o["total_steps"]) is int and type(o["learning_starts"]) is int
    assert experiment.parse_overrides(["hidden=32"])["hidden"] == (32,)
    assert experiment.parse_overrides(["hidden=(16, 8)"])["hidden"] == (16, 8)
    assert experiment.parse_overrides(["lr=1"])["lr"] == 1.0 and \
        type(experiment.parse_overrides(["lr=1"])["lr"]) is float
    DQNConfig(**experiment.parse_overrides(["total_steps=400", "learning_starts=64"]))
    for bad in ["nope=1", "total_steps", "total_steps=", "lr=abc", "total_steps=1.5", "hidden=x"]:
        with pytest.raises(ValueError):
            experiment.parse_overrides([bad])


def test_parse_overrides_other_types():
    @dataclass(frozen=True)
    class C:
        flag: bool = False
        name: str = "a"
        sizes: tuple = field(default=(1,))
        anything: object = None
    o = experiment.parse_overrides(["flag=true", "name=1e3", "sizes=[2, 3]", "anything=5"], C)
    assert o == {"flag": True, "name": "1e3", "sizes": (2, 3), "anything": 5}


def test_cli_set_accumulates():
    args = experiment.build_parser().parse_args(
        ["train", "--set", "a=1", "b=2", "--set", "c=3", "--seeds", "0"])
    assert args.set == ["a=1", "b=2", "c=3"] and args.seeds == [0]


def test_train_jobs_paths(tmp_path):
    jobs = experiment.train_jobs(["main", "pen10"], [0, 1, 1], tmp_path, {"lr": 0.1})
    assert [(j["experiment"], j["seed"], j["collision_reward"]) for j in jobs] == [
        ("main", 0, -1.0), ("main", 1, -1.0), ("pen10", 0, -10.0), ("pen10", 1, -10.0)]
    assert jobs[2]["run_dir"] == str(tmp_path / "pen10" / "seed0")
    tagged = experiment.train_jobs(["pen3"], [2], tmp_path, {}, tag="pilot_lr")
    assert tagged[0]["run_dir"] == str(tmp_path / "pilot_lr" / "seed2")
    assert tagged[0]["collision_reward"] == -3.0
    with pytest.raises(ValueError):
        experiment.train_jobs(["main", "pen0"], [0], tmp_path, {}, tag="x")
    with pytest.raises(ValueError):
        experiment.train_jobs(["bogus"], [0], tmp_path, {})


# ---- train wiring (fake dqn.train, in-process) ------------------------------------------------

def fake_train(calls):
    def train(cfg, seed, collision_reward, out_dir, validate_fn=None):
        out_dir = Path(out_dir)
        ident = {"total_steps": cfg.total_steps, "seed": seed, "cr": collision_reward}
        if (out_dir / "complete.json").exists():
            if json.loads((out_dir / "config.json").read_text()) == ident:
                print("reusing")
                return out_dir / "best.pt"
            raise FileExistsError("different config")
        if out_dir.exists() and any(out_dir.iterdir()):
            raise AssertionError("experiment must hand over an empty or absent run dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(ident))
        calls.append((cfg.total_steps, seed, collision_reward, out_dir.name))
        print(f"training seed {seed}")
        (out_dir / "best.pt").write_bytes(b"x")
        (out_dir / "complete.json").write_text("{}")
        return out_dir / "best.pt"
    return train


def test_train_command_wiring(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(dqn, "train", fake_train(calls))
    runs = tmp_path / "runs"
    stale = runs / "pen0" / "seed1"
    stale.mkdir(parents=True)
    (stale / "losses.csv").write_text("partial")  # interrupted earlier run
    argv = ["train", "--experiments", "main", "pen0", "--seeds", "0", "1", "--runs-dir", str(runs),
            "--set", "total_steps=400", "learning_starts=64"]
    assert experiment.main(argv) == 0
    assert sorted(calls) == [(400, 0, -1.0, "seed0"), (400, 0, 0.0, "seed0"),
                             (400, 1, -1.0, "seed1"), (400, 1, 0.0, "seed1")]
    log = (runs / "main" / "seed0" / "train.log").read_text()
    assert "train experiment=main seed=0 collision_reward=-1" in log and "training seed 0" in log
    assert "moved incomplete run aside" in (runs / "pen0" / "seed1" / "train.log").read_text()
    assert len(list((runs / "pen0").glob("seed1_interrupted_*"))) == 1

    # Same inputs: reused. Different config: old run moved aside and retrained.
    calls.clear()
    assert experiment.main(argv) == 0 and calls == []
    assert experiment.main(argv[:-2] + ["total_steps=500", "learning_starts=64"]) == 0
    assert len(calls) == 4
    assert len(list((runs / "main").glob("seed0_superseded_*"))) == 1

    # Pilot tag.
    assert experiment.main(["pilot", "--tag", "p1", "--seeds", "3", "--runs-dir", str(runs)]) == 0
    assert (runs / "p1" / "seed3" / "complete.json").exists()
    assert experiment.main(argv + ["bogus=1"]) == 2


def test_train_failure_is_logged(tmp_path, monkeypatch):
    def broken(cfg, seed, collision_reward, out_dir, validate_fn=None):
        print("about to fail")
        raise RuntimeError("boom")
    monkeypatch.setattr(dqn, "train", broken)
    runs = tmp_path / "runs"
    assert experiment.main(["train", "--experiments", "main", "--seeds", "0",
                            "--runs-dir", str(runs)]) == 1
    log = (runs / "main" / "seed0" / "train.log").read_text()
    assert "about to fail" in log and "RuntimeError: boom" in log


# ---- aggregate --------------------------------------------------------------------------------

def synthetic_episodes():
    rng = np.random.default_rng(0)
    rows = []

    def add(policy, exp, ts, dens, n, coll_p, ret_mu):
        for i in range(n):
            c = int(rng.random() < coll_p)
            rows.append({"policy": policy, "experiment": exp, "train_seed": ts, "split": "test",
                         "scenario_seed": envs.TEST_SEED0 + i, "episode": i, "density": dens,
                         "density_value": envs.DENSITIES[dens], "collision": c, "completion": 1 - c,
                         "steps": 30 - 10 * c, "duration_s": 30.0 - 10 * c,
                         "distance_m": 700.0 + rng.normal(0, 20), "avg_speed_mps": 24.0,
                         "mean_speed_mps": 24.0, "lane_changes": 2, "lane_changes_per_min": 4.0,
                         "lane_change_requests": 3, "return": ret_mu + rng.normal(0, 1),
                         "a0": 1, "a1": 20, "a2": 2, "a3": 5, "a4": 2,
                         "crash_type": ["rear_end", "side"][i % 2] if c else ""})
    for dens in envs.DENSITIES:
        add("random", "baseline", -1, dens, 40, 0.8, 5.0)
        add("rule_based", "baseline", -1, dens, 40, 0.1, 20.0)
        for ts, mu in [(0, 21.0), (1, 23.0), (2, 25.0)]:
            add("dqn", "main", ts, dens, 10, 0.2, mu)
        for ts in (0, 1):
            add("dqn", "pen10", ts, dens, 10, 0.0, 18.0)
    return pd.DataFrame(rows)


def test_aggregate_tables():
    ep = synthetic_episodes()
    res = experiment.aggregate(ep, n_boot=2000)
    per_run = res["per_run"]
    assert len(per_run) == 3 * (2 + 3 + 2)
    assert per_run["policy"].iloc[0] == "random" and per_run["episodes"].max() == 40

    s = res["summary"]
    row = s[(s.policy == "dqn") & (s.experiment == "main") & (s.density == "moderate")
            & (s.metric == "return")].iloc[0]
    seed_means = ep[(ep.policy == "dqn") & (ep.experiment == "main") & (ep.density == "moderate")] \
        .groupby("train_seed")["return"].mean().to_numpy()
    half = stats.t.ppf(0.975, 2) * seed_means.std(ddof=1) / np.sqrt(3)
    assert row["mean"] == pytest.approx(seed_means.mean())
    assert row["std"] == pytest.approx(seed_means.std(ddof=1))
    assert (row["ci_low"], row["ci_high"]) == pytest.approx((seed_means.mean() - half,
                                                             seed_means.mean() + half))
    assert row["n"] == 3 and row["ci_method"] == "t95_train_seeds" and row["episodes"] == 30

    b = s[(s.policy == "rule_based") & (s.density == "dense")].set_index("metric")
    assert b.loc["return", "ci_low"] < b.loc["return", "mean"] < b.loc["return", "ci_high"]
    assert b.loc["avg_speed_mps", "ci_low"] == b.loc["avg_speed_mps", "ci_high"] == 24.0
    assert b.loc["return", "n"] == 40 and b.loc["return", "ci_method"] == "bootstrap95_episodes"
    again = experiment.aggregate(ep, n_boot=2000)["summary"]
    pd.testing.assert_frame_equal(s, again)  # fixed bootstrap seed

    c = res["crash_types"]
    r = c[(c.policy == "random") & (c.density == "light")].iloc[0]
    sub = ep[(ep.policy == "random") & (ep.density == "light")]
    assert r["collisions"] == sub["collision"].sum() == r["rear_end"] + r["side"]
    assert r["rear_end"] == (sub["crash_type"] == "rear_end").sum() and r["unknown"] == 0
    assert c[(c.policy == "dqn") & (c.experiment == "main")]["train_seeds"].eq(3).all()

    md = res["tables_md"]
    assert "## Main comparison" in md and "## Collision-penalty experiment" in md
    assert "Rule-based" in md and "DQN main (collision reward -1; 3 seeds)" in md
    assert "DQN pen10 (collision reward -10; 2 seeds)" in md
    coll = s[(s.policy == "dqn") & (s.experiment == "main") & (s.density == "light")
             & (s.metric == "collision")].iloc[0]
    assert (f"{coll['mean'] * 100:.1f} ± {coll['std'] * 100:.1f} "
            f"({coll['seed_min'] * 100:.1f}–{coll['seed_max'] * 100:.1f})") in md
    for label, _, _ in experiment.TABLE_METRICS.values():
        assert md.count(f"### {label}") == 2


def test_aggregate_single_seed_and_missing_groups():
    ep = synthetic_episodes()
    ep = ep[(ep.policy != "rule_based") & ~((ep.policy == "dqn") & (ep.train_seed > 0))]
    res = experiment.aggregate(ep, n_boot=200)
    row = res["summary"].query("policy == 'dqn' and experiment == 'main' and metric == 'return'")
    assert row["n"].eq(1).all() and row["ci_low"].isna().all()
    assert "(n=1)" in res["tables_md"]


# ---- video selection --------------------------------------------------------------------------

def test_median_seed():
    assert experiment.median_seed({0: 1.0, 1: 3.0, 2: 2.0}) == 2
    assert experiment.median_seed({0: 5.0, 1: 5.0, 2: 5.0}) == 1
    assert experiment.median_seed({4: 1.0}) == 4


def test_select_video_episodes():
    ep = synthetic_episodes()
    picks = experiment.select_video_episodes(ep)
    assert set(picks["policy"]) == {"dqn", "rule_based"}
    assert set(picks[picks.policy == "dqn"]["train_seed"]) == {1}  # moderate return 21 < 23 < 25
    assert set(picks["density"]) == {"moderate", "dense"}
    for (pol, dens), g in picks.groupby(["policy", "density"]):
        src = ep[(ep.policy == pol) & (ep.density == dens)
                 & (ep.train_seed == g["train_seed"].iloc[0])].sort_values("episode")
        ok = g[g.kind == "success"]
        assert ok["episode"].tolist() == src[src.collision == 0]["episode"].head(1).tolist()
        bad = g[g.kind == "failure"]
        assert bad["episode"].tolist() == src[src.collision == 1]["episode"].head(2).tolist()
        assert (bad["crash_type"] != "").all()


# ---- evaluate wiring (stub policies and rollouts) ---------------------------------------------

def _write_config(run_dir, seed, collision_reward, **dqn_overrides):
    ident = dqn._run_identity(DQNConfig(**dqn_overrides), seed, collision_reward)
    (run_dir / "config.json").write_text(json.dumps(ident))


def _stub_runs(runs, results):
    for d in ["main/seed0", "main/seed1", "main/seed0_interrupted_123", "pen3/seed2"]:
        (runs / d).mkdir(parents=True)
        _write_config(runs / d, int(d[-1]), experiment.EXPERIMENTS[d.split("/")[0]])
    for d in ["main/seed0", "main/seed0_interrupted_123", "pen3/seed2"]:
        (runs / d / "best.pt").write_bytes(d.encode())
        (runs / d / "complete.json").write_text("{}")
    (runs / "main" / "seed1" / "best.pt").write_bytes(b"incomplete")
    results.mkdir(parents=True)
    (results / "rule_params.json").write_text(json.dumps({"min_gap_m": 8.0}))


def test_evaluate_wiring(tmp_path, monkeypatch):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _stub_runs(runs, results)
    calls = []

    class Stub:
        def __init__(self, spec):
            self.name = spec["kind"]

    def fake_run_episodes(policy, seeds, density="moderate", collision_reward=-1.0, log_path=None):
        calls.append((policy.name, density, collision_reward))
        rows = [{"episode": i, "scenario_seed": s, "density": density,
                 "density_value": envs.DENSITIES[density],
                 **{m: 0 for m in evaluate.METRICS}, "crash_type": ""} for i, s in enumerate(seeds)]
        pd.DataFrame({"scenario_seed": seeds}).to_csv(log_path, index=False, compression="gzip")
        return pd.DataFrame(rows)[evaluate.EPISODE_COLUMNS]

    monkeypatch.setattr(experiment, "make_policy", Stub)
    monkeypatch.setattr(evaluate, "run_episodes", fake_run_episodes)
    argv = ["evaluate", "--split", "development", "--episodes", "2", "--runs-dir", str(runs),
            "--results-dir", str(results), "--experiments", "main", "pen3", "pen10"]
    assert experiment.main(argv) == 0
    assert len(calls) == 4 * 3 and {c[2] for c in calls} == {-1.0}  # common reward only

    out = results / "development"
    ep = pd.read_csv(out / "episodes.csv", keep_default_na=False)
    assert list(ep.columns) == evaluate.IDENTITY_COLUMNS + evaluate.EPISODE_COLUMNS
    assert len(ep) == 4 * 3 * 2 and (ep["split"] == "development").all()
    labels = set(zip(ep.policy, ep.experiment, ep.train_seed))
    assert labels == {("random", "baseline", -1), ("rule_based", "baseline", -1),
                      ("dqn", "main", 0), ("dqn", "pen3", 2)}
    assert set(ep["scenario_seed"]) == set(envs.seeds("development", 2))
    logs = sorted(p.name for p in (out / "logs").iterdir())
    assert "main_seed0_dense.csv.gz" in logs and "rule_based_light.csv.gz" in logs
    assert len(logs) == 12
    man = json.loads((out / "manifest.json").read_text())
    assert man["seeds"] == envs.seeds("development", 2) and man["collision_reward"] == -1.0
    assert man["rule_params"]["min_gap_m"] == 8.0
    assert set(man["checkpoints"]) == {"main_seed0", "pen3_seed2"}
    assert man["checkpoints"]["main_seed0"]["sha256"] == \
        experiment.sha256_file(runs / "main" / "seed0" / "best.pt")

    # Idempotent; only changed inputs are recomputed.
    calls.clear()
    assert experiment.main(argv) == 0 and calls == []
    (results / "rule_params.json").write_text(json.dumps({"min_gap_m": 9.0}))
    (runs / "pen3" / "seed2" / "best.pt").write_bytes(b"retrained")
    assert experiment.main(argv) == 0
    assert sorted(c[0] for c in calls) == ["dqn"] * 3 + ["rule"] * 3

    assert experiment.main(["aggregate", "--split", "development", "--results-dir", str(results)]) == 0
    for name in ["per_run.csv", "summary.csv", "crash_types.csv", "tables.md"]:
        assert (out / name).exists()


def test_evaluate_refuses_mislabelled_or_mixed_runs(tmp_path, monkeypatch):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _stub_runs(runs, results)
    monkeypatch.setattr(evaluate, "run_episodes", lambda *a, **k: pytest.fail("evaluated"))
    argv = ["evaluate", "--split", "development", "--episodes", "2", "--runs-dir", str(runs),
            "--results-dir", str(results), "--experiments", "main", "pen3"]
    pen3 = runs / "pen3" / "seed2"
    _write_config(pen3, 2, -1.0)  # pen3 folder holding a main-reward run
    assert experiment.main(argv) == 2
    _write_config(pen3, 2, -3.0, total_steps=2_000)  # unequal budget vs main
    assert experiment.main(argv) == 2
    _write_config(pen3, 2, -3.0, device="cuda")  # device does not matter
    experiment.check_run_configs(experiment.discover_runs(runs, ["main", "pen3"]))
    (runs / "tag" / "seed0").mkdir(parents=True)  # unknown folders: only seeds pooled
    _write_config(runs / "tag" / "seed0", 0, -1.0, gamma=0.8)
    (runs / "tag" / "seed0" / "best.pt").write_bytes(b"t")
    (runs / "tag" / "seed0" / "complete.json").write_text("{}")
    experiment.check_run_configs(experiment.discover_runs(runs, ["main", "tag"]))
    (runs / "tag" / "seed1").mkdir()
    for f in ["best.pt", "complete.json"]:
        (runs / "tag" / "seed1" / f).write_bytes(b"{}")
    _write_config(runs / "tag" / "seed1", 1, -1.0, gamma=0.9)
    with pytest.raises(experiment.UsageError):
        experiment.check_run_configs(experiment.discover_runs(runs, ["tag"]))


def test_videos_match_requires_crash_type(tmp_path, monkeypatch):
    from hdqn import video
    out = tmp_path / "results" / "development"
    out.mkdir(parents=True)
    ep = synthetic_episodes().query("policy == 'rule_based'").assign(split="development")
    ep.to_csv(out / "episodes.csv", index=False)
    experiment.write_json(out / "manifest.json", {"rule_params": {"min_gap_m": 8.0}})
    logged = {(r.density, r.scenario_seed): r for r in ep.itertuples()}
    wrong = {"rear_end": "side", "side": "rear_end", "": ""}
    state = {"wrong": True}

    def fake_record(policy, density, scenario_seed, path, title=None):
        r = logged[(density, scenario_seed)]
        ct = wrong[r.crash_type] if state["wrong"] else r.crash_type
        return {"collision": r.collision, "distance_m": r.distance_m, "crash_type": ct}
    monkeypatch.setattr(video, "record_episode", fake_record)
    monkeypatch.setattr(experiment, "make_policy", lambda spec: None)
    argv = ["videos", "--split", "development", "--results-dir", str(tmp_path / "results")]
    assert experiment.main(argv) == 1  # same collision and distance, other crash type
    state["wrong"] = False
    assert experiment.main(argv) == 0
    index = pd.read_csv(tmp_path / "results" / "videos" / "index.csv")
    assert index["match"].all() and (index["kind"] == "failure").any()


# ---- end to end with the real modules (tiny budget) --------------------------------------------

def test_end_to_end_tiny(tmp_path):
    runs, results = tmp_path / "runs", tmp_path / "results"
    assert experiment.main(["train", "--experiments", "main", "--seeds", "0", "--runs-dir", str(runs),
                            "--set", "total_steps=64", "learning_starts=64", "batch_size=32",
                            "val_every=64", "val_episodes=1"]) == 0
    assert (runs / "main" / "seed0" / "complete.json").exists()
    assert "val return" in (runs / "main" / "seed0" / "train.log").read_text()
    results.mkdir()
    (results / "rule_params.json").write_text("{}")
    assert experiment.main(["evaluate", "--split", "development", "--episodes", "1",
                            "--runs-dir", str(runs), "--results-dir", str(results)]) == 0
    ep = pd.read_csv(results / "development" / "episodes.csv", keep_default_na=False)
    assert len(ep) == 3 * 3
    assert experiment.main(["aggregate", "--split", "development", "--results-dir", str(results)]) == 0
    md = (results / "development" / "tables.md").read_text()
    assert "DQN main (collision reward -1; 1 seed)" in md
