import numpy as np
import pandas as pd

from hdqn import plots


def _runs(root, exps=("main", "pen0", "pen3", "pen10"), seeds=(0, 1, 2)):
    rng = np.random.default_rng(0)
    for e in exps:
        for s in seeds:
            d = root / e / f"seed{s}"
            d.mkdir(parents=True)
            n = 300
            pd.DataFrame({"step": np.cumsum(rng.integers(5, 30, n)), "episode": range(n),
                          "return": rng.random(n), "length": 30, "collision": rng.integers(0, 2, n),
                          "epsilon": 0.5}).to_csv(d / "train_episodes.csv", index=False)
            v = np.arange(0, 5000, 500)
            pd.DataFrame({"step": v, "return": rng.random(len(v)) * 20, "collision": rng.random(len(v)),
                          "distance_m": 500, "avg_speed_mps": 25, "completion": 0.5,
                          "elapsed_s": 1.0}).to_csv(d / "validation.csv", index=False)
            pd.DataFrame({"step": v, "loss": rng.random(len(v)), "epsilon": 0.1}).to_csv(d / "losses.csv", index=False)


def _episodes(path, n=20):
    rng = np.random.default_rng(1)
    rows = []
    combos = [("random", "baseline", -1), ("rule_based", "baseline", -1)] + \
             [("dqn", e, s) for e in ("main", "pen0", "pen3", "pen10") for s in (0, 1, 2)]
    for pol, exp, ts in combos:
        for dens in plots.DENSITIES:
            for i in range(n):
                c = int(rng.random() < 0.3)
                a = rng.multinomial(30, [0.2] * 5)
                rows.append({"scenario_seed": i, "episode": i, "density": dens, "collision": c, "completion": 1 - c,
                             "steps": 30, "duration_s": 30, "distance_m": rng.normal(600, 50),
                             "avg_speed_mps": rng.normal(22, 2), "mean_speed_mps": 22, "lane_changes": 2,
                             "lane_changes_per_min": rng.random() * 8, "lane_change_requests": 3,
                             "return": rng.random() * 20, **{f"a{k}": a[k] for k in range(5)},
                             "crash_type": rng.choice(plots.CRASH_TYPES) if c else "",
                             "policy": pol, "experiment": exp, "train_seed": ts, "split": "test"})
    path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_make_all_full(tmp_path):
    _runs(tmp_path / "runs")
    _episodes(tmp_path / "results" / "test" / "episodes.csv")
    paths = plots.make_all(tmp_path / "runs", tmp_path / "results", "test")
    names = {p.name for p in paths}
    for stem in ["learning_curves", "test_main_comparison", "test_penalty", "test_actions_moderate",
                 "test_crash_types"]:
        assert f"{stem}.png" in names and f"{stem}.pdf" in names
    assert all(p.stat().st_size > 1000 for p in paths)


def test_make_all_missing_inputs(tmp_path):
    assert plots.make_all(tmp_path / "nope", tmp_path / "res", "test") == []
    _runs(tmp_path / "runs", exps=("main",), seeds=(0,))
    (tmp_path / "runs" / "main" / "seed0" / "losses.csv").unlink()
    paths = plots.make_all(tmp_path / "runs", tmp_path / "res", "test")
    assert [p.name for p in paths] == ["learning_curves.png", "learning_curves.pdf"]


def test_partial_episodes(tmp_path):
    _episodes(tmp_path / "results" / "test" / "episodes.csv")
    f = tmp_path / "results" / "test" / "episodes.csv"
    df = pd.read_csv(f)
    df[df.policy != "random"].to_csv(f, index=False)
    paths = plots.make_all(tmp_path / "runs", tmp_path / "results", "test")
    assert any(p.name == "test_main_comparison.png" for p in paths)
