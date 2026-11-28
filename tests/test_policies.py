import numpy as np
import pandas as pd
import pytest

from hdqn import envs
from hdqn.policies import RandomPolicy, RuleBasedPolicy, RuleParams, tune_rule_based


def make_obs(ego_speed, others=()):
    """others: (dx, dy, dvx) in SI units; returns the normalised flat observation."""
    o = np.zeros((5, 5))
    o[0] = [1, 0, 4.0, ego_speed / envs.V_RANGE, 0]
    for i, (dx, dy, dvx) in enumerate(others, start=1):
        o[i] = [1, dx / envs.X_RANGE, dy / envs.Y_RANGE, dvx / envs.V_RANGE, 0]
    return o.reshape(-1).astype(np.float32)


def test_random_reproducible_and_covers():
    p, q = RandomPolicy(3), RandomPolicy(3)
    obs = np.zeros(25, np.float32)
    p.reset(11); a = [p.act(obs) for _ in range(200)]
    q.reset(5); q.reset(11); b = [q.act(obs) for _ in range(200)]
    assert a == b
    assert set(a) == set(range(5))
    q.reset(12)
    assert [q.act(obs) for _ in range(200)] != a
    assert p.name == "random"


def test_rule_actions():
    pol = RuleBasedPolicy()
    assert pol.name == "rule_based"
    assert pol.act(make_obs(25)) == 3                                  # empty road
    assert pol.act(make_obs(25, [(12, 0, -5)])) == 4                   # close leader
    assert pol.act(make_obs(25, [(40, 0.5, -10)])) == 4                # ttc 3.5 s
    assert pol.act(make_obs(25, [(50, 0, 0)])) == 1                    # gap 45: between 30 and 75
    assert pol.act(make_obs(25, [(120, 0, 0)])) == 3                   # far leader
    assert pol.act(make_obs(25, [(8, 4, -5), (9, -4, -5), (-6, 0, 3)])) == 3  # others ignored


def test_rule_never_changes_lane():
    pol = RuleBasedPolicy()
    rng = np.random.default_rng(0)
    for _ in range(2000):
        assert pol.act(rng.uniform(-1, 1, 25).astype(np.float32)) in (1, 3, 4)


def test_tune_stub_picks_best():
    target = dict(min_gap_m=10.0, min_headway_s=1.2, max_headway_s=2.0, ttc_s=5.0)

    def run_fn(policy, seeds):
        p = policy.params
        hit = all(getattr(p, k) == v for k, v in target.items())
        n = len(seeds)
        return pd.DataFrame({"return": [1.0 if hit else 0.5] * n, "collision": [0] * n,
                             "distance_m": [1.0] * n, "avg_speed_mps": [1.0] * n})
    best, table = tune_rule_based(4, run_fn=run_fn)
    assert best == RuleParams(**target)
    assert len(table) <= 30


def test_tune_tiebreak_collision():
    def run_fn(policy, seeds):
        n = len(seeds)
        c = 0 if policy.params.ttc_s == 5.0 else 1
        return pd.DataFrame({"return": [1.0] * n, "collision": [c] * n,
                             "distance_m": [1.0] * n, "avg_speed_mps": [1.0] * n})
    best, _ = tune_rule_based(2, run_fn=run_fn)
    assert best.ttc_s == 5.0


@pytest.mark.parametrize("pol", [RandomPolicy(0), RuleBasedPolicy()])
def test_real_rollout(pol):
    env = envs.make_env("moderate")
    for s in envs.seeds("development", 3):
        obs, _ = env.reset(seed=s)
        pol.reset(s)
        for _ in range(35):
            obs, r, term, trunc, _ = env.step(pol.act(obs))
            if term or trunc:
                break
        assert term or trunc
    env.close()
