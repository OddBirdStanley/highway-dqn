import math

import numpy as np
import pandas as pd
import pytest
import torch
from highway_env.vehicle.kinematics import Vehicle

from hdqn import diagnostics, dqn, envs, evaluate


def make_policy():
    torch.manual_seed(12)
    policy = dqn.DQNPolicy(dqn.QNetwork().eval())
    policy.checkpoint = {"env_config": envs.env_config()}
    return policy


def test_following_metrics_and_nonclosing_leader():
    assert diagnostics.following_metrics(25, 20, 5) == (0.8, 4.0)
    assert diagnostics.following_metrics(25, -1, 5) == (-0.04, 0.0)
    assert math.isinf(diagnostics.following_metrics(25, 20, -5)[1])
    assert math.isinf(diagnostics.following_metrics(0, 20, 0)[0])


def test_slot_matching_distinguishes_hidden_leader():
    env = envs.make_env("dense")
    try:
        env.reset(seed=5)
        base, ego = env.unwrapped, env.unwrapped.vehicle
        ego.position[:] = [100, 4]
        ego.lane_index = ego.target_lane_index = ("0", "1", 1)
        # The current-lane leader is farther away than all four observed neighbours.
        others = [Vehicle(base.road, [100 + dx, 0], speed=22) for dx in [8, 12, 16, 20]]
        leader = Vehicle(base.road, [140, 4], speed=20)
        base.road.vehicles = [ego, *others, leader]
        obs = env.observation(base.observation_type.observe())
        slots = diagnostics.observed_slots(obs, base)
        assert set(slots) == {1, 2, 3, 4}
        trace = diagnostics.DecisionTrace(make_policy())
        trace.on_decision(obs, 4, base)
        row = trace.rows[0]
        assert row["leader_index"] == 5 and row["leader_observed"] is False
        assert row["leader_gap_m"] == pytest.approx(35)
        assert row["leader_closing_mps"] == pytest.approx(ego.velocity[0] - 20)
        assert np.array_equal([row[f"obs_{i}"] for i in range(envs.OBS_SIZE)], obs)
    finally:
        env.close()


def test_tracing_preserves_rollout_and_logs_decision_time():
    env = envs.make_env("dense")
    policy = make_policy()
    try:
        plain, post = evaluate.run_episode(env, policy, 1_000_100_000, log_steps=True)
        traced, steps = diagnostics.trace_episode(env, policy, 1_000_100_000)
        assert traced == plain
        assert "step" not in vars(env) and "step" not in vars(env.unwrapped.road)
        assert len(steps) == plain["steps"]
        assert steps["action"].tolist() == [r["action"] for r in post]
        assert steps["decision_t_s"].tolist() == list(range(plain["steps"]))
        assert steps["speed_before_mps"].iloc[1:].tolist() == [r["speed"] for r in post[:-1]]
        assert steps["reward"].sum() == pytest.approx(plain["return"])
        assert (steps["seconds_to_episode_end"] >= 1).all()
        for _, row in steps.iterrows():
            assert row["action"] == np.argmax([row[f"q_{i}"] for i in range(5)])
    finally:
        env.close()


def test_crash_observer_runs_at_first_collision_frame():
    # Reuse the existing fake simulation to include post-collision drift.
    from test_evaluate import FakeEnv, Scripted, _crash_with

    env = FakeEnv([dict(dx=10, speed=0, lane=1, reward=0, crash_frame=2)],
                  crash=_crash_with({"dx": 5, "lane": 1}))
    frames = []
    row, _ = evaluate.run_episode(env, Scripted([4]), 1,
                                 on_crash=lambda base: frames.append(float(base.vehicle.position[0])))
    assert frames == [100.0]
    assert env.vehicle.position[0] == 110.0
    assert row["crash_type"] == "rear_end"


def test_trace_failure_restores_wrappers(monkeypatch):
    env = envs.make_env()
    def fail(*args):
        raise RuntimeError("diagnostic failure")
    monkeypatch.setattr(diagnostics, "observed_slots", fail)
    try:
        with pytest.raises(RuntimeError, match="diagnostic failure"):
            diagnostics.trace_episode(env, make_policy(), 4)
        assert "step" not in vars(env) and "step" not in vars(env.unwrapped.road)
    finally:
        env.close()


def test_cli_writes_separate_outputs(tmp_path, monkeypatch):
    path = tmp_path / "runs/main/seed0/best.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"test-checkpoint")
    monkeypatch.setattr(dqn, "load_policy", lambda path: make_policy())
    out = tmp_path / "diagnostics"
    args = ["--runs-dir", str(tmp_path / "runs"), "--out", str(out),
            "--train-seeds", "0", "--episodes", "2"]
    assert diagnostics.main(args) == 0
    episodes = pd.read_csv(out / "episodes.csv")
    steps = pd.read_csv(out / "decisions.csv.gz")
    summary = pd.read_csv(out / "failure_summary.csv")
    assert episodes["scenario_seed"].tolist() == envs.seeds("development", 2)
    assert len(steps) == episodes["steps"].sum()
    assert len(summary) == 2 and (out / "manifest.json").exists()
    with pytest.raises(SystemExit):
        diagnostics.main(args)  # existing outputs are never silently overwritten
