import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest
import torch

from hdqn import dqn, envs, evaluate
from hdqn.validation import ParallelValidation
from test_dqn import FAKE, stub_validate
from tools import speed_range


LOWER = (15., 20., 25., 30.)


@pytest.mark.parametrize("speeds", [[], [20], [25, 20], [15, 20, 30], [0, float('nan')], [-5, 0]])
def test_bad_speed_grids_rejected(speeds):
    with pytest.raises(ValueError, match="target_speeds"):
        dqn.DQNConfig(target_speeds=speeds)


def test_speed_option_changes_only_action_grid():
    baseline = envs.env_config()
    lower = envs.env_config(target_speeds=LOWER)
    assert lower["action"].pop("target_speeds") == list(LOWER)
    assert lower == baseline
    assert "target_speeds" not in envs.BASE_CONFIG["action"]
    assert dqn.DQNConfig(target_speeds=list(LOWER)).target_speeds == LOWER


def test_same_scenario_initial_state_and_five_actions():
    control, lower = envs.make_env(), envs.make_env(target_speeds=LOWER)
    try:
        a, _ = control.reset(seed=123)
        b, _ = lower.reset(seed=123)
        np.testing.assert_array_equal(a, b)
        assert control.action_space.n == lower.action_space.n == 5
        for base, minimum in [(control.unwrapped, 20), (lower.unwrapped, 15)]:
            base.vehicle.speed = 20
            base.vehicle.target_speed = 20
            base.action_type.act(4)
            assert base.vehicle.target_speed == minimum
    finally:
        control.close()
        lower.close()


def test_legacy_identity_means_default_controls():
    original = dqn._run_identity(FAKE, 0, -1)
    del original["dqn"]["target_speeds"]
    assert dqn.normalize_run_identity(original)["dqn"]["target_speeds"] is None
    assert dqn.normalize_run_identity(original) == dqn._run_identity(FAKE, 0, -1)


def test_checkpoint_controls_follow_policy_during_evaluation(tmp_path, monkeypatch):
    cfg = replace(FAKE, total_steps=80, learning_starts=64, val_every=80, target_speeds=LOWER)
    best = dqn.train(cfg, 0, -1, tmp_path / "lower", validate_fn=stub_validate)
    policy = dqn.load_policy(best)
    assert policy.target_speeds == LOWER
    assert policy.checkpoint["env_config"]["action"]["target_speeds"] == list(LOWER)
    make = envs.make_env
    calls = []
    def observed(*args, **kwargs):
        calls.append(kwargs)
        return make(*args, **kwargs)
    monkeypatch.setattr(envs, "make_env", observed)
    evaluate.run_episodes(policy, [1000100000])
    assert calls == [{"target_speeds": LOWER}]


def test_parallel_validation_preserves_training_weights_and_metrics(tmp_path):
    cfg = replace(FAKE, total_steps=80, learning_starts=64, val_every=40,
                  val_episodes=2, validation_density="all", target_speeds=LOWER)
    a, b = tmp_path / "serial", tmp_path / "parallel"
    dqn.train(cfg, 0, -1, a)
    dqn.train(cfg, 0, -1, b, validation_workers=2)
    for name in ["train_episodes.csv", "losses.csv", "validation_by_density.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(a/name), pd.read_csv(b/name), check_exact=True)
    for name in ["best.pt", "last.pt"]:
        x, y = (torch.load(root/name, weights_only=True) for root in [a, b])
        assert x["step"] == y["step"] and x["validation"] == y["validation"]
        assert all(torch.equal(x["state_dict"][k], y["state_dict"][k]) for k in x["state_dict"])
    assert json.loads((b/"complete.json").read_text())["execution"]["validation_workers"] == 2


def test_validation_worker_count_rejected_before_run(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        dqn.train(FAKE, 0, -1, tmp_path, validation_workers=0)
    with pytest.raises(ValueError, match="standard evaluator"):
        dqn.train(FAKE, 0, -1, tmp_path, validate_fn=stub_validate, validation_workers=2)


def test_experiment_plan_changes_only_controls_and_rejects_mismatch(tmp_path):
    original = replace(FAKE, train_density="mixed", validation_density="all")
    root = tmp_path / "reference/seed0"
    root.mkdir(parents=True)
    raw = dict(dqn._run_identity(original, 0, -1), versions=dqn.library_versions())
    (root/"config.json").write_text(json.dumps(raw))
    (root/"complete.json").write_text("{}")
    (root/"best.pt").write_bytes(b"checkpoint")
    jobs = speed_range.training_jobs(root.parent, tmp_path/"runs", [0], workers=3)
    assert len(jobs) == 1 and jobs[0]["validation_workers"] == 3
    expected = asdict(original)
    expected["target_speeds"] = LOWER
    assert jobs[0]["overrides"] == expected
    raw["collision_reward"] = -3
    (root/"config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="expected mixed"):
        speed_range.training_jobs(root.parent, tmp_path/"runs", [0], workers=3)
