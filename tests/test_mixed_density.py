import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from hdqn import dqn, envs, evaluate
from tools import mixed_density
from test_dqn import FAKE, FakeEnv, stub_validate


def fixed_validation(policy, seeds, density, collision_reward):
    return pd.DataFrame({metric: [1.0] * len(seeds) for metric in dqn.VALIDATION_COLUMNS})


def test_density_options_are_validated():
    dqn.DQNConfig(train_density="mixed", validation_density="all")
    for kwargs in [{"train_density": "all"}, {"validation_density": "mixed"}]:
        with pytest.raises(ValueError):
            dqn.DQNConfig(**kwargs)


def test_density_changes_only_at_episode_resets_and_uses_separate_rng(tmp_path, monkeypatch):
    env = FakeEnv()
    env.unwrapped.config = {}
    reset_densities = []
    original_reset = env.reset
    def reset(seed):
        reset_densities.append(env.unwrapped.config["vehicles_density"])
        return original_reset(seed)
    env.reset = reset
    monkeypatch.setattr(envs, "make_env", lambda *a, **k: env)
    cfg = replace(FAKE, train_density="mixed", validation_density="all")
    out = tmp_path / "run"
    dqn.train(cfg, 3, -1, out, validate_fn=fixed_validation)
    episodes = pd.read_csv(out / "train_episodes.csv")
    rng = np.random.default_rng(np.random.SeedSequence([3, 4]))
    names = list(envs.DENSITIES)
    expected = [names[int(rng.integers(3))] for _ in reset_densities]
    assert episodes["density"].tolist() == expected[:-1]
    assert reset_densities == [envs.DENSITIES[name] for name in expected]
    assert set(episodes["density"]) == set(envs.DENSITIES)
    resets = np.random.default_rng(np.random.SeedSequence([3, 2]))
    assert env.reset_seeds == [int(resets.integers(0, envs.TRAIN_SEED_HIGH)) for _ in reset_densities]
    done = json.loads((out / "complete.json").read_text())
    assert sum(done["train_steps_by_density"].values()) == cfg.total_steps
    checkpoint = torch.load(out / "best.pt", weights_only=True)
    assert set(checkpoint["train_env_configs"]) == set(envs.DENSITIES)


def test_checkpoint_selection_uses_macro_return_not_moderate_only(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_env", lambda *a: FakeEnv())
    calls = []
    def validate(policy, seeds, density, collision_reward):
        # First checkpoint: moderate 0, macro 100/3. Second: moderate 20, macro 20.
        value = (100 if density == "dense" else 0) if len(calls) < 3 else 20
        calls.append((density, list(seeds), collision_reward))
        return fixed_validation(policy, seeds, density, collision_reward).assign(**{"return": value})
    cfg = replace(FAKE, validation_density="all")
    out = tmp_path / "run"
    best = dqn.train(cfg, 0, -3, out, validate_fn=validate)
    assert torch.load(best, weights_only=True)["step"] == 100
    assert [d for d, _, _ in calls] == list(envs.DENSITIES) * 2
    assert all(s == envs.seeds("validation", cfg.val_episodes) and r == -3 for _, s, r in calls)
    val = pd.read_csv(out / "validation.csv")
    assert val["return"].tolist() == pytest.approx([100 / 3, 20])
    assert len(pd.read_csv(out / "validation_by_density.csv")) == 6


def test_validation_scope_does_not_change_training_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_env", lambda *a: FakeEnv())
    a, b = tmp_path / "moderate_val", tmp_path / "all_val"
    dqn.train(FAKE, 0, -1, a, validate_fn=fixed_validation)
    dqn.train(replace(FAKE, validation_density="all"), 0, -1, b, validate_fn=fixed_validation)
    for name in ["train_episodes.csv", "losses.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(a / name), pd.read_csv(b / name))
    wa = torch.load(a / "last.pt", weights_only=True)["state_dict"]
    wb = torch.load(b / "last.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(wa[key], wb[key]) for key in wa)


def test_old_moderate_configs_are_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_env", lambda *a: FakeEnv())
    best = dqn.train(FAKE, 0, -1, tmp_path / "run", validate_fn=stub_validate)
    config_path = best.parent / "config.json"
    old = json.loads(config_path.read_text())
    for key in ["train_density", "validation_density"]:
        del old["dqn"][key]
    config_path.write_text(json.dumps(old))
    stamp = best.stat().st_mtime_ns
    assert dqn.train(FAKE, 0, -1, best.parent, validate_fn=lambda *a, **k: pytest.fail("retrained")) == best
    assert best.stat().st_mtime_ns == stamp


def test_real_environment_validation_scope_preserves_training(tmp_path):
    cfg = replace(FAKE, total_steps=200, val_episodes=1)
    a, b = tmp_path / "single_density", tmp_path / "all_densities"
    dqn.train(cfg, 0, -1, a)
    dqn.train(replace(cfg, validation_density="all"), 0, -1, b)
    for name in ["train_episodes.csv", "losses.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(a / name), pd.read_csv(b / name))
    wa = torch.load(a / "last.pt", weights_only=True)["state_dict"]
    wb = torch.load(b / "last.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(wa[key], wb[key]) for key in wa)


def test_comparison_pairs_training_seeds():
    rows = []
    for family in mixed_density.FAMILIES:
        for seed in [0, 1]:
            for density in envs.DENSITIES:
                row = {metric: 0.0 for metric in evaluate.METRICS}
                row.update(policy="dqn", experiment=family, train_seed=seed, density=density,
                           density_value=envs.DENSITIES[density], collision=seed if family == "moderate" else 0,
                           crash_type="", split="development", scenario_seed=1)
                rows.append(row)
    episodes = pd.DataFrame(rows)
    per_run, _, paired, delta = mixed_density.comparison_tables(episodes)
    assert len(per_run) == 12
    collision = paired[paired.metric == "collision"]
    assert collision[collision.train_seed == 1].mixed_minus_moderate.tolist() == [-1] * 3
    assert delta[delta.metric == "collision"]["mean"].tolist() == [-0.5] * 3
    with pytest.raises(ValueError, match="matched"):
        mixed_density.comparison_tables(episodes[episodes.experiment == "moderate"])


def test_training_plan_changes_only_density_and_applies_same_validation(tmp_path):
    reference = tmp_path / "reference/seed0"
    reference.mkdir(parents=True)
    (reference / "config.json").write_text(json.dumps(dqn._run_identity(dqn.DQNConfig(), 0, -1)))
    jobs = mixed_density.training_jobs(reference.parent, tmp_path / "runs", [0])
    a, b = [job["overrides"].copy() for job in jobs]
    assert a.pop("train_density") == "moderate"
    assert b.pop("train_density") == "mixed"
    assert a == b and a["validation_density"] == "all"
    assert [job["experiment"] for job in jobs] == ["moderate", "mixed"]
