"""Tests for hdqn.dqn (role A). Real-env runs are tiny; loop-logic tests use a fake env."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from hdqn import dqn, envs

TINY = dqn.DQNConfig(total_steps=300, learning_starts=64, buffer_size=1_000, batch_size=64,
                     target_update=50, val_every=150, val_episodes=2)
FAKE = replace(TINY, total_steps=200, val_every=100)
PROBE = np.linspace(-1.0, 1.0, 4 * envs.OBS_SIZE, dtype=np.float32).reshape(4, envs.OBS_SIZE)


def stub_validate(policy, seeds, density, collision_reward):
    """Deterministic metrics that depend on the network weights."""
    assert density == envs.TRAIN_DENSITY
    assert seeds == envs.seeds("validation", len(seeds))
    q = float(torch.stack([policy.q_values(o) for o in PROBE]).mean())
    acts = [policy.act(o) for o in PROBE]
    n = len(seeds)
    coll = [int(acts[i % 4] == 0) for i in range(n)]
    return pd.DataFrame({"return": [q + 0.01 * i for i in range(n)], "collision": coll,
                         "distance_m": [100.0 + acts[i % 4] for i in range(n)],
                         "avg_speed_mps": [25.0] * n, "completion": [1 - c for c in coll]})


def scripted_validate(returns):
    calls = []

    def fn(policy, seeds, density, collision_reward):
        r = returns[len(calls)]
        calls.append(collision_reward)
        n = len(seeds)
        return pd.DataFrame({"return": [r] * n, "collision": [0] * n, "distance_m": [1.0] * n,
                             "avg_speed_mps": [1.0] * n, "completion": [1] * n})
    fn.calls = calls
    return fn


class FakeEnv:
    """Episodes alternate: even ones truncate after 3 steps, odd ones crash at step 2."""

    def __init__(self):
        self.reset_seeds, self.ep, self.t = [], -1, 0
        self.unwrapped = SimpleNamespace(vehicle=SimpleNamespace(crashed=False))

    def _obs(self):
        o = np.zeros(envs.OBS_SIZE, np.float32)
        o[0], o[1] = self.ep % 2, self.t
        return o

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.ep, self.t = self.ep + 1, 0
        self.unwrapped.vehicle.crashed = False
        return self._obs(), {}

    def step(self, action):
        assert 0 <= action < envs.N_ACTIONS
        self.t += 1
        crash = self.ep % 2 == 1 and self.t == 2
        trunc = self.ep % 2 == 0 and self.t == 3
        self.unwrapped.vehicle.crashed = crash
        return self._obs(), (-1.0 if crash else 0.5), crash, trunc, {}

    def close(self):
        pass


@pytest.fixture
def fake_env(monkeypatch):
    env, made = FakeEnv(), []

    def make(density="moderate", collision_reward=-1.0, render=False):
        made.append((density, collision_reward))
        return env
    monkeypatch.setattr(envs, "make_env", make)
    env.made = made
    return env


def strip_elapsed(path):
    return pd.read_csv(path).drop(columns="elapsed_s")


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny") / "seed0"
    best = dqn.train(TINY, 0, -1.0, out, validate_fn=stub_validate)
    return out, best


# --- learning components ---------------------------------------------------------------

def test_bellman_targets_mask_only_terminated():
    class FixedQ(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.0, 2.0, -1.0, 1.5, 0.5]]).repeat(len(x), 1)
    y = dqn.bellman_targets(FixedQ(), torch.tensor([1.0, 1.0, -0.5]),
                            torch.zeros(3, envs.OBS_SIZE), torch.tensor([1.0, 0.0, 0.0]), 0.9)
    assert torch.allclose(y, torch.tensor([1.0, 1.0 + 0.9 * 2.0, -0.5 + 0.9 * 2.0]))


def test_replay_overwrites_oldest_and_samples_tensors():
    rb = dqn.ReplayBuffer(3, envs.OBS_SIZE, seed=1)
    for i in range(5):
        rb.add(np.full(envs.OBS_SIZE, i, np.float32), i % 5, 0.1 * i,
               np.full(envs.OBS_SIZE, i + 1, np.float32), i == 4)
    assert len(rb) == 3 and rb.index == 2
    assert set(rb.obs[:, 0]) == {2.0, 3.0, 4.0}
    obs, act, rew, nxt, term = rb.sample(16)
    assert obs.shape == (16, envs.OBS_SIZE) and nxt.shape == (16, envs.OBS_SIZE)
    assert act.dtype == torch.int64 and obs.dtype == rew.dtype == term.dtype == torch.float32
    assert torch.equal(nxt[:, 0], obs[:, 0] + 1)
    assert torch.equal(term, (obs[:, 0] == 4).float())
    assert obs.device.type == "cpu"


def test_replay_sampling_is_seeded():
    def draw(seed):
        rb = dqn.ReplayBuffer(50, envs.OBS_SIZE, seed=np.random.SeedSequence([seed, 3]))
        for i in range(50):
            rb.add(np.full(envs.OBS_SIZE, i, np.float32), 0, 0.0, np.zeros(envs.OBS_SIZE), False)
        return rb.sample(8)[0][:, 0]
    assert torch.equal(draw(0), draw(0)) and not torch.equal(draw(0), draw(1))


def test_network_shapes_and_linear_head():
    net = dqn.QNetwork()
    assert net(torch.zeros(7, 25)).shape == (7, 5)
    linear = [m for m in net.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linear] == [(25, 128), (128, 128), (128, 5)]
    assert isinstance(net.layers[-1], nn.Linear)
    deep = dqn.QNetwork(10, 3, hidden=(16, 8, 4))
    assert deep(torch.zeros(2, 10)).shape == (2, 3) and len(deep.layers) == 7


def test_epsilon_schedule_endpoints():
    cfg = dqn.DQNConfig(total_steps=1_000, exploration_fraction=0.3, eps_start=1.0, eps_end=0.05)
    assert dqn.epsilon_at(0, cfg) == 1.0
    assert dqn.epsilon_at(150, cfg) == pytest.approx(0.525)
    assert dqn.epsilon_at(300, cfg) == pytest.approx(0.05)
    assert dqn.epsilon_at(999, cfg) == pytest.approx(0.05)


def test_dqn_update_moves_online_only():
    torch.manual_seed(0)
    online = dqn.QNetwork()
    target = dqn.QNetwork().requires_grad_(False)
    before_t = [p.clone() for p in target.parameters()]
    before_o = [p.clone() for p in online.parameters()]
    opt = torch.optim.Adam(online.parameters(), lr=1e-3)
    batch = (torch.randn(8, 25), torch.randint(0, 5, (8,)), torch.randn(8),
             torch.randn(8, 25), torch.zeros(8))
    loss, q = dqn.dqn_update(online, target, opt, batch, 0.9, 10.0)
    assert torch.isfinite(loss) and torch.isfinite(q)
    assert all(torch.equal(a, b) for a, b in zip(before_t, target.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(before_o, online.parameters()))


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        dqn.DQNConfig(learning_starts=32, batch_size=64)
    with pytest.raises(ValueError):
        dqn.DQNConfig(gamma=1.0)
    assert dqn.DQNConfig(hidden=[64, 64]).hidden == (64, 64)


def test_policy_protocol():
    pol = dqn.DQNPolicy(dqn.QNetwork())
    assert pol.name == "dqn" and pol.reset(123) is None
    a = pol.act(np.zeros(25, np.float32))
    assert isinstance(a, int) and 0 <= a < 5


# --- training loop on a fake env ------------------------------------------------------

def test_truncation_bootstraps_from_final_obs(fake_env, monkeypatch, tmp_path):
    added = []

    class Recording(dqn.ReplayBuffer):
        def add(self, obs, action, reward, next_obs, terminated):
            added.append((np.array(obs), np.array(next_obs), bool(terminated)))
            super().add(obs, action, reward, next_obs, terminated)
    monkeypatch.setattr(dqn, "ReplayBuffer", Recording)
    dqn.train(FAKE, 3, -3.0, tmp_path / "run", validate_fn=stub_validate)

    assert fake_env.made == [(envs.TRAIN_DENSITY, -3.0)]
    assert len(added) == FAKE.total_steps
    for obs, nxt, term in added:  # next_obs is never a post-reset observation
        assert nxt[0] == obs[0] and nxt[1] == obs[1] + 1
    trunc = [x for x in added if x[0][0] == 0 and x[1][1] == 3]
    crash = [x for x in added if x[0][0] == 1 and x[1][1] == 2]
    assert trunc and crash
    assert not any(t for _, _, t in trunc) and all(t for _, _, t in crash)
    assert sum(t for _, _, t in added) == len(crash)
    assert all(0 <= s < envs.TRAIN_SEED_HIGH for s in fake_env.reset_seeds)

    ep = pd.read_csv(tmp_path / "run" / "train_episodes.csv")
    assert list(ep.columns) == ["step", "episode", "return", "length", "collision", "epsilon"]
    assert set(ep["length"]) == {2, 3}
    assert (ep["collision"] == (ep["length"] == 2)).all()


def test_checkpoint_rule_highest_return_earliest_tie(fake_env, tmp_path):
    out = tmp_path / "run"
    fn = scripted_validate([1.0, 3.0, 3.0, 2.0])
    cfg = replace(FAKE, total_steps=300)
    best = dqn.train(cfg, 0, -10.0, out, validate_fn=fn)
    assert fn.calls == [-10.0, -10.0, -10.0]  # run's own training reward
    assert torch.load(best, weights_only=True)["step"] == 200
    assert torch.load(out / "last.pt", weights_only=True)["step"] == 300
    done = json.loads((out / "complete.json").read_text())
    assert done["best_step"] == 200 and done["steps"] == 300
    assert list(pd.read_csv(out / "validation.csv")["return"]) == [1.0, 3.0, 3.0]


def test_out_dir_reuse_refuse_and_move_aside(fake_env, tmp_path):
    out = tmp_path / "seed0"
    best = dqn.train(FAKE, 0, -1.0, out, validate_fn=stub_validate)
    stamp = best.stat().st_mtime_ns

    fn = scripted_validate([0.0] * 10)
    assert dqn.train(FAKE, 0, -1.0, out, validate_fn=fn) == best
    assert fn.calls == [] and best.stat().st_mtime_ns == stamp

    for other in [(replace(FAKE, lr=1e-3), 0, -1.0), (FAKE, 1, -1.0), (FAKE, 0, -3.0)]:
        with pytest.raises(FileExistsError):
            dqn.train(*other, out, validate_fn=fn)

    (out / "complete.json").unlink()
    dqn.train(FAKE, 0, -1.0, out, validate_fn=stub_validate)
    aside = list(tmp_path.glob("seed0_interrupted_*"))
    assert len(aside) == 1 and not (aside[0] / "complete.json").exists()
    assert (out / "complete.json").exists()


def test_different_seeds_differ(fake_env, tmp_path):
    a = dqn.train(FAKE, 0, -1.0, tmp_path / "a", validate_fn=stub_validate).parent
    b = dqn.train(FAKE, 1, -1.0, tmp_path / "b", validate_fn=stub_validate).parent
    assert not strip_elapsed(a / "validation.csv").equals(strip_elapsed(b / "validation.csv"))


# --- tiny real-env run ----------------------------------------------------------------

def test_tiny_run_files(tiny_run):
    out, best = tiny_run
    assert best == out / "best.pt"
    for name in ["config.json", "train_episodes.csv", "losses.csv", "validation.csv",
                 "best.pt", "last.pt", "complete.json"]:
        assert (out / name).exists(), name
    assert not list(out.glob("*.tmp"))

    cfg = json.loads((out / "config.json").read_text())
    assert cfg["dqn"]["total_steps"] == 300 and cfg["dqn"]["hidden"] == [128, 128]
    assert cfg["seed"] == 0 and cfg["collision_reward"] == -1.0
    assert cfg["env"] == envs.env_config(envs.TRAIN_DENSITY, -1.0)

    val = pd.read_csv(out / "validation.csv")
    assert list(val.columns) == ["step", "return", "collision", "distance_m", "avg_speed_mps",
                                 "completion", "elapsed_s"]
    assert list(val["step"]) == [150, 300]

    losses = pd.read_csv(out / "losses.csv")
    assert list(losses.columns) == ["step", "loss", "q_mean", "epsilon"]
    n_updates = TINY.total_steps - TINY.learning_starts + 1
    assert len(losses) == n_updates // dqn.LOSS_LOG_EVERY and np.isfinite(losses["loss"]).all()

    ep = pd.read_csv(out / "train_episodes.csv")
    assert len(ep) > 0 and ep["length"].between(1, 30).all()
    assert ep["epsilon"].is_monotonic_decreasing

    done = json.loads((out / "complete.json").read_text())
    assert done["steps"] == 300 and done["updates"] == n_updates
    assert done["best_step"] in (150, 300) and done["steps_per_s"] > 0


def test_checkpoint_reload(tiny_run):
    out, best = tiny_run
    pol = dqn.load_policy(best)
    ck = pol.checkpoint
    assert pol.name == "dqn" and isinstance(pol, dqn.DQNPolicy)
    assert ck["step"] == json.loads((out / "complete.json").read_text())["best_step"]
    assert ck["seed"] == 0 and ck["collision_reward"] == -1.0
    assert ck["config"]["total_steps"] == 300
    assert set(ck["validation"]) == set(dqn.VALIDATION_COLUMNS)
    assert {"torch", "highway-env", "python"} <= set(ck["versions"])
    raw = torch.load(best, weights_only=True)
    for k, v in pol.net.state_dict().items():
        assert torch.equal(v, raw["state_dict"][k])
    a = pol.act(np.zeros(envs.OBS_SIZE, np.float32))
    assert isinstance(a, int) and 0 <= a < envs.N_ACTIONS
    last = dqn.load_policy(out / "last.pt")
    assert last.checkpoint["step"] == 300
    assert stub_validate(last, envs.seeds("validation", 2), envs.TRAIN_DENSITY, -1.0)[
        "return"].mean() == pytest.approx(pd.read_csv(out / "validation.csv")["return"].iloc[-1])


def test_determinism_same_seed(tiny_run, tmp_path):
    out, _ = tiny_run
    again = dqn.train(TINY, 0, -1.0, tmp_path / "seed0", validate_fn=stub_validate).parent
    for name in ["validation.csv"]:
        pd.testing.assert_frame_equal(strip_elapsed(out / name), strip_elapsed(again / name))
    for name in ["losses.csv", "train_episodes.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(again / name))
    a = torch.load(out / "last.pt", weights_only=True)["state_dict"]
    b = torch.load(again / "last.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(a[k], b[k]) for k in a)
