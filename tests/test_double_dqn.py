import json
from dataclasses import replace

import pandas as pd
import pytest
import torch
from torch import nn

from hdqn import dqn, envs, evaluate, experiment
from tools import double_dqn
from test_dqn import FAKE, FakeEnv, stub_validate


class Values(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, obs):
        return self.values[:len(obs)]


def test_double_target_uses_online_action_and_target_value_without_gradients():
    online = Values([[9, 1, 0, 0, 0], [0, 0, 7, 1, 0], [0, 0, 0, 9, 1]])
    target = Values([[2, 20, 0, 0, 0], [0, 12, 3, 0, 0], [10, 0, 0, 4, 0]])
    rewards, terminated = torch.tensor([-1., 1., 2.]), torch.tensor([1., 0., 0.])
    obs = torch.zeros(3, envs.OBS_SIZE)
    actual = dqn.bellman_targets(target, rewards, obs, terminated, .9, online_net=online)
    vanilla = dqn.bellman_targets(target, rewards, obs, terminated, .9)
    # The terminated row gets no bootstrap. Nonterminated/time-limit rows bootstrap.
    assert torch.allclose(actual, torch.tensor([-1., 3.7, 5.6]))
    assert torch.allclose(vanilla, torch.tensor([-1., 11.8, 11.]))
    assert not actual.requires_grad and online.values.grad is None and target.values.grad is None


def test_double_dqn_update_uses_double_target_and_only_current_state_gradient():
    class Table(nn.Module):
        def __init__(self, weights):
            super().__init__()
            self.weights = nn.Parameter(torch.tensor(weights, dtype=torch.float32))
        def forward(self, x):
            return x @ self.weights
    online = Table([[0, 0, 0, 0, 0], [9, 1, 0, 0, 0]])
    target = Table([[0, 0, 0, 0, 0], [5, 20, 0, 0, 0]])
    before = target.weights.detach().clone()
    batch = (torch.tensor([[1., 0.]]), torch.tensor([0]), torch.tensor([1.]),
             torch.tensor([[0., 1.]]), torch.tensor([0.]))
    optimizer = torch.optim.SGD(online.parameters(), lr=.1)
    loss, _ = dqn.dqn_update(online, target, optimizer, batch, .9, 10., double_dqn=True)
    assert loss.item() == pytest.approx(5.0)  # target=1+.9*5=5.5; Huber loss=5.0
    assert torch.equal(target.weights, before) and target.weights.grad is None
    assert torch.count_nonzero(online.weights.grad[1]) == 0  # no gradient through next-action selection
    assert online.weights[0, 0] > 0


@pytest.mark.parametrize("value", ["true", 1, None])
def test_flag_requires_boolean(value):
    with pytest.raises(ValueError, match="boolean"):
        dqn.DQNConfig(double_dqn=value)


def test_cli_parses_boolean_flag():
    assert experiment.parse_overrides(["double_dqn=true"])["double_dqn"] is True
    assert experiment.parse_overrides(["double_dqn=false"])["double_dqn"] is False


def test_old_configs_reuse_vanilla_but_cannot_reuse_as_double(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_env", lambda *a: FakeEnv())
    best = dqn.train(FAKE, 0, -1, tmp_path / "vanilla", validate_fn=stub_validate)
    path = best.parent / "config.json"
    old = json.loads(path.read_text())
    del old["dqn"]["double_dqn"]
    path.write_text(json.dumps(old))
    assert dqn.train(FAKE, 0, -1, best.parent, validate_fn=lambda *a, **k: pytest.fail("retrained")) == best
    with pytest.raises(FileExistsError):
        dqn.train(replace(FAKE, double_dqn=True), 0, -1, best.parent)


def test_training_passes_flag_and_checkpoint_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_env", lambda *a: FakeEnv())
    original, flags = dqn.dqn_update, []
    def update(*args, **kwargs):
        flags.append(kwargs["double_dqn"])
        return original(*args, **kwargs)
    monkeypatch.setattr(dqn, "dqn_update", update)
    best = dqn.train(replace(FAKE, double_dqn=True), 0, -1, tmp_path / "ddqn", validate_fn=stub_validate)
    assert flags and all(flags)
    policy = dqn.load_policy(best)
    assert policy.checkpoint["config"]["double_dqn"] is True
    assert 0 <= policy.act(torch.zeros(envs.OBS_SIZE).numpy()) < envs.N_ACTIONS


def write_controls(root, seeds=(0,)):
    for family in double_dqn.TRAIN_DENSITIES:
        for seed in seeds:
            path = root / family / f"seed{seed}"
            path.mkdir(parents=True)
            cfg = replace(FAKE, train_density=family, validation_density="all")
            raw = dqn._run_identity(cfg, seed, -1)
            del raw["dqn"]["double_dqn"]  # actual Step 2 controls predate this flag
            raw["versions"] = dqn.library_versions()
            (path / "config.json").write_text(json.dumps(raw))
            (path / "complete.json").write_text("{}")
            (path / "best.pt").write_bytes(b"checkpoint")


def test_plan_changes_only_algorithm_and_preserves_controls(tmp_path):
    root = tmp_path / "controls"
    write_controls(root, seeds=(0, 1))  # Selecting seed 0 must ignore other completed seeds.
    jobs = double_dqn.training_jobs(root, tmp_path / "ddqn", [0])
    assert len(jobs) == 2
    for job in jobs:
        family = job["experiment"].removeprefix("ddqn_")
        raw = json.loads((root / family / "seed0/config.json").read_text())
        baseline = dqn.normalize_run_identity(raw)["dqn"]
        expected = json.loads(json.dumps(job["overrides"]))
        assert expected.pop("double_dqn") is True
        assert baseline.pop("double_dqn") is False
        assert expected == baseline


def test_runtime_mismatch_is_rejected_before_training(tmp_path):
    root = tmp_path / "controls"
    write_controls(root)
    path = root / "moderate/seed0/config.json"
    raw = json.loads(path.read_text())
    raw["versions"]["python"] = "different"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="runtime"):
        double_dqn.training_jobs(root, tmp_path / "ddqn", [0])


def test_comparison_specs_check_algorithm_and_matching_hyperparameters(tmp_path):
    controls, candidates = tmp_path / "dqn", tmp_path / "ddqn"
    write_controls(controls)
    write_controls(candidates)
    for family in double_dqn.TRAIN_DENSITIES:
        path = candidates / family / "seed0/config.json"
        raw = json.loads(path.read_text())
        raw["dqn"]["double_dqn"] = True
        path.write_text(json.dumps(raw))
    specs = double_dqn.comparison_specs(controls, candidates, [0])
    assert {s["experiment"] for s in specs} == {"dqn_moderate", "dqn_mixed", "ddqn_moderate", "ddqn_mixed"}
    path = candidates / "moderate/seed0/config.json"
    raw = json.loads(path.read_text())
    raw["dqn"]["gamma"] = .99
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="hyperparameters"):
        double_dqn.comparison_specs(controls, candidates, [0])


def test_report_pairs_algorithms_within_training_density():
    rows = []
    for algorithm in double_dqn.ALGORITHMS:
        for family in double_dqn.TRAIN_DENSITIES:
            for seed in [0, 1]:
                for density in envs.DENSITIES:
                    row = {metric: 0. for metric in evaluate.METRICS}
                    row.update(policy="dqn", experiment=f"{algorithm}_{family}", train_seed=seed,
                               density=density, density_value=envs.DENSITIES[density],
                               collision=seed if algorithm == "dqn" else 0, crash_type="")
                    rows.append(row)
    data = pd.DataFrame(rows)
    per_run, _, paired, delta = double_dqn.comparison_tables(data)
    assert len(per_run) == 24 and len(paired) == 72
    assert delta[delta.metric == "collision"]["mean"].tolist() == [-.5] * 6
    with pytest.raises(ValueError, match="all four"):
        double_dqn.comparison_tables(data[data.experiment != "ddqn_mixed"])
