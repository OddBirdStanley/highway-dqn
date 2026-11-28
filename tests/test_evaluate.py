import numpy as np
import pandas as pd
import pytest

from hdqn import envs, evaluate
from hdqn.policies import RandomPolicy

SCHEMA = ["scenario_seed", "episode", "density", "collision", "completion", "steps", "duration_s",
          "distance_m", "avg_speed_mps", "mean_speed_mps", "lane_changes", "lane_changes_per_min",
          "lane_change_requests", "return", "a0", "a1", "a2", "a3", "a4", "crash_type"]


class Scripted:
    name = "scripted"

    def __init__(self, actions):
        self.actions, self.i, self.resets = list(actions), 0, []

    def reset(self, seed=None):
        self.i = 0
        self.resets.append(seed)

    def act(self, obs):
        a = self.actions[self.i % len(self.actions)]
        self.i += 1
        return a


# ---- fake environment: exact arithmetic and crash geometry ----------------------------------

class FakeVehicle:
    def __init__(self, x, lane, speed=25.0, heading=0.0, target=None):
        self.position = np.array([x, envs.LANE_WIDTH * lane], float)
        self.speed, self.heading, self.crashed = speed, heading, False
        self.lane_index = ("0", "1", lane)
        self.target_lane_index = ("0", "1", lane if target is None else target)


class FakeRoad:
    def __init__(self, vehicles):
        self.vehicles = vehicles

    def step(self, dt):
        pass


class FakeEnv:
    """env and env.unwrapped in one: the ego follows `script`, one dict per decision."""

    def __init__(self, script, freq=1.0, crash=None):
        self.script, self.crash = script, crash
        self.config = {"policy_frequency": freq}

    @property
    def unwrapped(self):
        return self

    def reset(self, seed=None):
        self.vehicle = FakeVehicle(100.0, 1)
        self.road = FakeRoad([self.vehicle, FakeVehicle(400.0, 2)])
        self.k = 0
        return np.zeros(envs.OBS_SIZE, np.float32), {}

    def step(self, action):
        s = self.script[self.k]
        self.k += 1
        for frame in range(5):
            if self.crash and s.get("crash_frame") == frame:
                self.crash(self)
            self.road.step(0.2)
        ego = self.vehicle
        ego.position[0] += s["dx"]  # post-crash drift too: the end state must not decide
        ego.speed = s["speed"]
        ego.lane_index = ego.target_lane_index = ("0", "1", s["lane"])
        last = self.k == len(self.script)
        return (np.zeros(envs.OBS_SIZE, np.float32), s["reward"], ego.crashed,
                last and not ego.crashed, {})


def test_metric_arithmetic_fake_env():
    script = [dict(dx=10.0, speed=20.0, lane=0, reward=0.5),
              dict(dx=12.0, speed=24.0, lane=0, reward=0.6),
              dict(dx=14.0, speed=28.0, lane=1, reward=0.7),
              dict(dx=16.0, speed=32.0, lane=2, reward=0.8)]
    pol = Scripted([0, 3, 2, 2])
    row, log = evaluate.run_episode(FakeEnv(script, freq=2.0), pol, 7, log_steps=True)
    assert pol.resets == [7]
    assert list(row) == evaluate.ROW_COLUMNS
    assert row["collision"] == 0 and row["completion"] == 1 and row["crash_type"] == ""
    assert row["steps"] == 4 and row["duration_s"] == 2.0
    assert row["distance_m"] == pytest.approx(52.0)
    assert row["avg_speed_mps"] == pytest.approx(26.0)
    assert row["mean_speed_mps"] == pytest.approx(26.0)
    assert row["lane_changes"] == 3            # 1 -> 0 -> 0 -> 1 -> 2
    assert row["lane_changes_per_min"] == pytest.approx(90.0)
    assert row["lane_change_requests"] == 3
    assert row["return"] == pytest.approx(2.6)
    assert [row[f"a{i}"] for i in range(5)] == [1, 0, 2, 1, 0]
    assert [r["t"] for r in log] == [0.5, 1.0, 1.5, 2.0]
    assert [r["lane"] for r in log] == [0, 0, 1, 2]
    assert list(log[0]) == evaluate.STEP_COLUMNS


def _crash_with(partner_kw, ego_heading=0.0, ego_target=None, extra=None):
    def crash(env):
        ego = env.vehicle
        ego.heading = ego_heading
        if ego_target is not None:
            ego.target_lane_index = ("0", "1", ego_target)
        ego.crashed = True
        for kw in [partner_kw, *(extra or [])]:
            if kw is None:
                continue
            p = FakeVehicle(ego.position[0] + kw["dx"], kw["lane"], heading=kw.get("heading", 0.0))
            p.crashed = True
            env.road.vehicles.append(p)
    return crash


@pytest.mark.parametrize("crash, expected", [
    (_crash_with({"dx": 5.0, "lane": 1}), "rear_end"),
    (_crash_with({"dx": -5.0, "lane": 1}), "struck_from_behind"),
    (_crash_with({"dx": 2.0, "lane": 0}, ego_heading=-0.2), "lane_change"),
    (_crash_with({"dx": 5.0, "lane": 1}, ego_target=0), "lane_change"),
    (_crash_with({"dx": 4.5, "lane": 2, "heading": -0.2}), "side"),
    (_crash_with(None), "unknown"),
    (_crash_with({"dx": 5.0, "lane": 1}, extra=[{"dx": -30.0, "lane": 1}]), "rear_end"),
])
def test_crash_type_at_crash_frame(crash, expected):
    # Crash at frame 2 of the 2nd decision, then the ego drifts 10 m forward: a classification
    # from the end state would call the rear-end "struck_from_behind".
    script = [dict(dx=25.0, speed=25.0, lane=1, reward=0.5),
              dict(dx=10.0, speed=10.0, lane=1, reward=0.0, crash_frame=2)]
    env = FakeEnv(script, crash=crash)
    row, _ = evaluate.run_episode(env, Scripted([1]), 0)
    assert row["collision"] == 1 and row["completion"] == 0 and row["steps"] == 2
    assert row["crash_type"] == expected
    assert "step" not in vars(env.road)  # hook removed


# ---- real environment ---------------------------------------------------------------------

def test_run_episodes_schema_and_logs(tmp_path):
    seeds = envs.seeds("development", 2)
    log_path = tmp_path / "logs" / "x.csv.gz"
    df = evaluate.run_episodes(Scripted([1, 3, 4]), seeds, density="light", log_path=log_path)
    assert list(df.columns) == evaluate.EPISODE_COLUMNS
    assert set(SCHEMA) <= set(df.columns)
    assert df["scenario_seed"].tolist() == seeds and df["episode"].tolist() == [0, 1]
    assert (df["density"] == "light").all() and (df["density_value"] == 0.6).all()
    assert ((df["crash_type"] == "") == (df["collision"] == 0)).all()
    log = pd.read_csv(log_path)
    assert list(log.columns) == evaluate.STEP_COLUMNS
    assert len(log) == df["steps"].sum()
    for _, r in df.iterrows():
        ep = log[log["scenario_seed"] == r["scenario_seed"]]
        assert ep["reward"].sum() == pytest.approx(r["return"])
        assert ep["speed"].mean() == pytest.approx(r["mean_speed_mps"])
        assert ep["t"].iloc[-1] == pytest.approx(r["duration_s"])
        assert int(ep["crashed"].iloc[-1]) == r["collision"]
        assert np.abs(np.diff(ep["lane"])).sum() <= r["lane_changes"]


def test_short_real_episode_arithmetic():
    env = envs.make_env("moderate")
    env.unwrapped.config["duration"] = 4
    row, log = evaluate.run_episode(env, Scripted([0, 3, 2, 1]), envs.seeds("development", 1)[0],
                                    log_steps=True)
    env.close()
    n = row["steps"]
    assert 1 <= n <= 4 and len(log) == n
    assert row["completion"] == int(n == 4 and not row["collision"])
    assert row["duration_s"] == n
    assert row["avg_speed_mps"] == pytest.approx(row["distance_m"] / n)
    assert row["lane_changes_per_min"] == pytest.approx(60 * row["lane_changes"] / n)
    assert sum(row[f"a{i}"] for i in range(5)) == n
    assert row["lane_change_requests"] == row["a0"] + row["a2"]
    assert row["distance_m"] > 0


def test_determinism_fixed_policy_fixed_seed(tmp_path):
    seeds = envs.seeds("development", 3)
    a = evaluate.run_episodes(RandomPolicy(0), seeds, "dense", log_path=tmp_path / "a.csv.gz")
    b = evaluate.run_episodes(RandomPolicy(0), seeds, "dense", log_path=tmp_path / "b.csv.gz")
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a.csv.gz"), pd.read_csv(tmp_path / "b.csv.gz"))
    # Env reuse does not leak state between episodes.
    c = evaluate.run_episodes(RandomPolicy(0), [seeds[2], seeds[0], seeds[2]], "dense")
    first, last = c.iloc[0].drop("episode"), c.iloc[2].drop("episode")
    pd.testing.assert_series_equal(first, last, check_names=False)
    pd.testing.assert_series_equal(first, a.iloc[2].drop("episode"), check_names=False)


def test_real_crashes_are_classified():
    df = evaluate.run_episodes(RandomPolicy(0), envs.seeds("development", 8), "dense")
    crashed = df[df["collision"] == 1]
    assert len(crashed) >= 3  # the random policy crashes in most dense episodes
    assert crashed["crash_type"].isin(evaluate.CRASH_TYPES).all()
    assert (crashed["crash_type"] != "unknown").all()  # every ego crash has a partner


def test_summarize():
    df = pd.DataFrame({"policy": ["a", "a", "b"], "density": ["light"] * 3,
                       "collision": [1, 0, 1], "return": [1.0, 3.0, 5.0], "crash_type": ["x", "", "y"]})
    s = evaluate.summarize(df, ["policy", "density"])
    assert s["episodes"].tolist() == [2, 1]
    assert s["collision"].tolist() == [0.5, 1.0] and s["return"].tolist() == [2.0, 5.0]
    assert "crash_type" not in s
    assert evaluate.summarize(df, "policy")["episodes"].tolist() == [2, 1]


def test_density_names():
    assert evaluate.density_name("dense") == "dense"
    assert evaluate.density_name(1.0) == "moderate"
    assert evaluate.density_name(0.8) == "0.8"
    with pytest.raises(KeyError):
        evaluate.density_name("heavy")
