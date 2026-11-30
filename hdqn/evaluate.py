"""Rollouts, per-episode metrics, step logs (proposal role C).

Every metric is measured on the ego vehicle after each decision interval (one `env.step`),
so speeds, lanes and step-log rows describe the state the chosen action led to.
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import envs

ACTION_COLUMNS = [f"a{i}" for i in range(envs.N_ACTIONS)]
METRICS = ["collision", "completion", "steps", "duration_s", "distance_m", "avg_speed_mps",
           "mean_speed_mps", "lane_changes", "lane_changes_per_min", "lane_change_requests",
           "return", *ACTION_COLUMNS]
ROW_COLUMNS = ["scenario_seed", *METRICS, "crash_type"]  # run_episode
EPISODE_COLUMNS = ["scenario_seed", "episode", "density", "density_value", *METRICS,
                   "crash_type"]  # run_episodes
IDENTITY_COLUMNS = ["policy", "experiment", "train_seed", "split"]  # added by callers
STEP_COLUMNS = ["scenario_seed", "t", "action", "reward", "lane", "target_lane", "speed", "x",
                "y", "crashed"]
CRASH_TYPES = ("rear_end", "struck_from_behind", "lane_change", "side", "unknown")
HEADING_EPS = 0.02  # rad; above this the ego is still steering between lanes
LANE_CHANGE_ACTIONS = (0, 2)


def density_name(density):
    if isinstance(density, str):
        if density not in envs.DENSITIES:
            raise KeyError(f"unknown density {density!r}; known: {list(envs.DENSITIES)}")
        return density
    for name, value in envs.DENSITIES.items():
        if math.isclose(value, float(density)):
            return name
    return f"{float(density):g}"


def density_value(density):
    return float(envs.DENSITIES[density] if isinstance(density, str) else density)


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def mid_lane_change(vehicle):
    """True while the vehicle is still moving between lanes."""
    target = getattr(vehicle, "target_lane_index", vehicle.lane_index)
    return tuple(vehicle.lane_index) != tuple(target) or abs(_wrap(vehicle.heading)) > HEADING_EPS


def crash_partner(base):
    """Nearest other crashed vehicle (highway-fast-v0 simulates only ego collisions)."""
    ego = base.vehicle
    partners = [v for v in base.road.vehicles if v is not ego and getattr(v, "crashed", False)]
    if not partners:
        return None
    return min(partners, key=lambda v: float(np.linalg.norm(np.asarray(v.position) - ego.position)))


def classify_crash(base):
    """'' if the ego did not crash, else one of CRASH_TYPES from the current state.

    Only valid at the simulation frame of the crash: afterwards both cars brake (a = -v) and
    a faster ego can pass through its partner, turning a rear-end into "struck_from_behind".
    """
    ego = base.vehicle
    if not ego.crashed:
        return ""
    partner = crash_partner(base)
    if partner is None:
        return "unknown"
    if mid_lane_change(ego):
        return "lane_change"
    if partner.lane_index[2] == ego.lane_index[2]:
        return "rear_end" if partner.position[0] > ego.position[0] else "struck_from_behind"
    return "side"


def _watch_crash(base, on_crash=None):
    """Classify the crash at the simulation frame where the ego first crashes.

    Wraps `step` on this episode's Road instance only (a new Road is built on every reset);
    the simulation itself is untouched. Returns a dict that receives "type".
    """
    road, found = base.road, {}
    step = road.step

    def watched(dt):
        step(dt)
        if "type" not in found and base.vehicle.crashed:
            found["type"] = classify_crash(base)
            if on_crash is not None:
                on_crash(base)

    road.step = watched
    return found


def run_episode(env, policy, scenario_seed, log_steps=False, *, on_decision=None, on_crash=None):
    """Roll `policy` on one scenario until terminated or truncated.

    Returns (row, steps): row has ROW_COLUMNS; steps is a list of STEP_COLUMNS dicts (one per
    decision: action, reward and the ego state after the step) or None.

    Optional diagnostic callbacks observe (obs, chosen_action, base) before env.step,
    and (base) at the first collision frame. They must not mutate observations or state.
    """
    scenario_seed = int(scenario_seed)
    policy.reset(scenario_seed)
    obs, _ = env.reset(seed=scenario_seed)
    base = env.unwrapped
    crash = _watch_crash(base, on_crash)
    ego = base.vehicle
    freq = float(base.config["policy_frequency"])
    x0 = float(ego.position[0])
    lane = int(ego.lane_index[2])
    counts = [0] * envs.N_ACTIONS
    total, lane_changes, speeds, steps = 0.0, 0, [], 0
    log = [] if log_steps else None
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy.act(obs))
        if on_decision is not None:
            on_decision(obs, action, base)
        obs, reward, terminated, truncated, _ = env.step(action)
        counts[action] += 1
        steps += 1
        total += float(reward)
        ego = base.vehicle
        new_lane = int(ego.lane_index[2])
        lane_changes += abs(new_lane - lane)
        lane = new_lane
        speeds.append(float(ego.speed))
        if log is not None:
            log.append({"scenario_seed": scenario_seed, "t": steps / freq, "action": action,
                        "reward": float(reward), "lane": new_lane,
                        "target_lane": int(getattr(ego, "target_lane_index", ego.lane_index)[2]),
                        "speed": float(ego.speed), "x": float(ego.position[0]),
                        "y": float(ego.position[1]), "crashed": int(ego.crashed)})
    base.road.__dict__.pop("step", None)
    crashed = bool(ego.crashed)
    crash_type = (crash["type"] if "type" in crash else classify_crash(base)) if crashed else ""
    duration = steps / freq
    distance = float(ego.position[0]) - x0
    row = {"scenario_seed": scenario_seed, "collision": int(crashed),
           "completion": int(bool(truncated) and not crashed), "steps": steps,
           "duration_s": duration, "distance_m": distance,
           "avg_speed_mps": distance / duration, "mean_speed_mps": float(np.mean(speeds)),
           "lane_changes": lane_changes, "lane_changes_per_min": 60.0 * lane_changes / duration,
           "lane_change_requests": sum(counts[a] for a in LANE_CHANGE_ACTIONS),
           "return": total, **dict(zip(ACTION_COLUMNS, counts)),
           "crash_type": crash_type}
    return row, log


def write_csv_atomic(df, path, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".csv.gz" if str(path).endswith(".gz") else ".csv"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp{suffix}")
    df.to_csv(tmp, index=False, **kw)
    os.replace(tmp, path)


def run_episodes(policy, seeds, density="moderate", collision_reward=envs.DEFAULT_COLLISION_REWARD,
                 log_path=None):
    """One row per scenario seed (EPISODE_COLUMNS); step logs to `log_path` (csv.gz) if given."""
    speeds = getattr(policy, "target_speeds", None)
    speed_kwargs = {} if speeds is None else {"target_speeds": speeds}
    env = envs.make_env(density, collision_reward, **speed_kwargs)
    rows, logs = [], []
    try:
        for episode, seed in enumerate(seeds):
            row, steps = run_episode(env, policy, seed, log_steps=log_path is not None)
            rows.append({"episode": episode, **row})
            if steps:
                logs.extend(steps)
    finally:
        env.close()
    df = pd.DataFrame(rows, columns=["episode", *ROW_COLUMNS])
    df["density"] = density_name(density)
    df["density_value"] = density_value(density)
    df = df[EPISODE_COLUMNS]
    if log_path is not None:
        write_csv_atomic(pd.DataFrame(logs, columns=STEP_COLUMNS), log_path, compression="gzip")
    return df


def summarize(df, by):
    """Mean of every metric column present plus `episodes` (row count), grouped by `by`."""
    by = [by] if isinstance(by, str) else list(by)
    metrics = [c for c in METRICS if c in df.columns]
    groups = df.groupby(by, sort=True, dropna=False)
    out = groups[metrics].mean()
    out.insert(0, "episodes", groups.size())
    return out.reset_index()
