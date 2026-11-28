"""Which vehicles should a highway DQN observe? (appendix study)

Ported from proj.ipynb (commit 97d33eb). Logic, constants, seeds and presets are
unchanged; local-run changes are listed in PORTING.md. Section numbers follow the
notebook.
"""
# ---- 2. Imports and versions ----
import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import copy
import gzip
import hashlib
import importlib.metadata as metadata
import inspect
import json
import math
import random
import sys
import time
from collections import deque  # noqa: F401  (imported by the notebook)
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MethodType

import gymnasium as gym
import highway_env  # noqa: F401  (registers environments)
import imageio.v2 as imageio
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch
from torch import nn

VERSIONS = {name: metadata.version(name) for name in
            ['highway-env', 'gymnasium', 'torch', 'numpy', 'pandas', 'matplotlib', 'imageio']}
VERSIONS['python'] = sys.version
# Small MLPs can be faster with one CPU thread. CPU is the reproducibility default.
torch.set_num_threads(1)
DEVICE = torch.device('cpu')


# ---- 3. Controlled experiment ----
@dataclass(frozen=True)
class SensorConfig:
    slots: int = 4
    range_m: float = 120.0
    y_scale_m: float = 12.0
    velocity_scale_mps: float = 40.0
    distance_scale_m: float = 30.0
    closing_scale_mps: float = 10.0
    closing_weight: float = 2.0
    same_lane_weight: float = 1.0
    adjacent_lane_weight: float = 0.8
    other_lane_weight: float = 0.3


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int = 600
    warmup_steps: int = 100
    buffer_size: int = 50_000
    batch_size: int = 32
    learning_rate: float = 5e-4
    gamma: float = 0.99
    train_every: int = 4
    target_every: int = 100
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    exploration_fraction: float = 0.6
    validation_every: int = 300
    validation_episodes: int = 2
    hidden_size: int = 128
    max_grad_norm: float = 10.0


SENSOR = SensorConfig()
METHODS = ('nearest', 'risk', 'risk_no_closing')
ENV_CONFIG = {
    'lanes_count': 3, 'vehicles_count': 30, 'controlled_vehicles': 1,
    'duration': 30, 'simulation_frequency': 10, 'policy_frequency': 5,
    'vehicles_density': 1.0, 'ego_spacing': 1.5,
    'action': {'type': 'DiscreteMetaAction', 'target_speeds': [20, 25, 30]},
    'observation': {'type': 'Kinematics', 'vehicles_count': 5,
                    'features': ['presence', 'x', 'y', 'vx', 'vy'],
                    'see_behind': True, 'order': 'sorted'},
    'collision_reward': -1.0, 'right_lane_reward': 0.1,
    'high_speed_reward': 0.4, 'lane_change_reward': 0.0,
    'reward_speed_range': [20, 30], 'normalize_reward': True,
    'offroad_terminal': True, 'offscreen_rendering': True,
    'screen_width': 900, 'screen_height': 240, 'show_trajectories': False,
}
DENSITIES = {'light': 0.6, 'moderate': 1.0, 'dense': 1.5}
EXPERIMENT_ID = 'vehicle_selection_v1'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def training_preset(mode):
    if mode == 'smoke':
        return TrainConfig(), [7], 2
    if mode == 'pilot':
        return replace(TrainConfig(), total_steps=20_000, warmup_steps=1000,
                       batch_size=64, target_every=1000,
                       validation_every=5000, validation_episodes=10), [7], 10
    if mode == 'full':
        return replace(TrainConfig(), total_steps=150_000, warmup_steps=2000,
                       batch_size=64, target_every=1000,
                       validation_every=10_000, validation_episodes=10), [7, 17, 27], 100
    raise ValueError('Choose smoke, pilot, or full')


# ---- 4. Select first, encode second ----
@dataclass(frozen=True)
class Candidate:
    uid: int
    dx: float
    dy: float
    dvx: float
    dvy: float
    distance: float
    lane_delta: int


def geometric_lane(base, vehicle):
    # Nearest current lane center; ties follow the network's lower-index order.
    # We deliberately do not read the other vehicle's target lane or intentions.
    return int(base.road.network.get_closest_lane_index(vehicle.position)[2])


def extract_candidates(base, ids, sensor=SENSOR):
    ego = base.vehicle
    ego_lane = geometric_lane(base, ego)
    candidates = []
    for vehicle in base.road.vehicles:
        if vehicle is ego:
            continue
        delta = vehicle.position - ego.position
        distance = float(np.linalg.norm(delta))
        if distance <= sensor.range_m:
            dv = vehicle.velocity - ego.velocity
            candidates.append(Candidate(
                ids[id(vehicle)], float(delta[0]), float(delta[1]),
                float(dv[0]), float(dv[1]), distance,
                geometric_lane(base, vehicle) - ego_lane))
    return candidates


def closing_speed(c):
    # dx=0: use |relative longitudinal velocity|; this is an approach heuristic.
    if c.dx > 0:
        return max(-c.dvx, 0.0)
    if c.dx < 0:
        return max(c.dvx, 0.0)
    return abs(c.dvx)


def risk_score(c, sensor=SENSOR, include_closing=True):
    lane_gap = abs(c.lane_delta)
    lane_weight = (sensor.same_lane_weight if lane_gap == 0 else
                   sensor.adjacent_lane_weight if lane_gap == 1 else
                   sensor.other_lane_weight)
    proximity = 1.0 / (1.0 + abs(c.dx) / sensor.distance_scale_m)
    closing = closing_speed(c) / sensor.closing_scale_mps if include_closing else 0.0
    return lane_weight * proximity * (1.0 + sensor.closing_weight * closing)


def select_vehicles(candidates, method, sensor=SENSOR):
    if method not in METHODS:
        raise ValueError(method)
    if method == 'nearest':
        ranked = sorted(candidates, key=lambda c: (c.distance, c.uid))
    else:
        ranked = sorted(candidates, key=lambda c: (
            -risk_score(c, sensor, include_closing=method == 'risk'), c.distance, c.uid))
    # Selection priority never sets slot order. All methods share this ordering.
    return sorted(ranked[:sensor.slots], key=lambda c: (c.distance, c.uid))


def encode_observation(ego, selected, sensor=SENSOR):
    obs = np.zeros((sensor.slots + 1, 5), dtype=np.float32)
    # Ego: x=0, absolute lateral position and absolute world velocity.
    obs[0] = [1, 0, ego.position[1] / sensor.y_scale_m,
              ego.velocity[0] / sensor.velocity_scale_mps,
              ego.velocity[1] / sensor.velocity_scale_mps]
    # Others: positions and velocities relative to the ego, in fixed road axes.
    for i, c in enumerate(selected, 1):
        obs[i] = [1, c.dx / sensor.range_m, c.dy / sensor.y_scale_m,
                  c.dvx / sensor.velocity_scale_mps, c.dvy / sensor.velocity_scale_mps]
    return np.clip(obs, -1, 1).reshape(-1).astype(np.float32)


# ---- 5. Environment wrapper with diagnostic ground truth ----
class VehicleSelectionEnv(gym.Wrapper):
    def __init__(self, env, method, sensor=SENSOR):
        super().__init__(env)
        if method not in METHODS:
            raise ValueError(method)
        if min(sensor.range_m, sensor.y_scale_m, sensor.velocity_scale_mps,
               sensor.distance_scale_m, sensor.closing_scale_mps) <= 0:
            raise ValueError('All physical scales must be positive')
        self.method, self.sensor = method, sensor
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, shape=(5 * (sensor.slots + 1),), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        base = self.unwrapped
        self.ids = {id(v): i for i, v in enumerate(base.road.vehicles)}
        # In this pinned environment, Road.step calls the first vehicle's handler
        # against every later vehicle. Restrict the instrumentation to this case.
        assert base.road.vehicles[0] is base.vehicle
        self.sim_time = 0.0
        self.start_x = float(base.vehicle.position[0])
        self.speed_integral = 0.0
        self.lane_crossings = 0
        self.lane_events, self.maneuver_intervals, self.contacts = [], [], []
        self.pending_impact_partners = set()
        self.active_maneuver_start = None
        self._install_diagnostics()
        obs = self.observe()
        return obs, info

    def _install_diagnostics(self):
        base, ego = self.unwrapped, self.unwrapped.vehicle
        original_collision_test = ego._is_colliding
        original_vehicle_step = ego.step
        original_road_step = base.road.step

        def collision_test(vehicle_self, other, dt):
            result = original_collision_test(other, dt)
            # Called by the original collision handler after its eligibility checks.
            # Direct overlap crashes immediately in handle_collisions.
            if result[0] and vehicle_self.solid and other.solid:
                self.contacts.append({
                    'time': round(self.sim_time + dt, 8),
                    'partner_id': self.ids.get(id(other)), 'source': 'overlap'})
            # will_intersect assigns an impact vector in the original handler.
            # A prediction is NOT a crash yet: attribute only if Vehicle.step
            # actually applies that impact and changes crashed from False to True.
            if result[1] and vehicle_self.solid and other.solid:
                self.pending_impact_partners.add(self.ids.get(id(other)))
            return result

        def vehicle_step(vehicle_self, dt):
            was_crashed = bool(vehicle_self.crashed)
            had_impact = vehicle_self.impact is not None
            partners = set(self.pending_impact_partners)
            original_vehicle_step(dt)
            if had_impact and not was_crashed and vehicle_self.crashed:
                partner_id = next(iter(partners)) if len(partners) == 1 else None
                self.contacts.append({'time': round(self.sim_time + dt, 8),
                                      'partner_id': partner_id, 'source': 'applied_impact'})
            self.pending_impact_partners.clear()

        def road_step(road_self, dt):
            old_speed = float(ego.speed)
            old_lane = geometric_lane(base, ego)
            original_road_step(dt)
            self.sim_time = round(self.sim_time + dt, 8)
            self.speed_integral += 0.5 * (old_speed + float(ego.speed)) * dt
            new_lane = geometric_lane(base, ego)
            if new_lane != old_lane:
                self.lane_crossings += abs(new_lane - old_lane)
                self.lane_events.append({'time': self.sim_time, 'from': old_lane, 'to': new_lane})
            target = base.road.network.get_lane(ego.target_lane_index)
            lateral_error = abs(float(target.local_coordinates(ego.position)[1]))
            moving = lateral_error > 0.3 or abs(float(ego.heading)) > 0.02
            if moving and self.active_maneuver_start is None:
                self.active_maneuver_start = self.sim_time - dt
            if not moving and self.active_maneuver_start is not None:
                self.maneuver_intervals.append([self.active_maneuver_start, self.sim_time])
                self.active_maneuver_start = None

        ego._is_colliding = MethodType(collision_test, ego)
        ego.step = MethodType(vehicle_step, ego)
        base.road.step = MethodType(road_step, base.road)

    def observe(self):
        self.candidates = extract_candidates(self.unwrapped, self.ids, self.sensor)
        self.selected = select_vehicles(self.candidates, self.method, self.sensor)
        return encode_observation(self.unwrapped.vehicle, self.selected, self.sensor)

    def decision_snapshot(self):
        ego = self.unwrapped.vehicle
        selected_ids = [c.uid for c in self.selected]
        return {
            'time': self.sim_time, 'ego_id': self.ids[id(ego)],
            'ego_position': [float(x) for x in ego.position],
            'ego_velocity': [float(x) for x in ego.velocity],
            'current_lane': geometric_lane(self.unwrapped, ego),
            'target_lane': int(ego.target_lane_index[2]),
            'maneuver_active': self.active_maneuver_start is not None,
            'candidate_ids': [c.uid for c in self.candidates],
            'selected_ids': selected_ids,
            'candidates': [dict(asdict(c), closing_speed=closing_speed(c),
                                selection_score=(-c.distance if self.method == 'nearest'
                                    else risk_score(c, self.sensor, self.method == 'risk')))
                           for c in self.candidates],
        }

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(int(action))
        return self.observe(), float(reward), bool(terminated), bool(truncated), info

    def first_collision(self):
        if not self.unwrapped.vehicle.crashed or not self.contacts:
            return None, None
        first_time = min(x['time'] for x in self.contacts)
        partners = {x['partner_id'] for x in self.contacts
                    if abs(x['time'] - first_time) < 1e-7}
        # Simultaneous or unrecognized contacts remain unknown.
        partner = next(iter(partners)) if len(partners) == 1 and None not in partners else None
        return first_time, partner


def make_env(method='nearest', density=1.0, sensor=SENSOR, config=None, render=False):
    cfg = copy.deepcopy(ENV_CONFIG if config is None else config)
    cfg['vehicles_density'] = float(density)
    assert cfg['simulation_frequency'] % cfg['policy_frequency'] == 0
    raw = gym.make('highway-fast-v0', config=cfg,
                   render_mode='rgb_array' if render else None)
    return VehicleSelectionEnv(raw, method, sensor)


def render_frame(env):
    # highway-env 1.12.1 skips drawing when SDL_VIDEODRIVER=dummy; offscreen drawing
    # needs no display, so re-enable the viewer (see PORTING.md).
    base = env.unwrapped
    if base.viewer is None:
        base.render()
    base.viewer.enabled = True
    return env.render()


# ---- 6. Inspect the installed environment ----
def inspect_installed_environment(verbose=True):
    from highway_env.envs.common.observation import KinematicObservation
    from highway_env.vehicle.objects import RoadObject
    from highway_env.road.road import Road

    env = make_env()
    obs, _ = env.reset(seed=42)
    print('Action indices:', env.unwrapped.action_type.actions)
    print('Traffic vehicles:', len(env.unwrapped.road.vehicles) - 1)
    print('Policy input:', obs.shape, obs.dtype, 'inside space:', env.observation_space.contains(obs))
    print('Candidate count:', len(env.candidates), 'selected:', [c.uid for c in env.selected])
    assert obs.shape == (25,) and env.observation_space.contains(obs)
    env.close()
    if verbose:
        print('\nBuilt-in observation (we replace its output before the policy sees it):')
        print(inspect.getsource(KinematicObservation.observe))
        print('\nCollision implementation used by our diagnostic hook:')
        print(inspect.getsource(RoadObject.handle_collisions))
        print(inspect.getsource(Road.step))


# ---- 7. Selector checks on controlled cases ----
def run_selection_checks():
    def c(uid, dx, dy=0, dvx=0, lane_delta=0):
        return Candidate(uid, dx, dy, dvx, 0, math.hypot(dx, dy), lane_delta)
    assert closing_speed(c(1, 20, dvx=-8)) == 8
    assert closing_speed(c(2, -20, dvx=12)) == 12
    assert closing_speed(c(3, 20, dvx=8)) == 0
    assert closing_speed(c(4, -20, dvx=-8)) == 0
    assert closing_speed(c(5, 0, dvx=-3)) == 3
    scene = [c(i, 10 + i * 2, dy=4, lane_delta=1) for i in range(1, 5)]
    scene += [c(9, -40, dy=4, dvx=20, lane_delta=1)]
    assert 9 not in [x.uid for x in select_vehicles(scene, 'nearest')]
    assert 9 in [x.uid for x in select_vehicles(scene, 'risk')]
    assert 9 not in [x.uid for x in select_vehicles(scene, 'risk_no_closing')]
    assert risk_score(scene[-1], replace(SENSOR, closing_weight=0)) == risk_score(
        scene[-1], SENSOR, include_closing=False)
    ties = [c(5, 10), c(2, -10)]
    assert [v.uid for v in select_vehicles(ties, 'nearest')] == [2, 5]
    env = make_env()
    a, _ = env.reset(seed=123)
    state = copy.deepcopy(env.unwrapped.np_random.bit_generator.state)
    assert np.array_equal(a, env.observe())
    assert state == env.unwrapped.np_random.bit_generator.state
    empty = encode_observation(env.unwrapped.vehicle, [])
    assert np.count_nonzero(empty.reshape(5, 5)[1:]) == 0
    assert env.observation_space.contains(empty)
    # Candidate set includes rear vehicles and excludes outside-range vehicles.
    other = env.unwrapped.road.vehicles[1]
    other.position = env.unwrapped.vehicle.position + np.array([-30.0, 0.0])
    assert env.ids[id(other)] in [v.uid for v in extract_candidates(env.unwrapped, env.ids)]
    other.position = env.unwrapped.vehicle.position + np.array([121.0, 0.0])
    assert env.ids[id(other)] not in [v.uid for v in extract_candidates(env.unwrapped, env.ids)]
    env.close()
    print('Selection, normalization, padding, rear range, and RNG checks passed.')


# ---- 8. Compare all selectors on one frozen scene ----
def plot_scene(ax, snapshot, method, sensor=SENSOR):
    ego_y = snapshot['ego_position'][1]
    ego_lane = snapshot['current_lane']  # noqa: F841  (kept from the notebook)
    selected = {c.uid for c in select_vehicles(
        [Candidate(**{k: row[k] for k in Candidate.__dataclass_fields__})
         for row in snapshot['candidates']], method, sensor)}
    for lane in range(ENV_CONFIG['lanes_count']):
        y = lane * 4.0 - ego_y
        ax.axhline(y - 2, color='lightgray', lw=1)
        ax.axhline(y, color='lightgray', ls=':', lw=0.6)
    for row in snapshot['candidates']:
        chosen = row['uid'] in selected
        color = '#138a50' if chosen else '#a8adb5'
        ax.add_patch(Rectangle((row['dx'] - 2.5, row['dy'] - 1), 5, 2,
                               facecolor=color, edgecolor='black', lw=0.4))
        ax.text(row['dx'], row['dy'] - 1.5, str(row['uid']), ha='center', fontsize=8)
        if closing_speed(Candidate(**{k: row[k] for k in Candidate.__dataclass_fields__})) >= 5:
            ax.annotate('', xy=(row['dx'] - np.sign(row['dx']) * 8, row['dy']),
                        xytext=(row['dx'], row['dy']),
                        arrowprops={'arrowstyle': '->', 'color': '#bd4d00'})
    ax.add_patch(Rectangle((-2.5, -1), 5, 2, facecolor='#2669c9', edgecolor='black'))
    ax.set(xlim=(-sensor.range_m, sensor.range_m), ylim=(12 - ego_y, -4 - ego_y),
           title=f'{method}: selected {sorted(selected)}', ylabel='Relative y (m)')
    ax.grid(axis='x', alpha=0.2)


def compare_selectors(seed=42, out_dir=None):
    """Saves selector_comparison.{png,csv} and the rendered start frame to out_dir."""
    env = make_env(render=True)
    env.reset(seed=seed)
    frozen = env.decision_snapshot()
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    for method, ax in zip(METHODS, axes):
        plot_scene(ax, frozen, method)
    axes[-1].set_xlabel('Longitudinal position relative to ego (m)')
    fig.suptitle('Same frozen scene: blue = ego; green = selected; gray = omitted; arrows = closing ≥5 m/s')
    fig.tight_layout()
    table = pd.DataFrame([
        dict(asdict(c), closing_mps=closing_speed(c), risk=risk_score(c),
             ablation=risk_score(c, include_closing=False))
        for c in env.candidates]).sort_values('distance')
    frame = render_frame(env)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / 'selector_comparison.png', dpi=180)
        table.to_csv(out_dir / 'selector_comparison.csv', index=False)
        imageio.imwrite(out_dir / 'selector_comparison_frame.png', frame)
    plt.close(fig)
    env.close()
    return frozen, frame


# ---- 9. Random-policy episode (installation and rendering check) ----
def record_random_preview(path, seed=42):
    env = make_env(render=True)
    env.reset(seed=seed)
    random_actions = np.random.default_rng(99)
    try:
        with imageio.get_writer(path, fps=5, macro_block_size=2) as writer:
            writer.append_data(render_frame(env))
            for _ in range(150):
                _, _, terminated, truncated, _ = env.step(int(random_actions.integers(5)))
                writer.append_data(render_frame(env))
                if terminated or truncated:
                    break
    finally:
        env.close()
    return Path(path)


# ---- 10. DQN ----
class ReplayBuffer:
    def __init__(self, capacity, obs_size, seed):
        self.capacity, self.size, self.index = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.obs = np.empty((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.index
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i], self.terminated[i] = action, reward, terminated
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(a[idx], device=DEVICE) for a in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.terminated))


class QNetwork(nn.Module):
    def __init__(self, obs_size=25, n_actions=5, hidden=128):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(obs_size, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU(),
                                    nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.layers(x)


@torch.no_grad()
def greedy_action(network, observation):
    x = torch.as_tensor(observation, device=DEVICE).unsqueeze(0)
    return int(network(x).argmax(dim=1).item())


@torch.no_grad()
def bellman_targets(target, rewards, next_obs, terminated, gamma):
    return rewards + gamma * (1.0 - terminated) * target(next_obs).max(dim=1).values


def dqn_update(online, target, optimizer, replay, cfg):
    obs, actions, rewards, next_obs, terminated = replay.sample(cfg.batch_size)
    predicted = online(obs).gather(1, actions[:, None]).squeeze(1)
    expected = bellman_targets(target, rewards, next_obs, terminated, cfg.gamma)
    loss = nn.functional.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
    optimizer.step()
    return float(loss.item())


def epsilon_at(step, cfg):
    fraction = min(step / max(1, cfg.exploration_fraction * cfg.total_steps), 1.0)
    return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)


# ---- 11. Evaluation and pre-collision visibility ----
def collision_diagnostics(env, history):
    collision_time, partner = env.first_collision()
    if not env.unwrapped.vehicle.crashed:
        return []
    rows = []
    for lead in (1.0, 2.0):
        row = {'lead_seconds': lead, 'collision_time': collision_time,
               'partner_id': partner, 'known_partner': partner is not None,
               'eligible': False, 'candidate': None, 'selected': None,
               'sample_time': None, 'sample_age': None,
               'collision_source': None,
               'first_selected_lead_seconds': None, 'maneuver_at_impact': None,
               'reason': 'unknown_partner'}
        if partner is not None and collision_time is not None:
            row['collision_source'] = '+'.join(sorted({
                c['source'] for c in env.contacts if abs(c['time'] - collision_time) < 1e-7}))
            intervals = list(env.maneuver_intervals)
            if env.active_maneuver_start is not None:
                intervals.append([env.active_maneuver_start, env.sim_time])
            row['maneuver_at_impact'] = any(a <= collision_time <= b for a, b in intervals)
            seen = [h['time'] for h in history if partner in h['selected_ids'] and h['time'] <= collision_time]
            if seen:
                row['first_selected_lead_seconds'] = collision_time - min(seen)
            target_time = collision_time - lead
            available = [h for h in history if h['time'] <= target_time + 1e-8]
            row['reason'] = 'short_history'
            if available:
                h = available[-1]
                age = target_time - h['time']
                row.update(sample_time=h['time'], sample_age=age)
                row['reason'] = 'stale_sample'
                if age <= 1 / env.unwrapped.config['policy_frequency'] + 1e-7:
                    row.update(eligible=True, candidate=partner in h['candidate_ids'],
                               selected=partner in h['selected_ids'], reason='ok')
        rows.append(row)
    return rows


def episode_rollout(env, policy, scenario_seed, decision_sink=None):
    obs, _ = env.reset(seed=int(scenario_seed))
    done, total_return, requests = False, 0.0, 0
    history = []
    candidate_steps = selected_steps = approach_steps = approach_selected = 0
    while not done:
        snapshot = env.decision_snapshot()
        action = int(policy(obs))
        snapshot['action'] = action
        history.append(snapshot)
        if decision_sink:
            decision_sink(snapshot)
        candidate_steps += len(snapshot['candidate_ids'])
        selected_steps += len(snapshot['selected_ids'])
        # Predefined descriptive coverage group, not future collision labels.
        approach = {c.uid for c in env.candidates
                    if abs(c.lane_delta) <= 1 and abs(c.dx) <= 60 and closing_speed(c) >= 5}
        approach_steps += len(approach)
        approach_selected += len(approach & set(snapshot['selected_ids']))
        requests += int(action in (0, 2))
        obs, reward, terminated, truncated, _ = env.step(action)
        total_return += reward
        done = terminated or truncated
    crashed = bool(env.unwrapped.vehicle.crashed)
    collision_time, partner_id = env.first_collision()
    row = {
        'scenario_seed': int(scenario_seed), 'collision': int(crashed),
        'completion': int(truncated and not terminated and not crashed),
        'terminated': int(terminated), 'truncated': int(truncated),
        'progress_m': float(env.unwrapped.vehicle.position[0] - env.start_x),
        'duration_s': env.sim_time,
        'avg_speed_mps': env.speed_integral / max(env.sim_time, 1e-9),
        'lane_crossings': env.lane_crossings,
        'lane_changes_per_min': 60 * env.lane_crossings / max(env.sim_time, 1e-9),
        'lane_change_requests': requests, 'return': float(total_return),
        'candidate_vehicle_steps': candidate_steps, 'selected_vehicle_steps': selected_steps,
        'approach_vehicle_steps': approach_steps, 'approach_selected_steps': approach_selected,
        'collision_time': collision_time, 'partner_id': partner_id,
        'collision_source': '+'.join(sorted({c['source'] for c in env.contacts
            if collision_time is not None and abs(c['time'] - collision_time) < 1e-7})) or None,
        'lane_events': env.lane_events, 'maneuver_intervals': env.maneuver_intervals +
            ([[env.active_maneuver_start, env.sim_time]] if env.active_maneuver_start is not None else []),
    }
    return row, collision_diagnostics(env, history)


def evaluate_policy(network, method, seeds, density=1.0, sensor=SENSOR,
                    env_config=None, log_path=None, diagnostics=True):
    env = make_env(method, density, sensor, env_config)
    rows, event_rows = [], []
    sink = gzip.open(log_path, 'wt') if log_path and diagnostics else None
    try:
        for episode_idx, scenario_seed in enumerate(seeds):
            def write_decision(snapshot):
                sink.write(json.dumps(dict(snapshot, episode=episode_idx,
                                           scenario_seed=int(scenario_seed))) + '\n')
            row, events = episode_rollout(
                env, lambda obs: greedy_action(network, obs), scenario_seed,
                write_decision if sink else None)
            rows.append(dict(row, episode=episode_idx))
            event_rows.extend(dict(e, episode=episode_idx, scenario_seed=int(scenario_seed)) for e in events)
    finally:
        if sink:
            sink.close()
        env.close()
    return pd.DataFrame(rows), pd.DataFrame(event_rows)


# ---- 12. Bootstrapping and instrumentation checks ----
def run_learning_checks():
    # With constant next Q=2, terminated target=1; truncated target=1+gamma*2.
    class ConstantQ(nn.Module):
        def forward(self, x):
            return torch.full((len(x), 5), 2.0, device=x.device)
    y = bellman_targets(ConstantQ(), torch.ones(2, device=DEVICE),
                        torch.zeros((2, 25), device=DEVICE),
                        torch.tensor([1., 0.], device=DEVICE), 0.99)
    assert torch.allclose(y, torch.tensor([1., 2.98], device=DEVICE))
    replay = ReplayBuffer(3, 25, 1)
    for i in range(5):
        replay.add(np.full(25, i, np.float32), 1, 0.1, np.full(25, i+1, np.float32), False)
    assert replay.size == 3 and set(replay.obs[:, 0]) == {2, 3, 4}
    # Forced overlap tests the original handler plus diagnostic hook.
    env = make_env()
    env.reset(seed=5)
    base = env.unwrapped
    partner = base.road.vehicles[1]
    partner.position = base.vehicle.position.copy()
    base.vehicle.handle_collisions(partner, 0.1)
    assert base.vehicle.crashed and partner.crashed
    assert env.first_collision()[1] == env.ids[id(partner)]
    env.close()
    # Predicted impact alone is not a collision; applying it may cause a crash.
    env = make_env()
    env.reset(seed=5)
    ego, partner = env.unwrapped.vehicle, env.unwrapped.road.vehicles[1]
    ego.position = np.array([100.0, 4.0])
    ego.heading, ego.speed = 0.0, 30.0
    partner.position = np.array([106.0, 4.0])
    partner.heading, partner.speed = 0.0, 10.0
    ego.handle_collisions(partner, 0.1)
    assert ego.impact is not None and not ego.crashed
    assert env.first_collision() == (None, None)
    ego.step(0.1)
    assert ego.crashed and env.first_collision()[1] == env.ids[id(partner)]
    assert env.contacts[0]['source'] == 'applied_impact'
    env.close()
    # Hooks must preserve physical trajectories and random state.
    raw = gym.make('highway-fast-v0', config=copy.deepcopy(ENV_CONFIG))
    wrapped = make_env()
    raw.reset(seed=314)
    wrapped.reset(seed=314)
    for action in [1, 3, 0, 1, 2, 4, 1, 1]:
        _, r1, t1, u1, _ = raw.step(action)
        _, r2, t2, u2, _ = wrapped.step(action)
        assert (r1, t1, u1) == (r2, t2, u2)
        for a, b in zip(raw.unwrapped.road.vehicles, wrapped.unwrapped.road.vehicles):
            assert np.array_equal(a.position, b.position) and a.crashed == b.crashed
        assert raw.unwrapped.np_random.bit_generator.state == wrapped.unwrapped.np_random.bit_generator.state
        if t1 or u1:
            break
    raw.close()
    wrapped.close()
    print('Bellman masks, replay, collision attribution, and unchanged-dynamics checks passed.')


# ---- 13. Training and checkpoints ----
def save_checkpoint(path, online, cfg, method, seed, sensor, env_config, step, validation):
    # Inference checkpoint: only plain dictionaries, tensors, and scalar metadata.
    checkpoint = {
        'state_dict': online.state_dict(), 'train_config': asdict(cfg),
        'sensor_config': asdict(sensor), 'env_config': env_config,
        'method': method, 'seed': int(seed), 'step': int(step),
        'validation': validation, 'versions': VERSIONS,
    }
    temporary = Path(str(path) + '.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_policy(path):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    sensor = SensorConfig(**checkpoint['sensor_config'])
    net = QNetwork(5 * (sensor.slots + 1), 5, checkpoint['train_config']['hidden_size']).to(DEVICE)
    net.load_state_dict(checkpoint['state_dict'])
    net.eval()
    return net, checkpoint


def train_dqn(method, seed, cfg, run_dir, sensor=SENSOR, env_config=None, restart_incomplete=False):
    run_dir = Path(run_dir)
    env_config = copy.deepcopy(ENV_CONFIG if env_config is None else env_config)
    run_config = {'method': method, 'seed': seed, 'train': asdict(cfg),
                  'sensor': asdict(sensor), 'environment': env_config}
    if run_dir.exists():
        previous = json.loads((run_dir / 'config.json').read_text()) if (run_dir / 'config.json').exists() else None
        if previous == run_config and (run_dir / 'complete.json').exists():
            print('Reusing completed run:', run_dir.name)
            return run_dir / 'best.pt'
        if previous != run_config:
            raise FileExistsError(f'{run_dir} has different settings. Use a fresh --experiment-id.')
        if not restart_incomplete:
            raise FileExistsError(f'{run_dir} is incomplete. Pass --restart-incomplete '
                                  'to preserve that attempt and retrain this run from scratch.')
        archive = run_dir.with_name(f'_interrupted_{run_dir.name}_{time.time_ns()}')
        run_dir.rename(archive)
        print('Preserved interrupted attempt:', archive.name)
    run_dir.mkdir(parents=True)
    write_json(run_dir / 'config.json', run_config)
    write_json(run_dir / 'versions.json', VERSIONS)
    assert cfg.total_steps > cfg.warmup_steps >= cfg.batch_size
    assert cfg.train_every > 0 and cfg.validation_every > 0 and cfg.target_every > 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    # Distinct streams prevent validation/replay/exploration from changing reset seeds.
    explore_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    scenario_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    replay = ReplayBuffer(cfg.buffer_size, 5 * (sensor.slots + 1),
                          np.random.SeedSequence([seed, 3]))
    env = make_env(method, env_config['vehicles_density'], sensor, env_config)
    online = QNetwork(env.observation_space.shape[0], env.action_space.n, cfg.hidden_size).to(DEVICE)
    target = copy.deepcopy(online).eval()
    target.requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.learning_rate)
    validation_seeds = list(range(1_000_000_000, 1_000_000_000 + cfg.validation_episodes))
    obs, _ = env.reset(seed=int(scenario_rng.integers(0, 1_000_000_000)))
    episode_return = 0.0
    episode_length = 0
    best_key = (-math.inf, -math.inf)
    episodes, validations, losses = [], [], []
    started = time.perf_counter()
    updates = 0
    try:
        for step in range(1, cfg.total_steps + 1):
            epsilon = epsilon_at(step - 1, cfg)
            if explore_rng.random() < epsilon:
                action = int(explore_rng.integers(env.action_space.n))
            else:
                action = greedy_action(online, obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            # Store the final observation BEFORE reset. Only true termination masks bootstrap.
            replay.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            episode_return += reward
            episode_length += 1
            if step >= cfg.warmup_steps and step % cfg.train_every == 0:
                loss = dqn_update(online, target, optimizer, replay, cfg)
                updates += 1
                losses.append({'step': step, 'loss': loss, 'epsilon': epsilon})
            if step % cfg.target_every == 0:
                target.load_state_dict(online.state_dict())
            if terminated or truncated:
                episodes.append({'step': step, 'episode': len(episodes),
                                 'return': episode_return, 'length': episode_length,
                                 'collision': int(env.unwrapped.vehicle.crashed), 'epsilon': epsilon})
                obs, _ = env.reset(seed=int(scenario_rng.integers(0, 1_000_000_000)))
                episode_return, episode_length = 0.0, 0
            if step % cfg.validation_every == 0 or step == cfg.total_steps:
                val, _ = evaluate_policy(online, method, validation_seeds,
                                         env_config['vehicles_density'], sensor, env_config,
                                         diagnostics=False)
                metrics = {'collision_rate': float(val.collision.mean()),
                           'progress_m': float(val.progress_m.mean()),
                           'return': float(val['return'].mean())}
                validations.append(dict(step=step, **metrics))
                # Same frozen rule for every method: minimize collisions, break ties by progress.
                key = (-metrics['collision_rate'], metrics['progress_m'])
                if key > best_key:
                    best_key = key
                    save_checkpoint(run_dir / 'best.pt', online, cfg, method, seed,
                                    sensor, env_config, step, metrics)
                save_checkpoint(run_dir / 'last.pt', online, cfg, method, seed,
                                sensor, env_config, step, metrics)
                pd.DataFrame(episodes).to_csv(run_dir / 'training_episodes.csv', index=False)
                pd.DataFrame(losses).to_csv(run_dir / 'losses.csv', index=False)
                pd.DataFrame(validations).to_csv(run_dir / 'validation.csv', index=False)
                print(f'{method} seed={seed} step={step:,}/{cfg.total_steps:,} '
                      f'val collision={metrics["collision_rate"]:.2f} '
                      f'progress={metrics["progress_m"]:.0f}m '
                      f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
    finally:
        env.close()
    write_json(run_dir / 'complete.json', {'steps': cfg.total_steps, 'updates': updates,
                                         'elapsed_s': time.perf_counter()-started})
    return run_dir / 'best.pt'


# ---- 14. Mode and output folder (notebook cell 28 as a function) ----
def prepare_experiment(mode, output_root, experiment_id=EXPERIMENT_ID, allow_full=False):
    """Returns (experiment_dir, train_config, train_seeds, eval_seeds, split)."""
    train_config, train_seeds, eval_episodes = training_preset(mode)
    if mode == 'full' and not allow_full:
        raise ValueError('Review pilot results, freeze constants, then pass --allow-full.')
    experiment_dir = Path(output_root) / experiment_id / mode
    experiment_dir.mkdir(parents=True, exist_ok=True)
    split = 'test' if mode == 'full' else 'development'
    eval_seeds = list(range(2_000_000_000 if split == 'test' else 1_000_100_000,
                            (2_000_000_000 if split == 'test' else 1_000_100_000) + eval_episodes))
    specification = {
        'mode': mode, 'methods': METHODS, 'training_seeds': train_seeds,
        'train': asdict(train_config), 'sensor': asdict(SENSOR), 'environment': ENV_CONFIG,
        'densities': DENSITIES, 'evaluation_split': split, 'evaluation_seeds': eval_seeds,
        'checkpoint_rule': 'minimum validation collision rate, then maximum progress; earliest exact tie',
    }
    specification = json.loads(json.dumps(specification))
    spec_path = experiment_dir / 'experiment.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != specification:
        raise ValueError('Existing experiment settings differ. Use a new --experiment-id.')
    write_json(spec_path, specification)
    write_json(experiment_dir / 'versions.json', VERSIONS)
    print('Mode:', mode, '| training steps:', len(METHODS) * len(train_seeds) * train_config.total_steps)
    print('Evaluation:', split, '| episodes per model per density:', eval_episodes)
    print('Output:', experiment_dir)
    return experiment_dir, train_config, train_seeds, eval_seeds, split


# ---- 16. Evaluate each selected checkpoint at three densities ----
def checkpoint_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_checkpoint_density(method, train_seed, checkpoint_path, density_name, density_value,
                                experiment_dir, seeds, split):
    """One (checkpoint, density) unit of the notebook's evaluation loop."""
    network, ckpt = load_policy(checkpoint_path)
    sensor = SensorConfig(**ckpt['sensor_config'])
    out = Path(experiment_dir) / f'{method}_seed{train_seed}' / f'{split}_{density_name}'
    out.mkdir(exist_ok=True)
    manifest = {'checkpoint_sha256': checkpoint_sha256(checkpoint_path),
                'seeds': [int(s) for s in seeds], 'density': density_value, 'split': split}
    finished = out / 'evaluation_complete.json'
    if finished.exists():
        if json.loads(finished.read_text()) != manifest:
            raise ValueError(f'Evaluation settings changed in {out}; use a new experiment ID.')
        print('Reusing evaluation:', out.name, method, train_seed)
        episodes = pd.read_csv(out / 'episodes.csv')
        event_file = out / 'collision_events.csv'
        events = pd.read_csv(event_file) if event_file.stat().st_size > 1 else pd.DataFrame()
    else:
        episodes, events = evaluate_policy(
            network, method, seeds, density_value, sensor, ckpt['env_config'],
            log_path=out / 'decisions.jsonl.gz')
        # Store lists as explicit JSON in tabular output.
        for col in ['lane_events', 'maneuver_intervals']:
            episodes[col] = episodes[col].map(json.dumps)
        episodes.to_csv(out / 'episodes.csv', index=False)
        events.to_csv(out / 'collision_events.csv', index=False)
        write_json(finished, manifest)
    labels = {'method': method, 'train_seed': train_seed,
              'density': density_name, 'density_value': density_value, 'split': split}
    print(method, train_seed, density_name, 'collision rate:',
          round(episodes.collision.mean(), 3), flush=True)
    return episodes.assign(**labels), (events.assign(**labels) if len(events) else None)


def run_experiment_evaluation(checkpoints, experiment_dir, seeds, split, map_fn=map):
    """map_fn may be Executor.map; results keep the notebook's checkpoint x density order."""
    jobs = [(method, train_seed, str(path), density_name, density_value,
             str(experiment_dir), list(seeds), split)
            for (method, train_seed), path in checkpoints.items()
            for density_name, density_value in DENSITIES.items()]
    results = list(map_fn(evaluate_checkpoint_density, *zip(*jobs)))
    all_episodes = [episodes for episodes, _ in results]
    all_events = [events for _, events in results if events is not None]
    episodes = pd.concat(all_episodes, ignore_index=True)
    events = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    episodes.to_csv(Path(experiment_dir) / 'all_episodes.csv', index=False)
    events.to_csv(Path(experiment_dir) / 'all_collision_events.csv', index=False)
    return episodes, events


# ---- 17. Summaries across independently trained agents ----
def summarize_results(episodes):
    # Every row here represents ONE independently trained policy at ONE density.
    result = episodes.groupby(['method', 'train_seed', 'density', 'density_value'], as_index=False).agg(
        episodes=('collision', 'size'), collision_rate=('collision', 'mean'),
        completion_rate=('completion', 'mean'), progress_m=('progress_m', 'mean'),
        avg_speed_mps=('avg_speed_mps', 'mean'),
        lane_changes_per_min=('lane_changes_per_min', 'mean'),
        episode_return=('return', 'mean'),
        approach_vehicle_steps=('approach_vehicle_steps', 'sum'),
        approach_selected_steps=('approach_selected_steps', 'sum'))
    result['approach_selection_fraction'] = result.approach_selected_steps / result.approach_vehicle_steps.replace(0, np.nan)
    return result


def summarize_partner_coverage(events):
    if events.empty:
        return pd.DataFrame()
    events = events.copy()
    events['in_pool'] = events['eligible'] & events['candidate'].eq(True)
    events['observed'] = events['eligible'] & events['selected'].eq(True)
    result = events.groupby(['method', 'train_seed', 'density', 'lead_seconds'], as_index=False).agg(
        collision_events=('known_partner', 'size'), known_partner=('known_partner', 'sum'),
        eligible_history=('eligible', 'sum'), candidate_in_range=('in_pool', 'sum'),
        partner_selected=('observed', 'sum'))
    result['unknown_partner'] = result.collision_events - result.known_partner
    result['candidate_excluded'] = result.eligible_history - result.candidate_in_range
    result['selector_excluded'] = result.candidate_in_range - result.partner_selected
    result['selected_given_in_range'] = result.partner_selected / result.candidate_in_range.replace(0, np.nan)
    return result


def plot_outcomes(per_run, directory, mode, split):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = dict(zip(METHODS, ['#3165ac', '#138a50', '#b26319']))
    for method in METHODS:
        subset = per_run[per_run.method == method]
        for ax, metric in zip(axes, ['collision_rate', 'progress_m']):
            means = subset.groupby('density_value')[metric].mean().sort_index()
            ax.plot(means.index, means.values, marker='o', label=method, color=colors[method])
            for seed, run in subset.groupby('train_seed'):
                run = run.sort_values('density_value')
                ax.plot(run.density_value, run[metric], alpha=0.3, color=colors[method], lw=0.9)
            ax.set_xlabel('Traffic density multiplier')
            ax.grid(alpha=0.2)
    axes[0].set(ylabel='Episode collision rate', ylim=(-0.03, 1.03))
    axes[1].set_ylabel('Mean longitudinal progress (m)')
    axes[1].legend(fontsize=8)
    fig.suptitle(f'{mode.upper()} / {split}: bold = mean across training runs; thin = individual run')
    fig.tight_layout()
    path = Path(directory) / 'collision_and_progress.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


# ---- 18. Is training learning? (notebook cell 36 as a function) ----
def plot_training_curves(checkpoints, directory):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for (method, seed), path in checkpoints.items():
        path = Path(path)
        episodes = pd.read_csv(path.parent / 'training_episodes.csv')
        val = pd.read_csv(path.parent / 'validation.csv')
        axes[0].plot(episodes.step, episodes['return'].rolling(20, min_periods=1).mean(),
                     label=f'{method}/{seed}')
        axes[1].plot(val.step, val.collision_rate, marker='o', label=f'{method}/{seed}')
    axes[0].set(xlabel='Environment decisions', ylabel='Training return (20-episode moving mean)')
    axes[1].set(xlabel='Environment decisions', ylabel='Validation collision rate', ylim=(-0.03, 1.03))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path = Path(directory) / 'training_curves.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


# ---- 19. Saved policy with selected vehicles highlighted ----
def highlighted_frame(env):
    selected = {c.uid for c in env.selected}
    previous_colors = []
    for v in env.unwrapped.road.vehicles:
        previous_colors.append((v, hasattr(v, 'color'), getattr(v, 'color', None)))
        v.color = ((38, 105, 201) if v is env.unwrapped.vehicle else
                   (19, 138, 80) if env.ids[id(v)] in selected else (168, 173, 181))
    try:
        return render_frame(env).copy()
    finally:
        for v, had_color, color in previous_colors:
            if had_color:
                v.color = color
            else:
                del v.color


def record_episode(path, method='nearest', seed=42, checkpoint=None, density=1.0):
    network, ckpt = load_policy(checkpoint) if checkpoint else (None, None)
    if ckpt and ckpt['method'] != method:
        raise ValueError('Use the checkpoint with its own observation selector')
    env = make_env(method, density,
                   SensorConfig(**ckpt['sensor_config']) if ckpt else SENSOR,
                   ckpt['env_config'] if ckpt else None, render=True)
    rng = np.random.default_rng(12345)
    obs, _ = env.reset(seed=seed)
    try:
        with imageio.get_writer(path, fps=env.unwrapped.config['policy_frequency'], macro_block_size=2) as writer:
            writer.append_data(highlighted_frame(env))
            while True:
                action = greedy_action(network, obs) if network else int(rng.integers(env.action_space.n))
                obs, _, terminated, truncated, _ = env.step(action)
                writer.append_data(highlighted_frame(env))
                if terminated or truncated:
                    break
    finally:
        env.close()
    return Path(path)


# ---- 20. Inspect a failure history ----
def load_decisions(path, scenario_seed):
    with gzip.open(path, 'rt') as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        return [row for row in rows if int(row['scenario_seed']) == int(scenario_seed)]


def inspect_episode(experiment_dir, split, episodes, method, train_seed, density_name,
                    scenario_seed, lead_seconds=1.0, out_path=None):
    """Saves the scene plot to out_path (and its candidate table as .csv); returns the table."""
    out = Path(experiment_dir) / f'{method}_seed{train_seed}' / f'{split}_{density_name}'
    history = load_decisions(out / 'decisions.jsonl.gz', scenario_seed)
    ep = episodes[(episodes.method == method) & (episodes.train_seed == train_seed) &
                  (episodes.density == density_name) & (episodes.scenario_seed == scenario_seed)]
    if ep.empty or not history:
        raise ValueError('No matching episode')
    print(ep[['collision', 'progress_m', 'partner_id', 'collision_time', 'lane_events']].to_string())
    event_time = ep.iloc[0].collision_time
    target = float(event_time) - lead_seconds if pd.notna(event_time) else history[-1]['time']
    available = [h for h in history if h['time'] <= target + 1e-8]
    if not available:
        print('Episode too short for this lead time.')
        return None
    snapshot = available[-1]
    fig, ax = plt.subplots(figsize=(13, 3))
    plot_scene(ax, snapshot, method)
    ax.set_xlabel(f'Relative x (m), decision time {snapshot["time"]:.1f}s; action {snapshot["action"]}')
    fig.tight_layout()
    table = pd.DataFrame(snapshot['candidates'])
    if out_path is not None:
        out_path = Path(out_path)
        fig.savefig(out_path, dpi=180)
        table.to_csv(out_path.with_suffix('.csv'), index=False)
    plt.close(fig)
    return table
