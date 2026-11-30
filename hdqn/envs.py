"""Environment configuration and observation preprocessing (proposal role B)."""
import copy
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import highway_env  # noqa: F401  (registers environments)
import numpy as np

ENV_ID = "highway-fast-v0"
N_ACTIONS = 5
ACTIONS = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
FEATURES = ["presence", "x", "y", "vx", "vy"]
N_SLOTS = 5
OBS_SIZE = N_SLOTS * len(FEATURES)

# highway-fast-v0 defaults, pinned so a library upgrade cannot change them silently.
BASE_CONFIG = {
    "observation": {"type": "Kinematics", "vehicles_count": N_SLOTS, "features": FEATURES,
                    "absolute": False, "normalize": True, "clip": True,
                    "see_behind": False, "order": "sorted"},
    "action": {"type": "DiscreteMetaAction"},
    "lanes_count": 3, "vehicles_count": 20, "controlled_vehicles": 1,
    "duration": 30, "simulation_frequency": 5, "policy_frequency": 1,
    "ego_spacing": 1.5, "vehicles_density": 1.0,
    "collision_reward": -1.0, "right_lane_reward": 0.1, "high_speed_reward": 0.4,
    "lane_change_reward": 0.0, "reward_speed_range": [20, 30],
    "normalize_reward": True, "offroad_terminal": False,
}
DEFAULT_COLLISION_REWARD = -1.0
DENSITIES = {"light": 0.6, "moderate": 1.0, "dense": 1.5}
TRAIN_DENSITY = "moderate"

# Normalisation ranges used by Kinematics (needed to decode observations).
X_RANGE, Y_RANGE, V_RANGE = 200.0, 12.0, 80.0
LANE_WIDTH = 4.0
VEHICLE_LENGTH = 5.0

# Disjoint scenario-seed ranges.
TRAIN_SEED_HIGH = 1_000_000_000
VALIDATION_SEED0 = 1_000_000_000
DEVELOPMENT_SEED0 = 1_000_100_000
TEST_SEED0 = 2_000_000_000


def seeds(split, n):
    start = {"validation": VALIDATION_SEED0, "development": DEVELOPMENT_SEED0,
             "test": TEST_SEED0}[split]
    return list(range(start, start + n))


def normalize_target_speeds(speeds):
    """MDPVehicle requires a finite, nonnegative, uniformly spaced speed grid."""
    if speeds is None:
        return None
    values = np.asarray(speeds, dtype=float)
    if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
            or values[0] < 0 or not (np.diff(values) > 0).all()
            or not np.allclose(np.diff(values), np.diff(values)[0])):
        raise ValueError("target_speeds must be a finite, increasing, uniformly spaced nonnegative grid")
    return tuple(float(v) for v in values)


def env_config(density="moderate", collision_reward=DEFAULT_COLLISION_REWARD, *, target_speeds=None):
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["vehicles_density"] = float(DENSITIES[density] if isinstance(density, str) else density)
    cfg["collision_reward"] = float(collision_reward)
    if target_speeds is not None:
        cfg["action"]["target_speeds"] = list(normalize_target_speeds(target_speeds))
    return cfg


class FlatKinematics(gym.ObservationWrapper):
    """Flatten the 5x5 Kinematics array to 25 float32 values.

    The ego row's x is an absolute road position (clipped to 1 after 200 m), so it is
    zeroed; every other feature is the library's normalised value.
    """

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)

    def observation(self, obs):
        obs = np.array(obs, dtype=np.float32, copy=True)
        obs[0, 1] = 0.0
        return obs.reshape(-1)


def make_env(density="moderate", collision_reward=DEFAULT_COLLISION_REWARD, render=False, *, target_speeds=None):
    env = gym.make(ENV_ID, config=env_config(density, collision_reward, target_speeds=target_speeds),
                   render_mode="rgb_array" if render else None)
    return FlatKinematics(env)


def decode(obs):
    """Flat observation -> (5, 5) array in SI units: presence, dx, dy, dvx, dvy.

    Row 0 is the ego with absolute y / vx / vy (x zeroed); rows 1-4 are relative to the ego.
    Clipped values saturate at the range limits.
    """
    o = np.asarray(obs, dtype=np.float64).reshape(N_SLOTS, len(FEATURES)).copy()
    o[:, 1] *= X_RANGE
    o[:, 2] *= Y_RANGE
    o[:, 3:5] *= V_RANGE
    return o
