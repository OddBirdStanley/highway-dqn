"""DQN: Q-network, replay buffer, target network, training loop (proposal role A)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DQNConfig:
    """All learning hyperparameters; values set after the pilot."""


class QNetwork:
    """25 -> 128 -> 128 -> 5 MLP, ReLU, unbounded Q-values."""


class ReplayBuffer:
    """Fixed-capacity ring buffer of (obs, action, reward, next_obs, terminated)."""


class DQNPolicy:
    """Greedy policy over a QNetwork (exploration disabled)."""


def train(cfg, seed, collision_reward, out_dir):
    raise NotImplementedError


def load_policy(path):
    raise NotImplementedError
