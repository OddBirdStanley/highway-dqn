"""Random and rule-based baseline policies (proposal role B)."""
from dataclasses import dataclass


class RandomPolicy:
    """Uniform random action; reproducible from `seed` (re-seeded per episode via reset)."""

    def __init__(self, seed=0):
        raise NotImplementedError

    def reset(self, seed=None):
        raise NotImplementedError

    def act(self, obs):
        raise NotImplementedError


@dataclass(frozen=True)
class RuleParams:
    """Thresholds for the lane-keeping, gap-ahead speed controller."""


class RuleBasedPolicy:
    """Never changes lane; FASTER / IDLE / SLOWER from the observed gap to the leader."""

    def __init__(self, params=None):
        raise NotImplementedError

    def reset(self, seed=None):
        raise NotImplementedError

    def act(self, obs):
        raise NotImplementedError


def tune_rule_based(n_episodes=50, density="moderate"):
    """Grid-search RuleParams on validation seeds; return (best params, results DataFrame)."""
    raise NotImplementedError
