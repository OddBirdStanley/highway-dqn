"""Rollouts, per-episode metrics, step logs (proposal role C)."""


def run_episode(env, policy, scenario_seed, log_steps=False):
    raise NotImplementedError


def run_episodes(policy, seeds, density="moderate", collision_reward=-1.0, log_path=None):
    raise NotImplementedError


def summarize(df, by):
    raise NotImplementedError
