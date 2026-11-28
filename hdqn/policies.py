"""Random and rule-based baseline policies (proposal role B)."""
import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import envs

IDLE, FASTER, SLOWER = 1, 3, 4


class RandomPolicy:
    """Uniform random action; reproducible from `seed` (re-seeded per episode via reset)."""
    name = "random"

    def __init__(self, seed=0):
        self.seed = int(seed)
        self.rng = np.random.default_rng([self.seed])

    def reset(self, seed=None):
        key = [self.seed] if seed is None else [self.seed, int(seed)]
        self.rng = np.random.default_rng(key)

    def act(self, obs):
        return int(self.rng.integers(envs.N_ACTIONS))


@dataclass(frozen=True)
class RuleParams:
    """Thresholds for the lane-keeping, gap-ahead speed controller."""
    min_gap_m: float = 8.0       # floor of the safe bumper gap
    min_headway_s: float = 1.2   # slow down below speed * this
    max_headway_s: float = 3.0   # speed up above speed * this (or no leader)
    ttc_s: float = 4.0           # slow down if time-to-collision is below this


class RuleBasedPolicy:
    """Never changes lane; FASTER / IDLE / SLOWER from the observed gap to the leader."""
    name = "rule_based"

    def __init__(self, params=None):
        self.params = params or RuleParams()

    def reset(self, seed=None):
        pass

    def act(self, obs):
        p = self.params
        o = envs.decode(obs)
        speed = o[0, 3]
        gap = closing = None
        for row in o[1:]:  # sorted by distance: first match is the nearest
            if row[0] > 0.5 and row[1] > 0 and abs(row[2]) < envs.LANE_WIDTH / 2:
                gap, closing = row[1] - envs.VEHICLE_LENGTH, -row[3]
                break
        if gap is None:
            return FASTER
        if gap < max(p.min_gap_m, speed * p.min_headway_s):
            return SLOWER
        if closing > 0 and gap / closing < p.ttc_s:
            return SLOWER
        if gap > speed * p.max_headway_s:
            return FASTER
        return IDLE


GRID = {
    "min_gap_m": (6.0, 10.0),
    "min_headway_s": (0.8, 1.2, 1.6),
    "max_headway_s": (2.0, 3.0),
    "ttc_s": (3.0, 5.0),
}


def _default_run(policy, seeds, density):
    from . import evaluate
    return evaluate.run_episodes(policy, seeds, density=density, collision_reward=-1.0)


def _eval_combo(args):
    """Top-level (picklable) worker: evaluate one parameter combination."""
    params, seeds, density, run_fn = args
    run = run_fn or (lambda pol, s: _default_run(pol, s, density))
    df = run(RuleBasedPolicy(params), seeds)
    row = asdict(params)
    row.update(return_mean=float(df["return"].mean()),
               collision_rate=float(df["collision"].mean()),
               distance_m=float(df["distance_m"].mean()),
               avg_speed_mps=float(df["avg_speed_mps"].mean()))
    return row


def tune_rule_based(n_episodes=50, density="moderate", n_jobs=1, run_fn=None):
    """Grid-search RuleParams on validation seeds; return (best params, results DataFrame).

    `run_fn(policy, seeds) -> DataFrame` defaults to evaluate.run_episodes. Best = highest
    mean return, ties broken by lower collision rate (then grid order).
    """
    seeds = envs.seeds("validation", n_episodes)
    keys = list(GRID)
    combos = [RuleParams(**dict(zip(keys, v))) for v in itertools.product(*GRID.values())]
    jobs = [(c, seeds, density, run_fn) for c in combos]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
            rows = list(ex.map(_eval_combo, jobs))
    else:
        rows = [_eval_combo(j) for j in jobs]
    table = pd.DataFrame(rows)
    order = table.sort_values(["return_mean", "collision_rate"], ascending=[False, True],
                              kind="stable")
    best = order.iloc[0]
    return RuleParams(**{k: float(best[k]) for k in keys}), table
