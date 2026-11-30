"""Persistent CPU workers for deterministic, seed-ordered checkpoint validation.

Only independent evaluation episodes are parallelized. Training transitions,
updates, validation seeds and checkpoint selection keep their original order.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from math import ceil

import numpy as np
import pandas as pd
import torch


def _init_worker():
    torch.set_num_threads(1)


def _evaluate_chunk(snapshot, seeds, density, collision_reward):
    from .dqn import DQNPolicy, QNetwork
    from .evaluate import run_episodes
    net = QNetwork(hidden=snapshot["hidden"])
    net.load_state_dict({key: torch.from_numpy(value) for key, value in snapshot["weights"].items()})
    policy = DQNPolicy(net.eval(), target_speeds=snapshot["target_speeds"])
    return run_episodes(policy, seeds, density, collision_reward)


class ParallelValidation:
    def __init__(self, workers):
        self.workers = workers
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=_init_worker)

    def run(self, policy, seeds, densities, collision_reward):
        hidden = tuple(layer.out_features for layer in policy.net.layers if isinstance(layer, torch.nn.Linear))[:-1]
        snapshot = {"weights": {k: v.detach().cpu().numpy().copy()
                                 for k, v in policy.net.state_dict().items()},
                    "hidden": hidden, "target_speeds": policy.target_speeds}
        shards = min(len(seeds), max(1, ceil(self.workers / len(densities))))
        chunks = [list(chunk) for chunk in np.array_split(seeds, shards)]
        futures = [[self.pool.submit(_evaluate_chunk, snapshot, chunk, density, collision_reward)
                    for chunk in chunks] for density in densities]
        frames = []
        for group in futures:
            frame = pd.concat([future.result() for future in group], ignore_index=True)
            frame["episode"] = range(len(frame))
            frames.append(frame)
        return frames

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
