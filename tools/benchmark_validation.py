"""Compare serial and persistent-worker validation on an existing checkpoint."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from hdqn import dqn, envs, evaluate
from hdqn.validation import ParallelValidation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/density/mixed/seed0/best.pt"))
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--workers", type=int, nargs="+", default=[3])
    parser.add_argument("--output", type=Path, default=Path("runs/scratch/validation_benchmark.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = dqn.load_policy(args.checkpoint)
    seeds, densities = envs.seeds("validation", args.episodes), list(envs.DENSITIES)
    started = perf_counter()
    reference = [evaluate.run_episodes(policy, seeds, density, -1) for density in densities]
    serial_s = perf_counter() - started
    results = {"checkpoint": str(args.checkpoint), "episodes_per_density": args.episodes,
               "serial_s": serial_s, "parallel": []}
    print(f"Serial: {serial_s:.2f} s", flush=True)
    for workers in args.workers:
        started = perf_counter()
        with ParallelValidation(workers) as pool:
            first = pool.run(policy, seeds, densities, -1)
            cold_s = perf_counter() - started
            started = perf_counter()
            warm = pool.run(policy, seeds, densities, -1)
            warm_s = perf_counter() - started
        for expected, actual, again in zip(reference, first, warm):
            pd.testing.assert_frame_equal(expected, actual, check_exact=True)
            pd.testing.assert_frame_equal(expected, again, check_exact=True)
        entry = dict(workers=workers, cold_s=cold_s, warm_s=warm_s, speedup=serial_s/warm_s,
                     exact_episode_match=True)
        results["parallel"].append(entry)
        print(json.dumps(entry), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
