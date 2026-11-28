"""CLI for the vehicle-selection appendix study.

    python3 -m appendix.vehicle_selection.run --mode smoke|pilot|full \
        --out appendix/vehicle_selection/results --jobs N [--allow-full]

Runs the self-checks, trains every (method, seed) of the preset in parallel,
evaluates every checkpoint x density in parallel, and writes the notebook's
tables, figures and example video under <out>/<experiment-id>/<mode>/.
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')  # files only; no GUI backend

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor

DEFAULT_OUT = 'appendix/vehicle_selection/results'


def init_worker():
    import torch
    torch.set_num_threads(1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='python3 -m appendix.vehicle_selection.run',
                                description=__doc__.split('\n\n')[0])
    p.add_argument('--mode', choices=('smoke', 'pilot', 'full'), required=True)
    p.add_argument('--out', default=DEFAULT_OUT, help='output root (notebook OUTPUT_ROOT)')
    p.add_argument('--jobs', type=int, default=1, help='worker processes (1 = in-process)')
    p.add_argument('--experiment-id', default=None, help='default: vehicle_selection_v1')
    p.add_argument('--allow-full', action='store_true',
                   help='required for --mode full (notebook ALLOW_FULL_TRAINING)')
    p.add_argument('--restart-incomplete', action='store_true',
                   help='archive and retrain incomplete matching runs (notebook RESTART_INCOMPLETE_RUNS)')
    p.add_argument('--skip-evaluation', action='store_true',
                   help='train only (notebook RUN_EVALUATION=False)')
    p.add_argument('--video-method', default='risk', help='notebook VIDEO_METHOD')
    args = p.parse_args(argv)
    if args.mode == 'full' and not args.allow_full:
        p.error('full mode trains nine long runs: review pilot results, then pass --allow-full')
    if args.jobs < 1:
        p.error('--jobs must be >= 1')
    return args


def main(argv=None):
    args = parse_args(argv)
    from . import selection as vs

    vs.torch.set_num_threads(1)
    timing = {}
    t0 = time.perf_counter()
    print(json.dumps(vs.VERSIONS, indent=2))

    # Sections 6, 7, 12: environment inspection and self-checks.
    vs.inspect_installed_environment(verbose=False)
    vs.run_selection_checks()
    vs.run_learning_checks()
    timing['checks_s'] = time.perf_counter() - t0

    # Section 14.
    experiment_dir, cfg, train_seeds, eval_seeds, split = vs.prepare_experiment(
        args.mode, args.out, args.experiment_id or vs.EXPERIMENT_ID, allow_full=args.allow_full)

    # Section 8: frozen-scene selector comparison.
    t = time.perf_counter()
    vs.compare_selectors(seed=42, out_dir=experiment_dir)
    timing['selector_comparison_s'] = time.perf_counter() - t

    pool = None
    if args.jobs > 1:
        pool = ProcessPoolExecutor(max_workers=args.jobs,
                                   mp_context=multiprocessing.get_context('spawn'),
                                   initializer=init_worker)
    try:
        # Section 15: one training job per (method, seed), notebook order kept.
        t = time.perf_counter()
        keys = [(method, seed) for method in vs.METHODS for seed in train_seeds]
        submit = (pool.submit if pool else
                  lambda fn, *a, **k: _Done(fn(*a, **k)))
        futures = {key: submit(vs.train_dqn, key[0], key[1], cfg,
                               experiment_dir / f'{key[0]}_seed{key[1]}',
                               restart_incomplete=args.restart_incomplete)
                   for key in keys}
        checkpoints = {key: futures[key].result() for key in keys}
        timing['training_s'] = time.perf_counter() - t
        print('Training complete. Checkpoints:', len(checkpoints), flush=True)

        if args.skip_evaluation:
            episodes = None
        else:
            # Section 16: one evaluation job per checkpoint x density.
            t = time.perf_counter()
            episodes, events = vs.run_experiment_evaluation(
                checkpoints, experiment_dir, eval_seeds, split,
                map_fn=pool.map if pool else map)
            timing['evaluation_s'] = time.perf_counter() - t
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

    t = time.perf_counter()
    if episodes is not None and not episodes.empty:
        # Section 17.
        per_run = vs.summarize_results(episodes)
        coverage = vs.summarize_partner_coverage(events)
        per_run.to_csv(experiment_dir / 'per_training_run.csv', index=False)
        coverage.to_csv(experiment_dir / 'partner_coverage.csv', index=False)
        print(per_run.to_string())
        print(coverage.to_string())
        vs.plot_outcomes(per_run, experiment_dir, args.mode, split)
        if args.mode != 'full':
            print('Development check only: these short runs do not establish a research result.')
    # Section 18.
    vs.plot_training_curves(checkpoints, experiment_dir)
    # Section 19.
    video_path = vs.record_episode(
        experiment_dir / f'{args.video_method}_example.mp4', method=args.video_method,
        seed=eval_seeds[0], checkpoint=checkpoints[(args.video_method, train_seeds[0])])
    print('Video:', video_path)
    # Section 20.
    if episodes is not None and not episodes.empty:
        failures = episodes[episodes.collision == 1]
        example = failures.iloc[0] if len(failures) else episodes.iloc[0]
        vs.inspect_episode(experiment_dir, split, episodes, example.method,
                           int(example.train_seed), example.density, int(example.scenario_seed),
                           out_path=experiment_dir / 'failure_example.png')
    timing['outputs_s'] = time.perf_counter() - t
    timing['total_s'] = time.perf_counter() - t0
    timing['jobs'] = args.jobs
    vs.write_json(experiment_dir / 'timing.json', {k: round(v, 2) if isinstance(v, float) else v
                                                   for k, v in timing.items()})
    print('Timing:', json.dumps(timing))
    print('Results folder:', experiment_dir)
    return 0


class _Done:
    """Minimal completed-future stand-in for --jobs 1."""
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


if __name__ == '__main__':
    sys.exit(main())
