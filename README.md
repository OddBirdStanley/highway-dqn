# highway-dqn

A DQN agent (PyTorch) that learns lane-change and speed decisions in HighwayEnv's `highway-fast-v0` from a 25-value kinematic observation. It is compared with a random policy and a rule-based lane-keeping policy across light, moderate and dense traffic, on the same observation and the same evaluation scenarios. A second experiment varies the collision penalty while keeping training budgets equal. The binding scope is `../root_proposal.txt`. `proj.ipynb` walks through the method and presents the saved results.

## Layout

| Path | Contents |
|---|---|
| `proj.ipynb` | project notebook: explanations, fast checks, tiny training demo, saved results |
| `hdqn/envs.py` | pinned `highway-fast-v0` config, observation flattening, densities, seed ranges |
| `hdqn/policies.py` | random and rule-based policies, rule-threshold tuning |
| `hdqn/dqn.py` | Q-network, replay buffer, target network, training loop, checkpoints |
| `hdqn/evaluate.py` | rollouts, episode metrics, crash types, step logs |
| `hdqn/diagnostics.py` | decision-time observations, Q-values, leader gaps and collision-partner visibility |
| `hdqn/experiment.py` | command-line pipeline (tune-rule, pilot, train, evaluate, aggregate, figures, videos) |
| `hdqn/plots.py`, `hdqn/video.py` | figures and episode videos |
| `tests/` | pytest suite |
| `DESIGN.md` | design contract and fixed decisions |
| `VALIDATION.md` | review of the notebook as first received (commit 97d33eb) |
| `appendix/vehicle_selection/` | out-of-scope vehicle-selection study (see below) |

## Environment

Python 3.14.5 on CPU, with highway-env 1.12.1, gymnasium 1.2.2, torch 2.12.0, numpy 2.4.6, pandas 3.0.3, scipy 1.17.1, matplotlib 3.10.9, imageio 2.38.1 + imageio-ffmpeg 0.6.0, pygame-ce 2.5.8 and Pillow 12.2.0. Tests need pytest 9.1.1. Running the notebook needs Jupyter (nbconvert 7.17.1, ipykernel 7.2.0). Rendering runs headless because `hdqn.envs` sets `SDL_VIDEODRIVER=dummy`.

## Reproduce

Run from the repository root. Every command skips work whose inputs have not changed, and `--jobs N` runs N processes.

```sh
python3 -m pytest -q tests
python3 -m hdqn.experiment tune-rule --episodes 50 --jobs 4
python3 -m hdqn.experiment pilot --runs-dir runs/pilot --tag g0.9 --seeds 100 101 \
    --set total_steps=60000 gamma=0.9 --jobs 2           # one tag per pilot setting
python3 -m hdqn.experiment train --experiments main pen0 pen3 pen10 --seeds 0 1 2 --jobs 12 \
    --set total_steps=60000 gamma=0.99 buffer_size=200000 val_episodes=50   # choices: EXPERIMENT_LOG.md
python3 -m hdqn.experiment evaluate --split test --episodes 100 --jobs 6
python3 -m hdqn.experiment aggregate --split test
python3 -m hdqn.experiment figures --split test
python3 -m hdqn.experiment videos --split test --jobs 4
python3 -m tools.extra_videos                          # weaving / aggressive / moderate-failure clips
jupyter nbconvert --to notebook --execute --inplace proj.ipynb
```

`evaluate --split development` gives a sanity pass before the one-time test evaluation. The notebook prints the exact `--set` overrides of the final runs, read from `runs/main/seed0/config.json`.

## Results

- `runs/pilot/<tag>/seed<k>/` and `runs/<experiment>/seed<k>/`: one folder per training run, holding `config.json`, `train_episodes.csv`, `losses.csv`, `validation.csv`, `best.pt`, `last.pt`, `complete.json` and `train.log`.
- `results/rule_params.json`, `results/rule_tuning.csv`: the tuned rule-based thresholds and the full grid.
- `results/test/`: `episodes.csv` (one row per episode), `per_run.csv`, `summary.csv`, `crash_types.csv`, `tables.md`, `manifest.json`, and step logs in `logs/*.csv.gz`.
- `results/videos/`: success/failure clips listed in `index.csv`, extra failure-mode clips in `extra_index.csv`. They play in real time (5 fps, one frame per simulation step) with a caption strip below the road; lane dashes are drawn 18 m apart while recording so they do not strobe (diagnosis in `diagnostics/video_strobe/`).
- `results/figures/`: learning curves, the main comparison, the penalty experiment, action shares and crash types (PNG + PDF).
- `runs/scratch/` is git-ignored smoke-test output, not results.

## Dense-traffic diagnostics

Replay the existing main checkpoints on 100 **development** scenarios per training seed:

```sh
python -m hdqn.diagnostics --episodes 100
```

On Windows with the repository's local environment, use `.venv\Scripts\python.exe`.
Defaults are dense traffic, `runs/main/seed{0,1,2}/best.pt`, and output directory
`results/diagnostics/dense_main/`. Select another checkpoint group with `--experiment pen10`,
another density with `--density moderate`, or fewer scenarios with `--episodes 10`.
Use a different `--out` directory for each run; nonempty destinations are refused.
This command performs evaluation only and writes separately from `results/test/`.

Outputs:

- `decisions.csv.gz`: observations and Q-values **before** each chosen action is applied;
  speed, requested speed, current-lane leader gap/headway/TTC, whether that leader was
  observed, and visibility of the eventual collision partner. Post-action speed, reward,
  requested speed and crash status are explicitly labelled. Vehicle indices are local
  to an episode. Raw observation columns are normalized; distances and speeds are SI units.
- `episodes.csv`: normal episode metrics with training-seed identities.
- `failure_summary.csv`: one row per episode, including its last decision and counts of
  decisions with leader TTC below three seconds.
- `example_rear_end.csv`: the complete first rear-end episode, when one exists.
- `manifest.json`: checkpoint/source hashes, runtime versions, scenarios and definitions.

The leader is measured from simulator truth in the current lane; it can differ from the
collision partner during a lane change. Visibility is matched against the actual normalized
observation slots. Simulator truth is diagnostic only and is never passed to the policy.
The partner is attributed at the first collision frame, before post-crash motion.
TTC assumes constant longitudinal velocities and is infinite when not closing. Three
seconds is a diagnostic filter, not a proven safety boundary. Q-values are learned returns,
not collision probabilities. A `SLOWER` decision at the minimum target speed identifies a
control limit but does not establish that braking earlier or changing lanes was impossible.

## Appendix

`appendix/vehicle_selection/` keeps the notebook's original study, *which vehicles should a highway DQN observe?*, at the owner's request. It is **outside the proposal's scope** and uses its own environment settings: 10 Hz simulation, 5 Hz policy, 30 vehicles and a 120 m sensor. Run it with `python3 -m appendix.vehicle_selection.run --mode pilot --jobs 6`, then `--mode full --allow-full`. Results go to `appendix/vehicle_selection/results/vehicle_selection_v1/<mode>/`. `PORTING.md` lists the changes made in the port, and Appendix A of the notebook summarises the study.
