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

## Convert videos to presentation GIFs

```sh
python -m tools.mp4_to_gif results/videos --out-dir results/gifs
python -m tools.mp4_to_gif path/to/clip.mp4 -o demo.gif --start 2 --duration 6 --width 800 --fps 10
```

On Windows, use `.venv\Scripts\python.exe` in place of `python` for the local environment.
The script uses FFmpeg from PATH or the existing `imageio-ffmpeg` package
(`python -m pip install imageio-ffmpeg` for a new environment). It accepts one or
more MP4 files or folders, preserves aspect ratio, and creates endlessly looping GIFs
without audio. Defaults are a maximum width of 800 pixels and 12 fps; the full clip
is converted unless trimmed. Lower `--width`, `--fps`, or `--duration` for smaller
presentation files. Outputs go beside each video unless `--out-dir` or `-o` is set.
Existing GIFs are protected unless `--overwrite` is passed.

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

## Mixed-density training (follow-up experiment)

```sh
python -m tools.mixed_density --jobs 6 --episodes 100
```

This runs two matched arms, `runs/density/moderate/seed{0,1,2}` and
`runs/density/mixed/seed{0,1,2}`. It reads the reference hyperparameters from
`runs/main/seed*/config.json`: 60,000 steps, gamma 0.99, replay capacity 200,000,
and collision reward -1. The original `runs/main/` checkpoints are reference inputs.
In the mixed arm, each episode independently samples light/moderate/dense traffic
with probability 1/3, using a separate random stream. Episodes differ in length,
so this does not imply equal numbers of environment steps at each density.

Both arms validate on 50 scenarios **per density** every 2,500 steps and select
the checkpoint with the highest equal-weight mean return over the three densities,
keeping the earliest checkpoint on ties. The moderate-only control is retrained
under this same selection rule to isolate the training-density change. This costs
three times as many validation episodes per checkpoint as the original experiment.
Network architecture, exploration, rewards, observation and action settings match
the reference runs. Both arms use the same runtime and training seeds.

The training loop also accepts `--set train_density=mixed validation_density=all`
through `hdqn.experiment` for custom runs. Default settings remain moderate-only.
Mixed training adds `density` to the episode log, and `complete.json` records the
number of training steps at each density. Validation at all densities produces
`validation_by_density.csv`; `validation.csv` contains the macro means used for
checkpoint selection. Old completed moderate-only configurations can still be reused.

The full command evaluates each of the six checkpoints on 100 shared development
scenarios per density, saving results in `results/density/development/`:

- `episodes.csv`, per-policy/density `parts/` and step `logs/`.
- `per_run.csv`, `summary.csv` (mean, SD and t-interval across training seeds), and
  `crash_types.csv`.
- `paired_by_seed.csv` and `paired_differences.csv`: mixed minus moderate-only for
  each matched training seed, and the mean/SD of these differences. Negative collision
  differences favour mixed training. The independent training sample size is three.
- `comparison.png` and `.pdf`: collisions, distance and return; dots are training-seed
  means, error bars are their SD.
- `manifest.json` with evaluation provenance; `results/density/protocol.json` records
  the training plan, runtime and source hashes.

Use `--phase train`, `--phase evaluate`, or `--phase report` to rerun only that stage.
Unchanged completed training/evaluation jobs are reused. `--smoke --jobs 2 --seeds 0
--episodes 2` exercises the pipeline with a tiny budget in git-ignored `runs/scratch/`.

Completed development results: mixed training lowered dense collisions from 54.0%
to 41.7% and moderate collisions from 8.0% to 1.3%, while increasing light collisions
from 1.3% to 9.7% (three training seeds). It improved dense progress and light speed,
so this is a tradeoff rather than an across-the-board safety gain. Details and
limitations are in Step 2 of `EXPERIMENT_LOG.md` and the saved comparison figure.

## Double DQN (follow-up experiment)

Enable Double DQN in custom training with `--set double_dqn=true` through
`hdqn.experiment`. `DQNConfig.double_dqn` defaults to false, including when it is
absent from older saved configurations. Old DQN checkpoints still load normally.
The optional target uses `online(next_obs).argmax()` for action selection and
`target(next_obs)` to evaluate that action. Bootstrap targets are detached; only
termination masks them, while time-limit truncation continues to bootstrap.
Replay, exploration, network architecture and target-copy scheduling are unchanged.

Run the matched four-condition comparison:

```sh
python -m tools.double_dqn --jobs 6 --episodes 100
```

The six existing DQN controls in `runs/density/` supply reference configurations
and checkpoints. Only six new models are trained, under
`runs/double_dqn/{moderate,mixed}/seed{0,1,2}/`, with `double_dqn=true` and all other
settings matched to their respective controls. The runner checks configurations,
collision rewards, observation/action settings, training seeds and runtime versions
before comparison. Both algorithms select checkpoints by equal mean validation
return over light/moderate/dense traffic (50 episodes per density, every 2500 steps).

All twelve selected checkpoints are evaluated with the current inference code on
the same 100 development scenarios per density: 3600 episodes. Outputs go to
`results/double_dqn/development/`: episodes, cached parts, step logs, per-run and
across-seed summaries, crash types, a two-row comparison chart (PNG/PDF), and paired
Double-DQN-minus-DQN differences within each training-density condition.
`results/double_dqn/protocol.json` records the training plan, reference checkpoint
hashes, runtime and source hashes. Comparison labels explicitly distinguish
`dqn_moderate`, `dqn_mixed`, `ddqn_moderate` and `ddqn_mixed`.

Use `--phase train`, `--phase evaluate`, or `--phase report` for individual stages.
For a quick end-to-end check, `--smoke --jobs 4 --seeds 0 --episodes 2` trains four
128-step models and writes to git-ignored `runs/scratch/ddqn_smoke*` directories.
The standard `--seeds` option can select a subset of completed reference seeds.

The completed three-seed development comparison found no consistent Double DQN
advantage. Under mixed training, light collisions changed from 9.7% to 8.0%,
moderate from 1.3% to 2.3%, and dense from 41.7% to 44.0%; macro return changed
from 20.99 to 20.79. Moderate-only dense collisions fell on average (54.0% to
48.7%), with substantial variation between paired seeds. Double DQN remains
optional. See Step 3 of `EXPERIMENT_LOG.md` and
`results/double_dqn/development/comparison.png` for results and limitations.

## Lower-speed control experiment

`DQNConfig.target_speeds` optionally supplies a uniformly spaced target-speed grid.
The default `None` preserves historical 20/25/30 m/s controls. A saved policy's
grid is used during training validation, evaluation and video recording; rewards
and the five meta-actions are unchanged.

```sh
python -m tools.speed_range --jobs 3 --validation-workers 3 --eval-jobs 6 --episodes 100
```

This compares the three existing mixed-density DQN controls in `runs/density/mixed/`
with three newly trained 15/20/25/30 m/s agents. It keeps the 60k interaction budget,
training seeds and all-density validation protocol. Outputs are under
`runs/speed_range/lower/` and `results/speed_range/development/`. The protocol records
source/control hashes and the manifest records each policy's environment settings.
`--phase train|evaluate|report` selects one stage; `--smoke --seeds 0 --episodes 2`
runs two tiny conditions in git-ignored scratch directories.

Validation can run in persistent CPU workers without changing training updates,
validation scenarios or checkpoint selection. `dqn.train(..., validation_workers=3)`
enables it; the default is serial. The speed-range runner exposes the same option
as `--validation-workers`. `python -m tools.benchmark_validation --workers 3`
compares serial/parallel timings and asserts exact per-episode equality. On the
current machine, three workers cut a 150-episode validation pass from 68.8 to
22.1 seconds with a warm pool; full-training gains depend on the remaining work.

The completed three-seed experiment sharply reduced dense collisions (41.7% to
4.7%) while increasing light collisions (9.7% to 24.7%); moderate collisions were
similar (1.3% to 1.0%). Dense distance was nearly unchanged, while moderate distance
fell. Macro return increased from 20.99 to 23.19 despite the light safety regression.
The lower-speed setting remains optional. Full training took 29.1-29.4 minutes per
run with parallel validation. See Step 4 of `EXPERIMENT_LOG.md` and
`results/speed_range/development/comparison.png` for details and limitations.

## Frozen final evaluation and matched demos

```sh
python -m tools.final_evaluation
```

On Windows, run `.venv\Scripts\python.exe -m tools.final_evaluation`. This reuses
the validation-selected `best.pt` checkpoints for training seeds 0/1/2 from
`runs/speed_range/lower/` (15/20/25/30 m/s) and `runs/density/mixed/`
(20/25/30 m/s). It performs no training. The default is 100 new scenarios per
density per checkpoint, 1,800 episodes in total, using seeds 3,000,000,000 through
3,000,000,099 on each density. Before evaluation it checks saved scenario evidence
for overlap, verifies checkpoint selection against validation history, and freezes
the full protocol in `results/final/protocol.json`.

`results/final/` contains per-episode metrics, compressed decision logs, per-seed
and across-seed summaries, paired differences, crash types, and `report.md`.
`provenance/` archives source files and training metadata. Checkpoint files stay in
their original run directories and are identified by SHA-256. Both individual and
vertically stacked comparison MP4s/GIFs go in `results/final/videos/`, with a
manifest containing replay metrics, scenario identities and media/checkpoint hashes.
The standard control appears above the candidate; the shorter episode holds its
final state so simulated time stays synchronized.

The frozen demo rules select a dense-traffic improvement if available and a
remaining candidate failure, preferring a light-traffic regression where the
control completes. Ties use the lowest training seed and scenario seed. The report
explicitly identifies missing cases instead of inventing examples. These selected
clips illustrate behavior; performance claims must use the complete comparison,
including regressions and variation across the three training seeds.

Identical invocations reuse completed evaluation jobs. `--phase evaluate|report|videos`
runs a single stage; a changed protocol, checkpoint, runtime or source file is
refused in an existing output folder. `--jobs` changes execution concurrency only.
For a quick separate check use `--out runs/scratch/final_smoke --episodes 2
--seed-start 3100000000`; preserve the default output/seeds for the full final run.
Once inspected, the final outcomes should not be used to retune this frozen candidate.

## CS 175 submission

The final report, presentation decks, speaker scripts and their supporting
presentation assets are kept locally and excluded from Git. Each student must
supply their own separate individual contribution statement under the course
instructions.

`project.zip` contains one `project/` directory with `README.txt`, an executed
`project.ipynb`, its HTML export, pinned dependencies, two selected pretrained models,
recorded evaluation data, and the project source under `src/`. The notebook runs six
development demonstrations and analyzes saved results without retraining or rerunning
the frozen final test. It is checked against the template's one-minute runtime and
5 MB data limits. Its README inventories every included file.

`python -m tools.build_submission` rebuilds the archive using the local environment's
Jupyter tools. The builder requires a fresh `tmp/submission_revision/package/` staging
directory and refuses to overwrite an existing staging directory.

Temporary/render files, archives, local environments and configuration, caches,
training logs, compressed step logs and redundant `last.pt` checkpoints are ignored.
Selected `best.pt` models, run configurations, episode-level results and summaries
remain tracked. Ignored artifacts already in Git were removed from the index only;
local copies remain available. These removals take effect in the remote repository
after the changes are committed and pushed; existing Git history is unchanged.

Generated replay exports are also ignored; existing local copies remain available.
The repository retains research figures, video indexes and evaluation provenance
manifests, plus
`results/final/videos/improvement_comparison.mp4` and
`results/final/videos/remaining_failure_comparison.mp4`. Other replay MP4s and GIFs
referenced in the reports are generated local artifacts and are absent from a fresh
clone. Recreate the original test clips with `python -m hdqn.experiment videos
--split test` and `python -m tools.extra_videos`; use `python -m tools.mp4_to_gif`
to make GIFs. For frozen final clips, run `python -m tools.final_evaluation` in the
recorded environment to recreate ignored evaluation parts and media while checking
the saved protocol; do not retrain or retune the frozen candidate.

## Appendix

`appendix/vehicle_selection/` keeps the notebook's original study, *which vehicles should a highway DQN observe?*, at the owner's request. It is **outside the proposal's scope** and uses its own environment settings: 10 Hz simulation, 5 Hz policy, 30 vehicles and a 120 m sensor. Run it with `python3 -m appendix.vehicle_selection.run --mode pilot --jobs 6`, then `--mode full --allow-full`. Results go to `appendix/vehicle_selection/results/vehicle_selection_v1/<mode>/`. `PORTING.md` lists the changes made in the port, and Appendix A of the notebook summarises the study.
