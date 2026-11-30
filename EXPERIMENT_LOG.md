# Experiment log

Validation seeds only during development; test seeds untouched until final evaluation.

## Rule-based tuning (2026-11-28)
24 threshold combinations x 50 validation episodes, moderate density. Best: min_gap 6 m, min_headway 0.8 s, max_headway 3.0 s, TTC 5 s -> return 21.68, collision 0.08, 635 m. Top 6 within 0.03 return; min_gap 6 m and 10 m tie everywhere (the floor never binds), so 6 m is the grid-order pick.
Structural limit: lowest target speed is 20 m/s, so lane keeping cannot match slower leaders (all its crashes are rear-ends).

## Pilot 1: discount factor (seeds 100, 101; 60k steps; buffer 50k, lr 5e-4, target 500, eps 1->0.05 over 30%)
Mean validation return / collision rate per 10k-step block (30 episodes per validation). Block means are multiples of 1/120 and are rounded half-up from exact values; float rounding gives the lower digit in six half-way cells.

| gamma | seed | blocks 0-10k ... 50-60k return | collision | best step |
|---|---|---|---|---|
| 0.8 | 100 | 13.9 21.4 20.2 19.9 21.8 22.0 | .70 .27 .39 .58 .46 .45 | 42.5k |
| 0.8 | 101 | 15.2 20.4 20.9 20.3 19.6 20.3 | .63 .31 .28 .40 .51 .43 | 52.5k |
| 0.9 | 100 | 15.9 20.4 20.7 18.3 20.7 18.6 | .57 .34 .43 .58 .43 .60 | 15k |
| 0.9 | 101 | 14.6 21.8 22.0 22.1 20.0 18.9 | .59 .07 .10 .16 .48 .62 | 27.5k |
| 0.95 | 100 | 16.4 21.9 21.7 21.8 21.4 19.6 | .48 .05 .20 .09 .22 .43 | 40k |
| 0.95 | 101 | 17.8 22.3 22.1 22.0 21.9 19.5 | .36 .03 .06 .07 .06 .37 | 25k |

Findings: higher gamma -> fewer collisions (a crash forfeits the rest of the episode's reward, which a short horizon discounts away). Q-values converge to plausible levels (~16 at gamma 0.95; no divergence), losses fall, yet collision rates climb again late in training, also in the training episodes. Interpretation (hypothesis): the 50k replay buffer forgets early crash transitions once the policy rarely crashes, so crash risk is underestimated and the policy turns aggressive. Pilot 2 tests a buffer holding the whole run.
Throughput fell to 30-46 steps/s per process under machine load (14 processes); 22-35 min per 60k run (complete.json).

## Pilot 1b: gamma 0.99 (same settings)

| gamma | seed | return per block | collision per block | best step |
|---|---|---|---|---|
| 0.99 | 100 | 18.2 20.4 21.3 21.4 20.2 19.7 | .25 .11 .03 .10 .24 .28 | 55k |
| 0.99 | 101 | 18.6 21.0 21.4 21.8 21.5 20.9 | .22 .12 .06 .08 .06 .14 | 35k |

Fewer early collisions than 0.95, slightly lower return (more cautious). Q still rising at 60k (mean ~55; with step rewards in [0, 1] the bound is 1/(1-gamma) = 100, about 85 at a typical step reward of 0.85).

## Pilot 2: replay holding the whole run (buffer 200k), lower lr
Runs are bit-identical to pilot 1 until the 50k buffer would start overwriting (determinism check passed), so only block 50-60k differs.

| config | seed | return per block | collision per block | best step |
|---|---|---|---|---|
| g0.95 b200k | 100 | ... 21.4 20.1 | ... .22 .35 (b50k: .43) | 40k |
| g0.95 b200k | 101 | ... 21.9 21.2 | ... .06 .20 (b50k: .37) | 57.5k |
| g0.99 b200k | 100 | ... 20.2 21.5 | ... .24 .09 (b50k: .28) | 57.5k |
| g0.99 b200k | 101 | ... 21.5 22.0 | ... .06 .05 (b50k: .14) | 35k |
| g0.95 b200k lr 2.5e-4 | 100 | 17.5 20.0 21.4 22.0 22.2 20.8 | .29 .18 .12 .07 .08 .22 | 45k |
| g0.95 b200k lr 2.5e-4 | 101 | 15.2 20.5 18.6 20.9 22.4 21.6 | .49 .17 .39 .18 .03 .14 | 45k |

The larger buffer lowers late collision rates in all four pairs (forgetting explains part of the late degradation; gamma 0.95 still degrades). Halving lr slows learning without removing the oscillation.

## Choice for the final runs
- gamma 0.99, buffer 200k (holds every transition), lr 5e-4, batch 64, target update 500, eps 1 -> 0.05 over the first 30% of steps, train every step.
- Budget: 60,000 environment interactions per run (the horizon the pilots cover; returns plateau from ~20k, and validation-based checkpoint selection guards against late oscillation).
- Validation: 50 episodes every 2,500 steps (pilots used 30) to make checkpoint selection less noisy.
- Same settings for main and the penalty variants (pen0, pen3, pen10); training seeds 0, 1, 2 (disjoint from pilot seeds 100, 101).

## Appendix: vehicle-selection study, full preset (original notebook design, unchanged)
9 runs (nearest / risk / risk_no_closing x seeds 7, 17, 27), 150k steps each at 5 Hz policy, gamma 0.99, test split, 100 episodes per density. 80 min wall at 6 jobs.
Collision rate (mean over seeds): light 0.28 / 0.61 / 0.47, moderate 0.96 / 0.95 / 0.93, dense 1.00 / 1.00 / 0.99 (nearest / risk / risk_no_closing).
The collision partner was in the observation 1 s before impact in 669/670, 750/763, 692/715 eligible crashes. The base agent never learned to avoid collisions under that design, so the selection question is not answerable from these runs; observation coverage was not the bottleneck.

## Step 1: dense-traffic failure diagnostics (2026-11-29)

Replayed the existing main best checkpoints, training seeds 0/1/2, on 100 shared
development scenarios each (1000100000 through 1000100099), at dense traffic.
Command: `.venv\Scripts\python.exe -m hdqn.diagnostics --episodes 100`.
Outputs: `results/diagnostics/dense_main/` (decision traces, per-episode failure
summary, complete first rear-end example, checkpoint/source hashes and versions).
This is a diagnostic development evaluation, separate from the published test results.
Runtime Python 3.13.1 differs from the saved runs' Python 3.14.5; highway-env 1.12.1,
gymnasium 1.2.2, torch 2.12.0, numpy 2.4.6 and pandas 3.0.3 match the saved runs.

| Training seed | Episodes | Collisions | Rear-ends | Lane-change crashes | Side crashes |
|---|---:|---:|---:|---:|---:|
| 0 | 100 | 50 | 41 | 6 | 3 |
| 1 | 100 | 74 | 69 | 3 | 2 |
| 2 | 100 | 63 | 51 | 8 | 4 |
| Total | 300 | 187 | 161 | 17 | 9 |

At the last decision before collision, the eventual partner was observed in all
187/187 crashes, including 161/161 rear-ends. In 146/161 rear-ends (90.7%), the
requested speed was already at its 20 m/s floor before the final action. In
114/161 (70.8%), the agent selected SLOWER while already at that floor. After the
final action, 155/161 rear-end episodes had a 20 m/s target. These are overlapping
descriptive flags, not mutually exclusive or causal failure labels.

Example: main seed 0, scenario 1000100004. From decision t=13 s onward, the
target was 20 m/s. The current-lane leader gap shrank from 21.60 m at t=13 s
to 7.88 m at t=18 s and 2.35 m at t=20 s. The final TTC was 0.87 s; the agent
selected IDLE and crashed during that interval. SLOWER's Q-value was only 0.0152
below IDLE's, but both actions retain the same minimum target at that point.
The full episode is `example_rear_end.csv`.

Interpretation: missing collision-partner observations at the final decision do
not explain these crashes. The restricted target-speed range is a strong candidate
bottleneck for dense following. This does not prove crashes were unavoidable:
earlier lane choices, earlier speed reduction, reaction frequency and training
distribution still need separate experiments. No training or control settings were
changed in this step. All 63 tests passed, including checks that tracing preserves
the rollout and attributes the partner before post-crash drift.

## Step 2: mixed-density training (2026-11-29)

Protocol fixed before training: fresh moderate-only control versus uniform-per-episode
light/moderate/dense training, seeds 0/1/2, 60,000 steps per run, collision reward -1,
all remaining learning hyperparameters inherited from the final main configurations.
Both arms use 50 validation episodes per density every 2500 steps, selecting the
earliest checkpoint with the highest equal-weight macro return. Retraining the
control avoids confounding training density with this new checkpoint-selection rule.
Evaluate on 100 shared development scenarios per density per checkpoint (1800 episodes
across both arms). The original test evaluation is not part of this experiment.

Command: `.venv\Scripts\python.exe -m tools.mixed_density --jobs 6 --episodes 100`.
Run directories: `runs/density/{moderate,mixed}/seed{0,1,2}/`.
Results: `results/density/`; the protocol file records settings and runtime versions.
Python 3.13.1, highway-env 1.12.1, gymnasium 1.2.2, torch 2.12.0,
numpy 2.4.6 and pandas 3.0.3, on CPU for both arms.
The 128-step pipeline smoke test passed; all 63 existing tests and seven new tests
passed before launching the full runs.

Additional reproducibility check during training: the fresh moderate-only seed 0
parameters at 20k steps were not bit-identical to the saved original run. Its loss
log first differs at step 1099 (0.0299077296 versus 0.0299077249), before the first
validation at 2500 steps; the first differing training episode is episode 177.
The cause of this cross-runtime numerical difference was not isolated. A further
real-simulator test confirmed that moderate-only versus all-density validation
produces identical training episodes, losses and final parameters within the
current runtime. That brings the verified test count to 71. The primary density
comparison uses the two freshly trained arms under this same runtime and validation
rule, rather than assuming that the historical main agent is an identical control.

**Completed results.** All six runs completed 60,000 interactions and 59,001
gradient updates each. Wall time per run was 44.7-46.3 minutes with six CPU workers.
Each run has 24 validation checkpoints and 72 per-density validation rows. Selected
steps: moderate-only seeds 0/1/2 = 57.5k/47.5k/47.5k; mixed = 22.5k/45k/45k.
All 71 tests passed together in 46.75 s. Every evaluation group contains exactly
100 matched development seeds, giving 1800 episodes across the six policies.

Collision rates below are mean +/- SD across three training seeds (percentage points):

| Density | Moderate-only control | Mixed training | Mixed minus control |
|---|---:|---:|---:|
| Light | 1.3 +/- 2.3% | 9.7 +/- 2.1% | +8.3 pp |
| Moderate | 8.0 +/- 6.1% | 1.3 +/- 0.6% | -6.7 pp |
| Dense | 54.0 +/- 10.8% | 41.7 +/- 3.1% | -12.3 pp |

Dense collisions decreased in every matched training-seed pair (45->41%,
66->45%, 51->39%). Dense completion rose from 46.0% to 58.3%, distance from
425.1 to 467.8 m, and return from 14.53 to 16.30. Mean speed decreased from
21.00 to 20.28 m/s. Rear-ends remain the main dense failure mode: 104 of 125
mixed collisions, versus 137 of 162 control collisions.

There is a consistent light-traffic regression: collisions increased in each pair
(0->8%, 0->9%, 4->12%). Mixed agents drove faster in light traffic (25.26 versus
22.44 m/s), travelled farther (735.8 versus 671.0 m), and earned higher return
(25.09 versus 23.26). Of their 29 light crashes, 17 were rear-ends and 12 occurred
during lane changes; controls had four rear-ends. Moderate traffic was safer but
slightly slower: distance 603.1 versus 609.2 m, return effectively unchanged at
21.57. Moderate lane changes increased from 5.4 to 17.0 per minute.

Across equally weighted densities, return increased from 19.78 to 20.99. This is
a safety/progress tradeoff, not a uniform safety improvement. The sample contains
three training seeds and development scenarios; it is not a new held-out test result.
The mean/SD paired differences are saved in `paired_differences.csv`, and raw
per-seed differences in `paired_by_seed.csv`.

Actual mixed step exposure (light/moderate/dense): seed 0 = 23668/21481/14851,
seed 1 = 23175/23145/13680, seed 2 = 22932/22650/14418. Dense traffic supplied
22.8-24.8% of steps despite uniform episode sampling, because dense episodes were
shorter. See `results/density/development/comparison.png` or `.pdf` for the visually
checked comparison; full CSVs, logs, checkpoint hashes and source provenance are
in the same results directory and its parent protocol file.

## Step 3: Double DQN (2026-11-29)

Protocol fixed before training: reuse the six Step 2 DQN checkpoints as controls;
train Double DQN under moderate-only and uniform-per-episode mixed traffic, seeds
0/1/2, 60,000 interactions per run. All learning/environment settings and runtime
versions match the respective controls except `double_dqn=true`. Checkpoint selection
uses equal macro validation return over all three densities, 50 episodes per density
every 2500 steps, earliest on ties. Reward, speed limits and observation slots stay
as in Step 2. Runtime: Python 3.13.1, highway-env 1.12.1, gymnasium 1.2.2,
torch 2.12.0, numpy 2.4.6, pandas 3.0.3, CPU.

Command: `.venv\Scripts\python.exe -m tools.double_dqn --jobs 6 --episodes 100`.
Run directories: `runs/double_dqn/{moderate,mixed}/seed{0,1,2}/`.
Results: `results/double_dqn/`. Evaluate all twelve selected checkpoints on 100
shared development scenarios per density (3600 episodes). Pair algorithm differences
within training density and training seed. The target question is whether Double
DQN retains the dense-traffic gains and improves light-traffic collisions; a benefit
is not assumed, and this experiment does not itself diagnose overestimation.

Implementation checks: the integrated suite passed all 83 tests in 52.23 s,
including online/target action disagreement, detached next-state targets, gradients
only through current-state predictions, terminal masking, boolean CLI settings,
old configuration reuse, algorithm identity checks and checkpoint loading. A four-
condition 128-step smoke run completed training, evaluation and report generation.
Reference-seed filtering was corrected so a requested subset can be selected from
a directory containing additional completed seeds. All six full-run configurations
were checked against the corresponding controls and differ only in the algorithm
flag; recorded source hashes matched the fixed training protocol.

All six full runs completed in 47.1-48.3 minutes each: 360,000 interactions in
total and 59,001 gradient updates per run. Each retained 24 macro validation rows and 72
per-density rows. Selected steps (seeds 0/1/2): moderate-only =
45,000/12,500/47,500; mixed = 47,500/60,000/57,500. Each selected checkpoint was
verified against the earliest maximum validation return and the saved completion
metadata. Losses and mean Q values remained finite.

The twelve checkpoints completed all 3600 development episodes: 100 identical
scenario seeds per density per model, with no duplicate or missing rows. Every
metric in the 1800 re-evaluated DQN control episodes reproduced Step 2 exactly.
Control checkpoint hashes and all recorded source hashes were unchanged. Paired
differences were checked against the per-run results. The comparison PNG was
visually checked; the PDF and CSVs are saved alongside it.

Collision rates are mean +/- SD across three training seeds:

| Training | Algorithm | Light | Moderate | Dense |
|---|---|---:|---:|---:|
| Moderate-only | DQN | 1.3 +/- 2.3% | 8.0 +/- 6.1% | 54.0 +/- 10.8% |
| Moderate-only | Double DQN | 3.7 +/- 6.4% | 6.0 +/- 6.6% | 48.7 +/- 4.0% |
| Mixed | DQN | 9.7 +/- 2.1% | 1.3 +/- 0.6% | 41.7 +/- 3.1% |
| Mixed | Double DQN | 8.0 +/- 4.4% | 2.3 +/- 1.5% | 44.0 +/- 5.3% |

For mixed training, Double DQN changed dense collisions by +2.3 percentage points,
distance by -11.6 m (467.8->456.2 m), and return by -0.60 (16.30->15.70). Dense
collisions by seed changed 41->48%, 45->46%, and 39->38%. Light collisions fell
by 1.7 points on average, but not consistently (8->13%, 9->5%, 12->6%). Light
return was nearly unchanged (25.09->25.13); moderate return was also nearly
unchanged (21.57->21.55), with collisions increasing by 1.0 point. Macro return
over equally weighted densities decreased from 20.99 to 20.79. Thus this run did
not resolve the light/dense safety tradeoff from Step 2.

For moderate-only training, dense collisions fell by 5.3 points on average, but
the paired results varied substantially (45->53%, 66->45%, 51->48%). Dense
distance increased from 425.1 to 438.1 m and return from 14.53 to 15.18. Light
collisions increased by 2.3 points; moderate collisions fell by 2.0 points. Macro
return was essentially unchanged (19.78->19.82). This is not consistent evidence
of an algorithm-wide improvement with three training seeds.

Rear-ends remain the dominant dense failure mode: 109 of 132 mixed Double DQN
collisions and 111 of 146 moderate-only Double DQN collisions. Actual mixed step
exposure (light/moderate/dense): seed 0 = 23688/21094/15218; seed 1 =
23060/23698/13242; seed 2 = 22958/22919/14123. Dense traffic supplied 22.1-25.4%
of interactions despite uniform episode sampling.

Keep Double DQN available as an opt-in treatment; these development results do
not justify replacing the mixed DQN default. They neither prove nor rule out
Q-value overestimation, and they do not constitute a fresh held-out test result.
The next proposed experiment is the lower-speed control range, motivated by
the continuing rear-end failures; it has not been changed in this step.

## Step 4: Lower-speed controls and faster validation (2026-11-29)

Protocol fixed before training: mixed-density vanilla DQN, seeds 0/1/2, 60,000
interactions each, adding 15 m/s to the original 20/25/30 m/s target-speed grid.
The action count remains five. The existing mixed DQN runs from Step 2 are the
controls. All other learning settings, rewards (including reward_speed_range
20-30 m/s), observations, traffic configuration and scenario seeds are unchanged.
Both arms select by macro validation return over the same 50 scenarios per density
every 2500 steps, earliest on ties. Evaluate six selected models on 100 shared
development scenarios per density (1800 episodes). This is a control-range
ablation on development scenarios, not a fresh held-out evaluation.

The installed highway-env MDPVehicle implementation assumes a uniformly spaced
target-speed grid, so configuration validation enforces that requirement. The
15/20/25/30 m/s grid preserves 5 m/s increments and the initial 25 m/s target.
Saved configurations/checkpoints record the controls, and evaluation/video creation
use the policy's saved grid. Older configurations default to the historical grid.

Hardware inspected: Intel Core i7-14700F (20 cores, 28 threads), NVIDIA RTX 5060 Ti,
16 GB system RAM. Installed torch is 2.12.0+cpu; CUDA is unavailable in this build.
No package/runtime or device change was made for this experiment. A prior Double
DQN run spent 1713.1 of 2891.0 seconds (59.3%) validating checkpoints. Independent
validation episodes can use CPU processes without changing learning updates.

Benchmark on the existing mixed DQN seed-0 checkpoint, all three densities and 50
validation seeds per density: serial = 68.79 s; three workers = 24.01 s including
startup, 22.13 s with the persistent pool warm (3.11x validation speedup). All
150 episode rows matched serial execution exactly in both parallel passes. This
is a validation benchmark, not a claim of the same speedup for full training.
Raw timings are saved in `results/speed_range/validation_benchmark.json`.

Parallel validation uses private network snapshots and seed-ordered result
assembly. The integrated suite passed 96 tests in 43.10 s, including bit-exact
training-weight/validation/checkpoint-selection equivalence between serial and
parallel validation with lower-speed controls. The subsequent video-grid change
passed all five video tests in 2.90 s (97 distinct tests across these checks).
A two-condition 128-step smoke run completed training, evaluation and reporting.

Full command: `.venv\Scripts\python.exe -m tools.speed_range --jobs 3
--validation-workers 3 --eval-jobs 6 --episodes 100`. Only three new lower-speed
agents are trained; nine persistent validation workers are shared across the
three runs (three per run), with one Torch thread per process. Training transitions
and update order remain sequential within a run. Config and source hashes are
recorded in `results/speed_range/protocol.json`. Runs use `runs/speed_range/lower/`;
reports use `results/speed_range/development/`.

A component probe during the three concurrent runs timed 500 real moderate-traffic
steps using the existing control policy and 1000 synthetic-replay updates after
warmup (batch 64, same MLP, Adam, CPU with one Torch thread). Means per operation:
environment step = 19.582 ms; action inference = 0.158 ms; amortized episode reset
= 0.165 ms per step; replay sample plus gradient update = 0.974 ms. This identifies
CPU simulation as the dominant component in this probe. It is not a CUDA benchmark
or a full-training profile; hardware-load effects and synthetic replay limit direct
extrapolation. Raw timings are in `results/speed_range/component_timings.json`.

All three full training runs completed: seed 0 = 29.36 min, seed 1 = 29.14 min,
seed 2 = 29.30 min. Validation occupied 12.74/12.30/12.77 min respectively.
Each used 60,000 interactions, 59,001 gradient updates, 24 macro validation rows
and 72 per-density rows. Selected steps were 50,000/10,000/57,500. These observed
wall times are shorter than the previous roughly 47-48 min Double DQN runs, but
that comparison also changes the policy, algorithm and concurrent run count;
the controlled acceleration result is the 3.11x validation benchmark above.

Training and all 1800 evaluation episodes finished before the usage-limit
interruption. That interruption prevented the final audit command from executing;
it did not interrupt a training run. The audit was subsequently completed: every
model/density group has the same 100 development scenarios with no duplicate or
missing rows, all 900 control episodes reproduce every original saved metric
exactly, selected checkpoints match the earliest maximum validation return,
losses/Q means are finite, and control/source hashes match the fixed protocol.
Paired effects were checked against per-run results. The PNG was visually checked;
the PDF, crash types, per-seed rear-end counts and CSV reports are saved alongside it.

Collision rates are mean +/- SD across three training seeds:

| Density | Standard 20/25/30 m/s | Lower 15/20/25/30 m/s | Lower minus standard |
|---|---:|---:|---:|
| Light | 9.7 +/- 2.1% | 24.7 +/- 16.7% | +15.0 pp |
| Moderate | 1.3 +/- 0.6% | 1.0 +/- 1.7% | -0.3 pp |
| Dense | 41.7 +/- 3.1% | 4.7 +/- 0.6% | -37.0 pp |

Dense collisions fell in every matched seed pair (41->5%, 45->5%, 39->4%).
Rear-end crashes fell from 104 to 11 across 300 dense episodes; all dense crashes
fell from 125 to 14. Completion increased from 58.3% to 95.3%. Distance was nearly
unchanged on average (467.8->470.5 m), while mean per-episode average speed fell
from 20.28 to 16.35 m/s. Return rose from 16.30 to 21.14. The new agents therefore
survived much more often by moving more slowly, with similar total dense progress.

Light collisions increased in every pair (8->15%, 9->15%, 12->44%); the third
seed is especially concerning. Rear-ends increased from 17 to 54 and lane-change
crashes from 12 to 20 across 300 light episodes. Light speed rose from 25.26 to
27.95 m/s, distance from 735.8 to 767.5 m, and return from 25.09 to 25.65 despite
the safety regression. This is not an overall safety improvement. The mismatch
between return and light safety is evidence to investigate reward/checkpoint
selection and high-speed behavior; it does not establish a single cause.

Moderate collisions were nearly unchanged (4->3 crashes across 300 episodes).
Distance fell from 603.1 to 544.9 m and speed from 20.34 to 18.25 m/s. Return
increased from 21.57 to 22.77 and lane changes fell from 16.96 to 5.27 per minute.
Across equally weighted densities, macro return increased from 20.99 to 23.19.
Higher return does not remove the light-traffic regression or slower moderate progress.

Actual mixed step exposure (light/moderate/dense): seed 0 = 19566/20865/19569;
seed 1 = 19862/21894/18244; seed 2 = 20260/21072/18668. Dense traffic supplied
30.4-32.6% of interactions, versus 22.8-24.8% in the original mixed controls.
Uniform episode sampling was unchanged; the treatment changed episode lengths
and therefore effective step exposure. This experiment does not separate the
immediate physical benefit of a lower target from the resulting learning exposure.

Keep the lower-speed controls opt-in. The dense result supports the speed-floor
hypothesis, while the consistent light regression warrants investigation before
changing defaults. These are three-seed development results, not a fresh held-out
test evaluation. The next proposed analysis is light-traffic decision traces and
crash timing, particularly lower-speed seed 2; no reward/default change was made.
