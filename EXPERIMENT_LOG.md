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
