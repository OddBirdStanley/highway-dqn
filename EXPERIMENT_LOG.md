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
