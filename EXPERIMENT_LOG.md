# Experiment log

Validation seeds only during development; test seeds untouched until final evaluation.

## Rule-based tuning (2026-11-28)
24 threshold combinations x 50 validation episodes, moderate density. Best: min_gap 6 m, min_headway 0.8 s, max_headway 3.0 s, TTC 5 s -> return 21.68, collision 0.08, 635 m. Top 6 within 0.03 return.
Structural limit: lowest target speed is 20 m/s, so lane keeping cannot match slower leaders (all its crashes are rear-ends).

## Pilot 1: discount factor (seeds 100, 101; 60k steps; buffer 50k, lr 5e-4, target 500, eps 1->0.05 over 30%)
Mean validation return / collision rate per 10k-step block (30 episodes per validation):

| gamma | seed | blocks 0-10k ... 50-60k return | collision | best step |
|---|---|---|---|---|
| 0.8 | 100 | 13.9 21.4 20.2 19.9 21.8 22.0 | .70 .27 .39 .58 .46 .45 | 42.5k |
| 0.8 | 101 | 15.2 20.4 20.9 20.3 19.6 20.3 | .63 .31 .28 .40 .51 .43 | 52.5k |
| 0.9 | 100 | 15.9 20.4 20.7 18.3 20.7 18.6 | .57 .34 .43 .58 .43 .60 | 15k |
| 0.9 | 101 | 14.6 21.8 22.0 22.1 20.0 18.9 | .59 .07 .10 .16 .48 .62 | 27.5k |
| 0.95 | 100 | 16.4 21.9 21.7 21.8 21.4 19.6 | .48 .05 .20 .09 .22 .43 | 40k |
| 0.95 | 101 | 17.8 22.3 22.1 22.0 21.9 19.5 | .36 .03 .06 .07 .06 .37 | 25k |

Findings: higher gamma -> fewer collisions (a crash forfeits the rest of the episode's reward, which a short horizon discounts away). Q-values converge to plausible levels (~16 at gamma 0.95; no divergence), losses fall, yet collision rates climb again late in training, also in the training episodes. Interpretation (hypothesis): the 50k replay buffer forgets early crash transitions once the policy rarely crashes, so crash risk is underestimated and the policy turns aggressive. Pilot 2 tests a buffer holding the whole run.
Throughput fell to 30-46 steps/s per process under machine load (14 processes); ~27-33 min per 60k run.
