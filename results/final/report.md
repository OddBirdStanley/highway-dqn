# Frozen final evaluation

1800 held-out episodes across three densities, three training seeds and two conditions.
Existing validation-selected checkpoints; no retraining or selection on final outcomes.

Collision rates are mean +/- sample SD across three training seeds (100 = 100%).

| Density | Standard collisions (%) | Candidate collisions (%) | Candidate minus standard (pp) | Standard distance (m) | Candidate distance (m) |
|---|---:|---:|---:|---:|---:|
| light | 9.7 +/- 1.5 | 21.0 +/- 12.3 | +11.3 | 736.8 | 781.4 |
| moderate | 1.7 +/- 1.2 | 2.3 +/- 2.5 | +0.7 | 605.9 | 545.6 |
| dense | 54.0 +/- 4.4 | 4.3 +/- 1.5 | -49.7 | 426.7 | 473.6 |

The candidate uses 15/20/25/30 m/s targets; the control uses 20/25/30. Both use mixed-density vanilla DQN and unchanged rewards/observations.
All seeds and density rows remain in episodes.csv and per_run.csv. The summary includes return, speed, completion and lane-change metrics.
Three training seeds limit generalization. A selected success clip does not establish an overall safety improvement; assess light, moderate and dense traffic separately.

## Matched demonstrations

Selection rules were frozen before evaluation. Clips illustrate outcomes and are not unbiased performance estimates.
The comparison videos show the standard control above the candidate, synchronized in real time; the shorter episode holds its final state.

- improvement: training seed 0, dense, scenario 3000000000. [MP4](videos/improvement_comparison.mp4), [GIF](videos/improvement_comparison.gif). Eligible pairs: 171.
- remaining_failure: training seed 0, light, scenario 3000000006. [MP4](videos/remaining_failure_comparison.mp4), [GIF](videos/remaining_failure_comparison.gif). Eligible pairs: 83.

protocol.json freezes configurations, checkpoint/source hashes, exact scenarios, versions and the freshness audit. provenance/ archives the source and run metadata. videos/manifest.json binds replay metrics and media hashes to the evaluation.
