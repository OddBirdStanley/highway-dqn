# Evaluation results (test split)

Common evaluation reward (collision reward -1) for every policy; 100 episodes per policy and density on the same scenario seeds.

DQN rows: mean ± SD across training seeds (each seed's mean over episodes), with the per-seed range in parentheses; 95% t-intervals across seeds are in summary.csv. Baseline rows: mean over episodes [95% percentile bootstrap interval, 10000 resamples, seed 20261128].

## Main comparison

### Collision rate (%)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| Random | 72.0 [63.0, 81.0] | 97.0 [93.0, 100.0] | 98.0 [95.0, 100.0] |
| Rule-based | 0.0 [0.0, 0.0] | 11.0 [5.0, 18.0] | 80.0 [72.0, 88.0] |
| DQN main (collision reward -1; 3 seeds) | 2.7 ± 4.6 (0.0–8.0) | 4.0 ± 5.3 (0.0–10.0) | 55.3 ± 10.5 (45.0–66.0) |

### Collision-free completion rate (%)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| Random | 28.0 [19.0, 37.0] | 3.0 [0.0, 7.0] | 2.0 [0.0, 5.0] |
| Rule-based | 100.0 [100.0, 100.0] | 89.0 [82.0, 95.0] | 20.0 [12.0, 28.0] |
| DQN main (collision reward -1; 3 seeds) | 97.3 ± 4.6 (92.0–100.0) | 96.0 ± 5.3 (90.0–100.0) | 44.7 ± 10.5 (34.0–55.0) |

### Distance travelled (m)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| Random | 449 [408, 489] | 266 [234, 300] | 157 [138, 179] |
| Rule-based | 756 [741, 771] | 643 [627, 657] | 335 [300, 373] |
| DQN main (collision reward -1; 3 seeds) | 676 ± 53 (641–737) | 636 ± 7 (629–643) | 439 ± 24 (419–466) |

### Average speed (m/s)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| Random | 24.91 [24.48, 25.34] | 24.58 [24.12, 25.04] | 23.87 [23.39, 24.35] |
| Rule-based | 25.20 [24.71, 25.69] | 21.88 [21.59, 22.17] | 21.24 [20.99, 21.50] |
| DQN main (collision reward -1; 3 seeds) | 22.70 ± 2.07 (21.37–25.08) | 21.55 ± 0.59 (21.21–22.23) | 21.28 ± 0.52 (20.68–21.63) |

### Lane changes per minute

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| Random | 17.53 [16.08, 18.95] | 17.23 [15.34, 19.10] | 18.60 [16.02, 21.18] |
| Rule-based | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| DQN main (collision reward -1; 3 seeds) | 16.03 ± 20.45 (2.70–39.58) | 6.89 ± 5.32 (2.86–12.92) | 7.11 ± 1.88 (5.59–9.21) |

### Episode return (common reward)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| Random | 14.58 [13.12, 15.99] | 8.27 [7.17, 9.42] | 4.62 [3.95, 5.37] |
| Rule-based | 25.11 [24.69, 25.53] | 21.90 [21.34, 22.37] | 11.01 [9.75, 12.35] |
| DQN main (collision reward -1; 3 seeds) | 23.44 ± 1.39 (22.31–24.99) | 22.27 ± 0.17 (22.16–22.47) | 14.93 ± 0.84 (14.32–15.89) |

### Crash types (episode counts, summed over training seeds)

| Policy | Density | Collisions | rear_end | struck_from_behind | lane_change | side | unknown |
|---|---|---|---|---|---|---|---|
| Random | light | 72/100 | 29 | 0 | 43 | 0 | 0 |
| Random | moderate | 97/100 | 43 | 0 | 54 | 0 | 0 |
| Random | dense | 98/100 | 54 | 0 | 41 | 3 | 0 |
| Rule-based | light | 0/100 | 0 | 0 | 0 | 0 | 0 |
| Rule-based | moderate | 11/100 | 11 | 0 | 0 | 0 | 0 |
| Rule-based | dense | 80/100 | 78 | 0 | 0 | 2 | 0 |
| DQN main (collision reward -1; 3 seeds) | light | 8/300 | 8 | 0 | 0 | 0 | 0 |
| DQN main (collision reward -1; 3 seeds) | moderate | 12/300 | 12 | 0 | 0 | 0 | 0 |
| DQN main (collision reward -1; 3 seeds) | dense | 166/300 | 143 | 0 | 23 | 0 | 0 |

## Collision-penalty experiment (training reward varies; evaluation reward fixed)

### Collision rate (%)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | 13.0 ± 5.2 (10.0–19.0) | 43.0 ± 22.7 (17.0–59.0) | 87.7 ± 16.2 (69.0–98.0) |
| DQN main (collision reward -1; 3 seeds) | 2.7 ± 4.6 (0.0–8.0) | 4.0 ± 5.3 (0.0–10.0) | 55.3 ± 10.5 (45.0–66.0) |
| DQN pen3 (collision reward -3; 3 seeds) | 0.7 ± 1.2 (0.0–2.0) | 4.7 ± 4.7 (1.0–10.0) | 55.3 ± 8.4 (50.0–65.0) |
| DQN pen10 (collision reward -10; 3 seeds) | 0.3 ± 0.6 (0.0–1.0) | 1.0 ± 0.0 (1.0–1.0) | 54.3 ± 10.7 (42.0–61.0) |

### Collision-free completion rate (%)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | 87.0 ± 5.2 (81.0–90.0) | 57.0 ± 22.7 (41.0–83.0) | 12.3 ± 16.2 (2.0–31.0) |
| DQN main (collision reward -1; 3 seeds) | 97.3 ± 4.6 (92.0–100.0) | 96.0 ± 5.3 (90.0–100.0) | 44.7 ± 10.5 (34.0–55.0) |
| DQN pen3 (collision reward -3; 3 seeds) | 99.3 ± 1.2 (98.0–100.0) | 95.3 ± 4.7 (90.0–99.0) | 44.7 ± 8.4 (35.0–50.0) |
| DQN pen10 (collision reward -10; 3 seeds) | 99.7 ± 0.6 (99.0–100.0) | 99.0 ± 0.0 (99.0–99.0) | 45.7 ± 10.7 (39.0–58.0) |

### Distance travelled (m)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | 777 ± 66 (701–821) | 620 ± 13 (609–635) | 320 ± 66 (268–395) |
| DQN main (collision reward -1; 3 seeds) | 676 ± 53 (641–737) | 636 ± 7 (629–643) | 439 ± 24 (419–466) |
| DQN pen3 (collision reward -3; 3 seeds) | 644 ± 22 (618–661) | 606 ± 11 (600–618) | 420 ± 37 (378–446) |
| DQN pen10 (collision reward -10; 3 seeds) | 641 ± 15 (627–657) | 611 ± 12 (600–624) | 420 ± 30 (392–451) |

### Average speed (m/s)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | 27.20 ± 2.64 (24.22–29.24) | 25.57 ± 2.83 (22.30–27.39) | 24.66 ± 2.30 (22.09–26.55) |
| DQN main (collision reward -1; 3 seeds) | 22.70 ± 2.07 (21.37–25.08) | 21.55 ± 0.59 (21.21–22.23) | 21.28 ± 0.52 (20.68–21.63) |
| DQN pen3 (collision reward -3; 3 seeds) | 21.51 ± 0.78 (20.61–22.02) | 20.70 ± 0.25 (20.43–20.92) | 20.78 ± 0.53 (20.30–21.35) |
| DQN pen10 (collision reward -10; 3 seeds) | 21.36 ± 0.51 (20.91–21.91) | 20.42 ± 0.36 (20.10–20.81) | 20.50 ± 0.42 (20.18–20.97) |

### Lane changes per minute

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | 7.40 ± 2.97 (4.06–9.75) | 10.22 ± 5.57 (4.05–14.90) | 11.40 ± 5.14 (5.72–15.72) |
| DQN main (collision reward -1; 3 seeds) | 16.03 ± 20.45 (2.70–39.58) | 6.89 ± 5.32 (2.86–12.92) | 7.11 ± 1.88 (5.59–9.21) |
| DQN pen3 (collision reward -3; 3 seeds) | 4.06 ± 3.09 (1.74–7.57) | 7.48 ± 8.34 (2.27–17.10) | 7.46 ± 1.65 (6.04–9.28) |
| DQN pen10 (collision reward -10; 3 seeds) | 29.74 ± 15.02 (18.34–46.76) | 13.37 ± 5.31 (7.68–18.20) | 5.81 ± 3.24 (2.26–8.61) |

### Episode return (common reward)

| Policy | Light | Moderate | Dense |
|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | 25.68 ± 1.53 (23.91–26.67) | 20.55 ± 0.97 (19.62–21.56) | 10.29 ± 2.75 (8.20–13.41) |
| DQN main (collision reward -1; 3 seeds) | 23.44 ± 1.39 (22.31–24.99) | 22.27 ± 0.17 (22.16–22.47) | 14.93 ± 0.84 (14.32–15.89) |
| DQN pen3 (collision reward -3; 3 seeds) | 22.01 ± 0.77 (21.14–22.60) | 21.31 ± 0.16 (21.14–21.45) | 14.37 ± 1.57 (12.57–15.43) |
| DQN pen10 (collision reward -10; 3 seeds) | 22.15 ± 0.32 (21.90–22.51) | 21.51 ± 0.30 (21.21–21.80) | 14.33 ± 1.25 (13.21–15.69) |

### Crash types (episode counts, summed over training seeds)

| Policy | Density | Collisions | rear_end | struck_from_behind | lane_change | side | unknown |
|---|---|---|---|---|---|---|---|
| DQN pen0 (collision reward 0; 3 seeds) | light | 39/300 | 20 | 0 | 19 | 0 | 0 |
| DQN pen0 (collision reward 0; 3 seeds) | moderate | 129/300 | 88 | 0 | 41 | 0 | 0 |
| DQN pen0 (collision reward 0; 3 seeds) | dense | 263/300 | 208 | 0 | 54 | 1 | 0 |
| DQN main (collision reward -1; 3 seeds) | light | 8/300 | 8 | 0 | 0 | 0 | 0 |
| DQN main (collision reward -1; 3 seeds) | moderate | 12/300 | 12 | 0 | 0 | 0 | 0 |
| DQN main (collision reward -1; 3 seeds) | dense | 166/300 | 143 | 0 | 23 | 0 | 0 |
| DQN pen3 (collision reward -3; 3 seeds) | light | 2/300 | 1 | 0 | 1 | 0 | 0 |
| DQN pen3 (collision reward -3; 3 seeds) | moderate | 14/300 | 10 | 0 | 4 | 0 | 0 |
| DQN pen3 (collision reward -3; 3 seeds) | dense | 166/300 | 145 | 0 | 21 | 0 | 0 |
| DQN pen10 (collision reward -10; 3 seeds) | light | 1/300 | 1 | 0 | 0 | 0 | 0 |
| DQN pen10 (collision reward -10; 3 seeds) | moderate | 3/300 | 1 | 0 | 2 | 0 | 0 |
| DQN pen10 (collision reward -10; 3 seeds) | dense | 163/300 | 148 | 0 | 14 | 1 | 0 |
