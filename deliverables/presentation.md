# Learning to Navigate Highway Traffic with Deep Q-Networks: final presentation

About 15 minutes plus Q&A, 18 slides. Figure paths are relative to `deliverables/`. Video paths are relative to the repository root.

**Number conventions (used on every slide).** All results are on the test split: 100 episodes per density per policy, on the same scenario seeds for every policy, scored with the common evaluation reward (collision reward −1). DQN cells: mean ± SD across 3 training seeds, with the per-seed range in parentheses. Baseline cells: mean over episodes, with the 95 % bootstrap interval in brackets. Sources: `results/test/tables.md`, `summary.csv`, `per_run.csv`, `crash_types.csv`, `EXPERIMENT_LOG.md`, `VALIDATION.md`.

## Timing plan

| Part | Slides | Time | Ends at |
|---|---|---|---|
| 1. Introduction | 1–2 | 1:10 | 1:10 |
| 2. Project overview | 3–4 | 1:30 | 2:40 |
| 3. Research and development process | 5–9 | 4:10 | 6:50 |
| 4. Results and analysis | 10–15 | 5:10 | 12:00 |
| 5. Innovation and impact | 16 | 0:50 | 12:50 |
| 6. Reflection and learning | 17 | 0:50 | 13:40 |
| 7. Conclusion and Q&A | 18 | 0:50 | 14:30 |
| Buffer | | 0:30 | 15:00 |

Slide 10 gets 1:00. Slide 1 gets 0:30, and slides 2 and 4 get 0:40 each. Every other slide gets 0:50.

---

# Part 1: Introduction

## Slide 1 — Learning to Navigate Highway Traffic with Deep Q-Networks

- [Team name]
- [Member A] · [Member B] · [Member C]
- A Deep Q-Network that chooses lane changes and speed changes in simulated highway traffic
- Simulator: HighwayEnv `highway-fast-v0`; agent written in PyTorch

**Visual:** `results/videos/test_dqn_main_seed0_moderate_success1_2000000000.mp4` (looped, muted; still fallback `figures/scene_dqn_moderate.png`)

**Speaker notes:** We are [Team name]: [Member A], [Member B] and [Member C]. Our project trained a Deep Q-Network to drive on a simulated three-lane highway. Once per second it decides whether to change lanes, speed up, slow down or keep going. The green car in the clip is our trained agent on a test scenario it never saw during training. In the next fifteen minutes we show how we built and evaluated it, what worked and where it still fails.

## Slide 2 — Recap and agenda

- Question from our proposal: can a learned policy keep travel efficient and collisions rare across traffic densities?
- Trained in moderate traffic; tested in light, moderate and dense traffic
- Compared with a random policy and a rule-based lane-keeping policy, using the same inputs and the same test scenarios
- Second experiment: training collision penalty of 0, −1, −3 or −10, with equal training budgets
- Agenda: problem and objectives → method and process → results → innovation → reflection → conclusion and questions

**Visual:** `figures/scene_dqn_moderate.png` (small, beside the agenda)

**Speaker notes:** Here is a quick recap of what we proposed. We train in moderate traffic only, then test whether the policy still works when traffic gets lighter or denser. Two simple policies give reference points: random driving and a hand-written lane keeper. A second experiment changes how strongly crashes are penalised during training. The short answer: the DQN is better on average at the density it was trained on, but dense traffic is still not solved.

---

# Part 2: Project Overview

## Slide 3 — The problem: safe and efficient highway decisions

- Every second, choose 1 of 5 actions: lane left, lane right, keep lane and target speed (IDLE), faster, slower
- Consequences are delayed: brake behind a slower car now, or change lanes to pass it
- Two goals conflict: progress (speed, distance) against avoiding collisions
- Input is numbers only: presence, position and velocity of the ego car and 4 nearby vehicles
- Lane and speed choice is the tactical layer of automated driving; Hoel, Wolff and Laine (2018) learned it with DQN for a truck-trailer

**Visual:** `figures/scene_dqn_moderate.png`

**Speaker notes:** The problem is tactical decision-making on a highway, not steering or throttle control. The simulator's built-in controllers turn each of our five meta-actions into motion, so the agent only decides what to do, not how to do it. The difficulty is that good decisions pay off later: slowing down behind a slower car costs speed now but avoids a crash a few seconds later. Driving fast and avoiding crashes pull in opposite directions, and the reward has to balance them. Hoel, Wolff and Laine showed in 2018 that a DQN can learn this kind of decision for a truck-trailer, and their work was our starting point.

## Slide 4 — Objectives and expected outcomes

| Objective | How we measure it |
|---|---|
| Train a DQN on a 25-value kinematic observation | learning curves, validation return |
| Beat random and rule-based driving on the same inputs and scenarios | collision rate, collision-free completion, distance, speed, lane changes per minute, common-reward return |
| Generalise: train at moderate, test at light, moderate and dense | 100 test episodes per density, 3 training seeds |
| Measure the effect of the collision penalty (0, −1, −3, −10) | same metrics, equal budgets, common evaluation reward |
| Deliver code, results, plots and videos | successes and common failures on video |

**Visual:** table only (no figure)

**Speaker notes:** These objectives come directly from our proposal. The expected outcome was a learned policy that keeps collisions low and travel efficient at all three densities. We measure everything per episode and always read collision rate and distance together, because a policy can avoid crashes simply by being slow. Every policy is scored with the same default reward, even when it was trained with a different collision penalty, so the numbers can be compared directly.

---

# Part 3: Research and Development Process

## Slide 5 — Simulator, observation and actions

| Item | Setting |
|---|---|
| Simulator | `highway-fast-v0`, library defaults pinned: 3 lanes, 20 vehicles, 30 s episodes |
| Decisions | 1 Hz (simulation 5 Hz), so at most 30 decisions per episode |
| Observation | 5 slots × [presence, x, y, vx, vy], normalised, flattened to 25 values; ego x zeroed |
| Actions | LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER; target speeds 20 / 25 / 30 m/s |
| Densities | `vehicles_density` light 0.6, moderate 1.0 (training), dense 1.5 |
| Reward | default: collision −1, right lane 0.1, high speed 0.4, normalised to [0, 1] per step |

**Visual:** `figures/scene_dqn_moderate.png`

**Speaker notes:** We kept the simulator's defaults and pinned them in code, so a library upgrade cannot change them silently. Traffic follows standard car-following and lane-change models. In this fast variant, traffic vehicles cannot crash into each other; only crashes involving our car count. The observation covers our car and the four nearest vehicles, and vehicles more than 10 m behind are not visible. Note the lowest target speed of 20 m/s: it explains many of the crashes we show later.

## Slide 6 — Agents and evaluation protocol

- DQN: 25 → 128 → 128 → 5 Q-values, ε-greedy, replay buffer, target network copied every 500 steps, Huber loss
- A crash stops bootstrapping; the 30 s time limit does not
- Random baseline: uniform over the 5 actions
- Rule-based baseline: never changes lanes; picks SLOWER, FASTER or IDLE from gap, headway and time to collision; thresholds tuned on validation seeds (24 combinations × 50 episodes)
- Disjoint seeds for training, validation and test; checkpoint = best mean validation return; test seeds used once, at the end
- 3 training seeds per configuration; every policy evaluated greedily on the same 100 test scenarios per density

**Visual:** none (text slide)

**Speaker notes:** The DQN is the standard version from the proposal: two hidden layers of 128 units, experience replay and a separate target network. One detail matters: a crash is a true end state, but the 30-second limit is an arbitrary cut-off, so we keep bootstrapping through it. The rule-based policy is the lane keeper from the proposal, and we tuned its thresholds just as carefully as the DQN's settings, on the same validation seeds. We used test seeds only once, for the final evaluation. Because every policy drives the same 100 scenarios, the comparisons are paired.

## Slide 7 — Pilot runs chose the final settings

- Pilot: 60k steps, seeds 100 and 101 (separate from the final seeds), γ = 0.8, 0.9, 0.95, 0.99
- Higher γ → fewer collisions: a crash forfeits the rest of the episode's reward, which a short horizon discounts away
- Collisions rose again late in training: γ 0.95 ended at .43 and .37 after lows of .05 and .03
- Hypothesis: the 50k buffer forgets early crashes. A 200k buffer, holding every transition, lowered late collisions in all four pairs
- Halving the learning rate slowed learning but did not remove the oscillation
- Final settings: γ 0.99, buffer 200k, lr 5e-4, batch 64, ε 1 → 0.05 over the first 30 %, 60,000 interactions per run, 50 validation episodes every 2,500 steps

**Visual:** `figures/pilot_learning_curves.png`

**Speaker notes:** The proposal left the training budget and settings to a pilot study, so we ran one on its own seeds. The discount factor mattered most: with a short horizon the agent barely notices that a crash wipes out the rest of the episode. We also saw something unexpected: collision rates crept back up late in training, even though the loss kept falling. Our hypothesis is that the replay buffer forgets early crashes once the agent rarely crashes. A buffer large enough to hold the whole run reduced the effect but did not remove it, so it is only part of the explanation. Picking the checkpoint on validation data protects the final models from this late drift.

## Slide 8 — Change of plan: restoring the proposal's scope

- The generated project notebook had drifted to a different question: *which* vehicles a DQN should observe
- It also changed the environment (custom 120 m sensor, 10 Hz simulation and 5 Hz policy, 30 vehicles) and chose checkpoints by lowest collision rate, which would have masked the penalty experiment
- Missing: both baselines, the penalty experiment, a common evaluation reward and the videos
- We restored the proposal's scope and reused the sound parts: DQN core, seed ranges, episode metrics
- The drifted study was kept as an out-of-scope appendix
- Appendix result: collision rates of 0.93–1.00 in moderate and dense traffic; the crash partner was observed 1 s before impact in 669/670, 750/763 and 692/715 crashes, so the study cannot answer its own question

**Visual:** `figures/appendix_selection_collision_progress.png`

**Speaker notes:** This was our biggest change of plan. When we checked the project notebook against our proposal, we found it had moved to a different research question and to different simulator settings. Its checkpoint rule, lowest collision rate, would have hidden the very trade-off our penalty experiment measures. We rewrote the project to match the proposal and kept the parts that were sound. The original study is kept as an appendix. Its agents collided in over 90 % of moderate and dense episodes, and the crash partner was almost always in view, so it says nothing about which vehicles to observe.

## Slide 9 — Challenges and how we handled them

| Challenge | What we did |
|---|---|
| Collision rate oscillating late in training (pilots) | larger replay buffer; checkpoint chosen on validation every 2,500 steps |
| Crash type misread after impact: both cars brake, and a faster ego slides through its partner, so a rear-end looks like "struck from behind" | classify each crash at the simulation frame where it happens |
| Black video frames under the headless SDL "dummy" driver | re-enable the off-screen viewer; rendering does not change the simulation |
| Lane dashes strobed in the videos, so cars looked as if they drove backwards | render-only fix: longer lane dashes while recording, real-time playback, a caption |
| Fair comparisons need identical scenarios | determinism checks: same policy and seed give the same episode; pilot-2 runs bit-identical to pilot 1 until the buffer would overwrite; every video re-simulated and matched to its logged episode |
| Stale or mixed results | evaluation refuses runs with mismatched configs; cached results keyed by seeds, checkpoint hash and code hash |
| Machine load: 30–46 steps/s per process | about 27–33 min per 60k-step pilot run; parallel processes |

**Visual:** `figures/scene_rule_dense_crash.png` (a crash frame)

**Speaker notes:** Several problems looked minor but would have quietly corrupted the results. Crash classification is a good example. If you check the geometry at the end of a one-second step, the cars have already slid past each other, and many rear-end crashes get labelled as being hit from behind. Video rendering produced black frames on our headless machine until we re-enabled drawing in the off-screen viewer. We relied on determinism throughout: a repeated run must reproduce the same episode exactly, and every video is checked against the logged episode it claims to show.

---

# Part 4: Results and Analysis

## Slide 10 — Training density: fewer crashes, similar distance

Moderate traffic:

| Policy | Collision % | Distance (m) | Avg speed (m/s) | Lane changes/min | Return |
|---|---|---|---|---|---|
| Random | 97.0 [93.0, 100.0] | 266 [234, 300] | 24.58 | 17.23 | 8.27 |
| Rule-based | 11.0 [5.0, 18.0] | 643 [627, 657] | 21.88 | 0.00 | 21.90 |
| DQN | 4.0 ± 5.3 (0.0–10.0) | 636 ± 7 (629–643) | 21.55 | 6.89 | 22.27 |

- The DQN's collision rate is less than half the rule-based rate, over about the same distance
- Per seed: 0.0, 2.0 and 10.0 %; the worst seed falls inside the rule-based interval
- All 12 DQN crashes (out of 300 episodes) are rear-ends

**Visual:** `figures/tradeoff_by_density.png` (middle panel); clip `results/videos/test_dqn_main_seed0_moderate_success1_2000000000.mp4`

**Speaker notes:** This is the main result, at the density we trained on. The DQN crashes in 4 % of episodes, against 11 % for the rule-based policy and 97 % for random driving, and it covers about the same distance: 636 against 643 metres. It does this by changing lanes, about seven times a minute, instead of queueing behind slower cars. Keep the seed spread in mind, though: two seeds are at 0 and 2 %, the third is at 10 %, inside the rule-based interval. So the defensible claim is that the DQN is safer on average and in two of three seeds.

## Slide 11 — Across densities: dense traffic is hard, light traffic shows a gap

| Density | Collision %: rule-based | Collision %: DQN | Distance: rule-based (m) | Distance: DQN (m) |
|---|---|---|---|---|
| Light | 0.0 [0.0, 0.0] | 2.7 ± 4.6 (0.0–8.0) | 756 [741, 771] | 676 ± 53 (641–737) |
| Moderate | 11.0 [5.0, 18.0] | 4.0 ± 5.3 (0.0–10.0) | 643 [627, 657] | 636 ± 7 (629–643) |
| Dense | 80.0 [72.0, 88.0] | 55.3 ± 10.5 (45.0–66.0) | 335 [300, 373] | 439 ± 24 (419–466) |

- Dense: the DQN crashes less and travels further than the rule, but more than half its episodes still end in a crash
- Light: the rule is perfect; the DQN drives slower than it needs to (22.70 vs 25.20 m/s) and still crashes in 2.7 %
- Random driving collides in 72.0 / 97.0 / 98.0 % of episodes (light / moderate / dense)

**Visual:** `figures/tradeoff_by_density.png` (all six metrics in `figures/test_main_comparison.png` as backup)

**Speaker notes:** Now the generalisation question. In dense traffic every policy struggles: the DQN still beats the rule on crashes and on distance, but crashes in 55 % of episodes. In light traffic the picture flips. The simple lane keeper never crashes and drives furthest, while the DQN, trained only in moderate traffic, is more cautious than it needs to be. Its fastest seed reaches 25.08 m/s and 737 m, but it is also the only light-traffic seed that crashes, at 8 %. So the honest answer to our research question is yes at the training density, partly in light traffic and no in dense traffic.

## Slide 12 — Why crashes happen: mostly rear-ends

Dense traffic, crash types at the crash frame:

| Policy | Collisions | rear_end | lane_change | side |
|---|---|---|---|---|
| Random | 98/100 | 54 | 41 | 3 |
| Rule-based | 80/100 | 78 | 0 | 2 |
| DQN (3 seeds) | 166/300 | 143 | 23 | 0 |

- The lowest target speed is 20 m/s, so a car boxed in behind a slower leader cannot slow down enough
- The lane keeper cannot escape: all 11 of its moderate-density crashes are rear-ends
- The DQN escapes some of these traps by changing lanes, but lane changes add crashes of their own (23 of 166)
- No "struck from behind" crashes for any policy

**Visual:** `figures/test_crash_types.png`; clips on the same scenario: `results/videos/test_rule_based_dense_failure1_2000000000.mp4` and `results/videos/test_dqn_main_seed0_dense_failure1_2000000000.mp4`

**Speaker notes:** Most crashes are rear-ends, for both trained and hand-written policies. The cause is partly in the action space: the slowest speed a car can request is 20 m/s, so once it is stuck behind a slower vehicle, braking alone cannot prevent the collision. That is why the lane keeper, which never changes lanes, crashes in 80 % of dense episodes. The two clips show the same dense scenario for both policies, and both end in a rear-end crash. The DQN avoids some of these traps by changing lanes, but in dense traffic the lane change itself causes 23 of its 166 crashes.

## Slide 13 — How the DQN drives, and how much seeds differ

- Moderate traffic: the DQN mixes lane changes with SLOWER; the rule-based policy mostly holds IDLE
- Light traffic: one seed weaves, with 39.58 lane changes per minute against 2.70 and 5.82 for the others
- The reward has no lane-change cost (`lane_change_reward` 0), so weaving is never penalised
- Large seed-to-seed spread with 3 seeds: moderate collisions 0.0–10.0 %, light speed 21.37–25.08 m/s
- So we treat the training seed as the unit: mean ± SD, per-seed range, a dot per seed on every chart

**Visual:** `figures/test_actions_moderate.png`; clip `results/videos/test_dqn_main_seed0_light_weaving_2000000005.mp4` (29 lane changes, no crash)

**Speaker notes:** The action shares show different strategies. The rule keeps its lane and adjusts speed, while the DQN changes lanes regularly and slows down often. In light traffic one seed weaves from lane to lane about 40 times a minute without crashing. The reward never asks for smooth driving, so this is a valid solution from the agent's point of view. The bigger lesson is variability: three runs with identical settings can behave very differently. That is why we report every seed, not only the mean.

## Slide 14 — Collision-penalty experiment

| Training collision reward c | Collision %: moderate | Collision %: dense | Avg speed (m/s): moderate | Distance (m): moderate |
|---|---|---|---|---|
| 0 | 43.0 ± 22.7 (17.0–59.0) | 87.7 ± 16.2 (69.0–98.0) | 25.57 ± 2.83 | 620 ± 13 |
| −1 (main) | 4.0 ± 5.3 (0.0–10.0) | 55.3 ± 10.5 (45.0–66.0) | 21.55 ± 0.59 | 636 ± 7 |
| −3 | 4.7 ± 4.7 (1.0–10.0) | 55.3 ± 8.4 (50.0–65.0) | 20.70 ± 0.25 | 606 ± 11 |
| −10 | 1.0 ± 0.0 (1.0–1.0) | 54.3 ± 10.7 (42.0–61.0) | 20.42 ± 0.36 | 611 ± 12 |

- From 0 to −1: moderate collisions fall from 43.0 to 4.0 %, at a cost of about 4 m/s
- Beyond −1: speed drops a little further, with no clear safety gain beyond the seed spread
- Dense traffic stays near 55 % for every penalised variant
- Same budget (60,000 steps) and seeds; all evaluated with the common reward

**Visual:** `figures/test_penalty.png`; clip `results/videos/test_dqn_pen0_seed0_moderate_aggressive_2000000001.mp4` (c = 0, lane-change crash)

**Speaker notes:** The proposal asked how the collision penalty changes behaviour. Going from no penalty to the default −1 is the big step: collisions at moderate density fall by a factor of about ten, and the agent gives up about 4 m/s. The clip shows the c = 0 agent driving fast and crashing during a lane change. Stronger penalties make the agent a little slower again, but their safety gains are within the seed-to-seed spread. At −10, all three seeds sit at 1 % in moderate traffic, but two of the −1 seeds are about as low, at 0 and 2 %. In dense traffic no penalty helps.

## Slide 15 — Why stronger penalties stop helping

| c | Crash-step penalty −c/(0.5−c) | Speed weight 0.4/(0.5−c) |
|---|---|---|
| 0 | 0 | 0.8 |
| −1 | 0.67 | 0.27 |
| −3 | 0.86 | 0.11 |
| −10 | 0.95 | 0.04 |

- With `normalize_reward=True`, every step reward is mapped into [0, 1], whatever c is
- The crash penalty saturates below 1, while the speed incentive shrinks toward 0
- So a larger |c| mostly makes the agent slower, not safer
- Even c = 0 punishes crashes: a crash ends the episode and forfeits all later rewards
- In dense traffic, the 20 m/s floor and the limited view, not the penalty size, are the likely limit (hypothesis)

**Visual:** `figures/penalty_reward_weights.png`

**Speaker notes:** The explanation is in the simulator's reward normalisation. HighwayEnv rescales every step reward into the range zero to one. Raising the penalty from −1 to −10 therefore only moves the per-step crash penalty from 0.67 to 0.95, while the weight on speed falls from 0.27 to 0.04. In effect, the experiment changes the ratio of crash penalty to speed reward, and beyond −1 that mainly removes the incentive to drive fast. That the penalised variants all stay near 55 % in dense traffic fits our reading that something else limits them there, but we have not tested that directly.

---

# Part 5: Innovation and Impact

## Slide 16 — What is new, and where it applies

- Not a new algorithm: the contribution is a careful, paired evaluation of a standard DQN
- Same observation, same test scenarios and one common reward for every policy, whatever it was trained on
- Training seeds as the unit of variability; test seeds used once
- Shows that in HighwayEnv the collision penalty and the speed incentive are coupled through normalisation, a pitfall when tuning penalties
- A failure taxonomy read at the crash frame, and videos verified against logged episodes
- Possible uses: reward-design checks for RL driving, a reproducible baseline for tactical-decision studies, and a warning about action-space limits such as a speed floor

**Visual:** `figures/penalty_reward_weights.png` (left panel)

**Speaker notes:** We did not invent a new learning method; our contribution is in how we tested one. A single run scored on its own training reward would have hidden several of our findings. With three seeds, paired scenarios and a common reward, we can tell which conclusions hold up. The normalisation finding should be useful to anyone who tunes collision penalties in this simulator: a bigger number does not mean a bigger penalty in the way you would expect. The real-world relevance is indirect, because this is a simplified simulator, but the lessons on reward design and action-space limits carry over to more realistic setups.

---

# Part 6: Reflection and Learning

## Slide 17 — Reflection and learning

- Skills: DQN from scratch in PyTorch, experiment design with disjoint seeds, reproducible pipelines (tests, caching, config guards), statistics with few seeds
- Insight: the fine print of the reward (normalisation) shaped the penalty result more than the penalty value did
- Insight: in dense traffic, action-space limits (the 20 m/s floor) matter as much as the learner
- Unexpected: collision rates rising late in training while the loss fell; lane weaving; large differences between seeds
- Process lesson: check generated code against the proposal early; ours had drifted to another question
- With more time: more seeds, and an earlier scope review

**Visual:** `figures/learning_curves.png`

**Speaker notes:** Technically, we learned to build and debug a full DQN pipeline and, just as important, to make its results reproducible. The most useful insight was that small details of the environment, such as reward normalisation and the lowest target speed, explained more of our results than the learning algorithm did. Several findings surprised us: training could get worse while the loss looked fine, an agent could weave constantly without crashing, and identical settings gave very different agents. On process, we learned to check generated or inherited work against the plan before building on it.

---

# Part 7: Conclusion and Q&A

## Slide 18 — Conclusion and questions

- Training density: 4.0 % collisions against 11.0 % for the rule-based policy, over about the same distance (636 vs 643 m)
- Dense traffic is not solved by any policy (DQN 55.3 %, rule-based 80.0 %), and most crashes are rear-ends
- Light traffic shows a generalisation gap (rule-based 0.0 % and 756 m; DQN 2.7 % and 676 m)
- Collision penalty: a big gain from 0 to −1 and little beyond, largely because normalisation shrinks the speed incentive
- Next steps (proposed, untested): more seeds, lower target speeds, a lane-change cost, training on mixed densities, observing vehicles behind
- Questions and feedback welcome

**Visual:** `figures/tradeoff_by_density.png`

**Speaker notes:** To summarise: at the density it was trained on, our DQN crashes less than half as often as a tuned rule-based driver while covering about the same distance. It does not solve dense traffic, partly because of the action space, and it is more cautious than necessary in light traffic. Raising the collision penalty beyond the default mostly slows the agent down, because of how the simulator normalises rewards. The next steps follow directly from these failure modes, and none of them is tested yet. Thank you; we are happy to take questions.

---

# Backup / Q&A preparation

**1. With only 3 seeds, is the DQN really safer than the rule-based policy at moderate density?**
On average and in two of three seeds, yes. Collisions are 4.0 ± 5.3 % (seeds 0.0, 2.0 and 10.0 %) against 11.0 % [5.0, 18.0] for the rule. The worst seed falls inside the rule's interval. The comparison is paired (same 100 scenarios), but three seeds is thin, and a 95 % t-interval across seeds is very wide. Backup visual: `figures/tradeoff_by_density.png`.

**2. Isn't the rule-based baseline too weak, since it never changes lanes?**
It is the baseline the proposal specified: lane keeping with speed control from the gap ahead. We tuned it as carefully as the DQN (24 threshold combinations × 50 validation episodes; best: return 21.68, collision 0.08, 635 m). It is perfect in light traffic (0.0 %, 756 m), so it is not a straw man. Its crashes are structural: with a 20 m/s floor it cannot follow slower leaders. A lane-changing rule would be a stronger baseline and is a good next step.

**3. Why does every policy fail so often in dense traffic?**
Most crashes are rear-ends: 143 of 166 for the DQN and 78 of 80 for the rule. The lowest target speed of 20 m/s means braking cannot prevent a crash behind a slower leader. The observation shows only the 4 nearest vehicles and nothing more than 10 m behind, which makes escape lane changes partly blind (23 DQN crashes during lane changes). The DQN also never trained at this density. It still beats the rule (55.3 % vs 80.0 %; 439 vs 335 m).

**4. Why is the DQN worse than the rule in light traffic?**
It was trained only at moderate density, so light traffic is a shift in conditions. It drives more cautiously than needed (22.70 vs 25.20 m/s; 676 vs 756 m), and one seed weaves (39.58 lane changes per minute). Its fastest seed (25.08 m/s, 737 m) is the only one that crashes in light traffic (8.0 %). Training on mixed densities is the obvious fix to try.

**5. Why doesn't a −10 penalty beat −1? And with c = 0, are crashes free?**
Reward normalisation: the per-step crash penalty only rises from 0.67 to 0.95, while the speed weight falls from 0.27 to 0.04, so the agent mainly gets slower (21.55 → 20.42 m/s at moderate). At −10 all three seeds sit at 1.0 % in moderate traffic, against 4.0 ± 5.3 % for −1, but two of the −1 seeds are about as low (0.0 and 2.0 %); dense stays at 54.3 % against 55.3 %. With c = 0 a crash still ends the episode and forfeits later rewards. That agent crashes far less than random (43.0 % vs 97.0 % at moderate) but drives fast (25.57 m/s), and 41 of its 129 moderate crashes happen during lane changes.

**6. Is it proven that replay forgetting caused the late-training collisions?**
No, it is a hypothesis. Supporting evidence: runs are bit-identical until the 50k buffer would start overwriting, and the 200k buffer lowered last-block collisions in all four pilot pairs (for example γ 0.99: .28 → .09 and .14 → .05). Against a full explanation: γ 0.95 still degraded, and halving the learning rate did not remove the oscillation. In the final runs, validation-based checkpoint selection guards against late drift.

**7. Why 60,000 steps? Is that enough?**
The proposal fixed the budget after a pilot. Validation returns plateau from about 20k steps, and 60k is the horizon the pilots covered. All configurations get the same budget, as the penalty experiment requires. Longer training was not tested; at γ 0.99 the pilot Q-values were still rising at 60k (mean about 55). Each pilot run took about 27–33 minutes under machine load.

**8. How did you avoid tuning on the test set?**
Seed ranges are disjoint: training below 10⁹, validation from 10⁹, development from 1,000,100,000, test from 2·10⁹. Rule thresholds, DQN hyperparameters and checkpoints were all chosen on validation seeds. The test seeds were evaluated once, after every choice was frozen.

**9. Would this transfer to real driving?**
Not directly. `highway-fast-v0` is simplified: traffic vehicles cannot collide with each other, decisions come at 1 Hz, there are only three target speeds, and the observation is noise-free simulator state for the ego and four nearby vehicles, almost all ahead. What transfers is the method: paired evaluation, a common reward, reporting seeds, and checking how reward normalisation and action limits shape behaviour.

**10. What did the out-of-scope vehicle-selection appendix show?**
It used its own settings (custom 120 m sensor, 10 Hz simulation and 5 Hz policy, 30 vehicles, 150k steps). Its agents collided in 0.96 / 0.95 / 0.93 of moderate episodes and 1.00 / 1.00 / 0.99 of dense episodes (nearest / risk / risk_no_closing). The crash partner was observed 1 s before impact in 669/670, 750/763 and 692/715 crashes. The base agent never learned to avoid collisions, and observation coverage was not the bottleneck, so the study cannot answer which vehicles to observe. Backup visual: `figures/appendix_selection_collision_progress.png`.
