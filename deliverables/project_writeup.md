# Learning to Navigate Highway Traffic with Deep Q-Networks

**[Team name]**: [Member A], [Member B], [Member C]

Final project write-up. All numbers are taken from the saved results in this repository (`results/test/`, `runs/`, `results/rule_*`, `EXPERIMENT_LOG.md`). DQN results are mean ± standard deviation across three training seeds, with the per-seed range in parentheses. Baseline results are the mean over 100 episodes with a 95% bootstrap interval in brackets.

---

## 1. Introduction and Problem Statement

We study tactical decision making for one car (the *ego* vehicle) on a simulated three-lane highway. Once per second the ego picks one of five high-level actions: change lane left, change lane right, keep the current lane and target speed, raise the target speed, or lower it. Built-in low-level controllers turn the chosen action into steering and acceleration. The input is a vector of 25 numbers that describes the ego's own motion and that of up to four nearby vehicles: a presence flag, position and velocity for each. Decisions have delayed consequences. Staying behind a slow car is safe for now, but it can end in a rear-end collision if the leader becomes slower than the ego can go. A lane change can gain speed, but the ego may hit a car in the target lane. The task is to drive efficiently while avoiding collisions, and the question from our proposal is whether a learned policy can keep travel efficient and the collision rate low across traffic densities.

We trained a vanilla Deep Q-Network (DQN) in HighwayEnv's `highway-fast-v0` environment at moderate traffic density, with three training seeds and a budget of 60,000 environment interactions per run. We then compared it with a random policy and a tuned rule-based lane-keeping policy. Every policy was evaluated on the same 100 held-out test scenarios at each of three densities, under one common evaluation reward. At the training density the DQN collided in 4.0 ± 5.3% of episodes (seeds 0.0–10.0%), against 11.0% [5.0, 18.0] for the rule-based policy and 97.0% for the random policy, and it travelled about as far as the rule-based policy (636 m vs. 643 m). In dense traffic all three DQN seeds collided less often than the rule-based policy (55.3 ± 10.5% vs. 80.0%) and travelled further, but half of the episodes still ended in a crash. In light traffic the rule-based policy was better: it never crashed and travelled 756 m, against 676 m for the DQN. A second experiment varied the training collision penalty at equal budgets. Removing the penalty (collision reward 0) produced fast, crash-prone policies. Penalties stronger than the default (−3, −10) mainly lowered speed, with no safety gain beyond the seed-to-seed spread. We trace this to how the environment normalises its reward. Over the whole project, including pilots, validation and testing, we used about 2.36 million environment interactions; 1.56 million of them were training interactions.

## 2. Related Work

Microscopic traffic simulation has long used hand-designed driver models. The Intelligent Driver Model (IDM; Treiber, Hennecke & Helbing, 2000) sets a car's acceleration from its speed, the gap to its leader and the closing speed. MOBIL (Kesting, Treiber & Helbing, 2007) decides lane changes by comparing the accelerations a driver and its neighbours would have before and after the change. These models drive the traffic vehicles in our simulator, and IDM combined with MOBIL is a common reference policy for automated lane-change decisions. Hoel, Wolff and Laine (2018), the starting point named in our proposal, trained a DQN to choose speed and lane-change actions for a simulated truck-trailer combination. On highway driving it matched or beat an IDM + MOBIL reference. They also used a convolutional architecture that treats surrounding vehicles as interchangeable objects. Other work from the same period used deep reinforcement learning (RL) for lane-change decisions or maneuvers. Mirchevska et al. (2018) trained a DQN for high-level lane-change decisions and combined it with formal safety verification of the chosen actions. Wang, Chan and de La Fortelle (2018) learned lane-change maneuvers with RL, arguing that rule-based models can fail in situations their designers did not anticipate. Alizadeh et al. (2019) trained a deep RL agent for lane-change decisions in a dynamic, uncertain highway setting and reported that it outperformed purely heuristic methods when the environment was noisy.

Our learning algorithm is the DQN of Mnih et al. (2015): experience replay, a periodically copied target network and ε-greedy exploration. We use neither Double DQN (van Hasselt, Guez & Silver, 2016) nor prioritized replay (Schaul et al., 2016). Time-limit truncations are bootstrapped rather than treated as terminal, following Pardo et al. (2018). The simulator is HighwayEnv (Leurent, 2018), a widely used benchmark for tactical driving decisions. Henderson et al. (2018) showed that deep RL results vary strongly across random seeds and that reporting practice matters, so we report every training seed individually. We did not develop a new algorithm. We applied a standard method to a standard benchmark, compared it with two simple baselines on identical scenarios, examined how the collision penalty interacts with the environment's reward normalisation, and analysed the resulting driving failures.

## 3. Data Sets

The project uses no fixed data set. All data are interactions generated by the HighwayEnv simulator (highway-env 1.12.1, <https://highway-env.farama.org/>, source <https://github.com/eleurent/highway-env>) through the Gymnasium API.

### 3.1 Simulator and scenarios

`highway-fast-v0` is a straight road with three lanes and 20 traffic vehicles. We keep the library defaults and write them out in `hdqn/envs.py:BASE_CONFIG`, so a library upgrade cannot change them silently (Table 1). On reset, the ego is placed in a random lane at 25 m/s. The traffic vehicles are then spawned ahead of it in random lanes, with initial speeds drawn uniformly from 21–24 m/s (0.7–0.8 of the 30 m/s speed limit). The initial gap between consecutive spawned vehicles is proportional to 1/`vehicles_density`, so density changes how tightly packed the same 20 vehicles are. Each traffic vehicle follows IDM with a randomised acceleration exponent and changes lanes with MOBIL. In this fast variant the simulator checks only collisions that involve the ego, so traffic vehicles cannot collide with each other. The scenario seed fixes the whole episode: a fixed policy on a fixed seed reproduces the episode exactly, which our tests check. Figure 1 shows a rendered scene.

| Setting | Value |
|---|---|
| Lanes, traffic vehicles | 3 lanes, 20 vehicles (IDM car following, MOBIL lane changes) |
| Episode length | 30 s; ends early if the ego crashes |
| Simulation / decision frequency | 5 Hz / 1 Hz, so each action is held for 5 frames and an episode has at most 30 decisions |
| Traffic density (`vehicles_density`) | light 0.6, moderate 1.0 (training), dense 1.5 |
| Actions (`DiscreteMetaAction`) | 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER; target speeds 20 / 25 / 30 m/s |
| Default reward | collision −1, right lane 0.1, high speed 0.4 (linear over 20–30 m/s), lane change 0, normalised to [0, 1] |
| Other | `offroad_terminal = False`, `ego_spacing = 1.5` |

*Table 1. Environment configuration (library defaults of `highway-fast-v0`; only the density and, during training in the penalty experiment, the collision reward are varied).*

### 3.2 Observations, actions and rewards

**Observation.** We use the built-in `Kinematics` observation: five slots, each holding `[presence, x, y, vx, vy]`. Slot 0 is the ego. Slots 1–4 hold the four nearest other vehicles within 200 m, sorted by distance, with positions and velocities relative to the ego. Vehicles more than two car lengths (10 m) behind the ego are not observed (`see_behind = False`), and unused slots are all zeros. The library normalises x by 200 m, y by 12 m and velocities by 80 m/s, then clips to [−1, 1]. Our `FlatKinematics` wrapper sets the ego's absolute x to zero, because it is a road position that saturates after 200 m and carries no useful information. It then flattens the array to 25 `float32` values. The random and rule-based policies receive exactly the same vector as the DQN.

**Actions.** IDLE keeps the current target lane and target speed; it does not mean stopping. FASTER and SLOWER move the target speed one step along 20, 25 and 30 m/s. A lane change toward the road edge has no effect and acts like IDLE. The lowest target speed is 20 m/s, so no policy can match a leader that drives slower than that. This floor recurs throughout the results.

**Reward.** HighwayEnv adds up *c*·crashed + 0.1·(right-lane term) + 0.4·(speed term), where *c* is the collision reward and the lane and speed terms each lie in [0, 1]. With `normalize_reward = True` it then maps the interval [*c*, 0.5] linearly onto [0, 1]. Every step reward is therefore in [0, 1], and an episode return is at most 30. Section 4.4 explains why this normalisation matters for the collision-penalty experiment.

![Figure 1: Rendered frame of a test episode at moderate density](figures/scene_dqn_moderate.png)

*Figure 1. One frame of test scenario 2000000000 at moderate density, driven by DQN `main` seed 0 at t = 8 s (action IDLE, 20.0 m/s). The ego is green and traffic is blue; traffic drives left to right. The rendered window shows less road ahead than the 200 m the observation covers.*

### 3.3 Scenario seeds and data splits

Training, validation, development and test scenarios come from disjoint seed ranges (`hdqn/envs.py:seeds`, Table 2). Validation seeds were used for every development choice: the rule thresholds, the pilot comparisons and checkpoint selection. Test seeds were used once, for the final evaluation. Every policy saw the same test scenarios, so the comparisons are paired.

| Split | Seeds | Used for |
|---|---|---|
| Training | drawn at random from [0, 10⁹) at each reset | DQN training episodes |
| Validation | 10⁹ + i (first 30 in pilots, first 50 in final runs and rule tuning) | checkpoint selection, rule tuning, pilot comparisons |
| Development | 1,000,100,000 + i | sanity checks and notebook demonstrations only |
| Test | 2·10⁹ + i, i = 0…99 | final evaluation, 100 episodes per density and policy |

*Table 2. Disjoint scenario-seed ranges. Training seeds of the networks themselves are 0, 1, 2 (final runs) and 100, 101 (pilots).*

### 3.4 Recorded data and amount of data

Each training interaction yields one transition (observation, action, reward, next observation, terminated flag), stored in the replay buffer. A run also writes one row per training episode (return, length, collision, ε), a row per 50 gradient updates (loss, mean predicted Q, ε) and a row per validation round (return, collision rate, distance, average speed, completion rate). Test evaluation writes one row per episode to `results/test/episodes.csv`: 4,200 rows covering 14 policies × 3 densities × 100 episodes. Each row holds collision, completion, steps, distance, average and mean speed, lane changes, lane-change requests, return, action counts and crash type. Compressed step logs add one row per decision (action, reward, lane, target lane, speed, position, crash flag).

The proposal promised to report the training budget as a number of environment interactions; one interaction is one decision, or 1 s of simulated driving. Each DQN run used **60,000 interactions**, about 16.7 hours of simulated driving, spread over 2,354–3,500 training episodes depending on how often the run crashed. Table 3 counts every interaction in the project. Training and test counts are exact, read from `complete.json` and `episodes.csv`. Validation and rule-tuning logs record per-round means but not episode lengths. We estimate those counts as *episodes × mean distance / mean average speed* per validation round, and give exact bounds: at least 30 steps for each collision-free episode and 1 for each crash, at most 30 per episode. On the test episodes, where exact counts exist, this estimator gives 102,897 against the exact 103,318, an underestimate of 0.4%.

| Phase | Runs / episodes | Environment interactions |
|---|---|---|
| Rule-based threshold tuning | 24 settings × 50 validation episodes = 1,200 episodes | ≈ 34,800 (estimate; bounds 31,592–36,000) |
| Pilot training | 14 runs × 60,000 (37,857 training episodes) | 840,000 |
| Pilot validation | 14 runs × 24 rounds × 30 episodes = 10,080 episodes | ≈ 265,100 (estimate; bounds 231,350–302,400) |
| Final training | 12 runs × 60,000 (31,123 training episodes) | 720,000 |
| Final validation | 12 runs × 24 rounds × 50 episodes = 14,400 episodes | ≈ 397,200 (estimate; bounds 371,245–432,000) |
| Test evaluation | 14 policies × 3 densities × 100 episodes = 4,200 episodes | 103,318 |
| Video re-simulation | 13 test episodes | 294 |
| **Total** | | **≈ 2.36 million (1,560,000 for training)** |

*Table 3. Environment interactions used by the main project. Smoke tests and the notebook's 300-step plumbing demonstration are not counted. The out-of-scope appendix study (Appendix A) used a different environment configuration and is counted separately there.*

## 4. Description of Technical Approach

### 4.1 Pipeline overview

Figure 2 shows how the parts fit together. The simulator produces a kinematic observation, a wrapper turns it into a 25-value vector, and a policy returns one of five meta-actions. During training, an ε-greedy DQN fills a replay buffer and learns from it. A checkpoint is saved whenever the greedy policy reaches a new best validation return. In the final evaluation, the selected checkpoints and the two baselines are rolled out on the same test seeds, and the logs are aggregated into tables, figures and videos.

```mermaid
flowchart TB
    subgraph SIM["Simulator: highway-env 1.12.1, highway-fast-v0"]
        TRAFFIC["20 traffic vehicles, IDM + MOBIL, 3 lanes<br/>vehicles_density 0.6 / 1.0 / 1.5"]
        EGO["Ego vehicle: meta-action sets target lane and target speed<br/>(20, 25, 30 m/s); built-in controllers steer and accelerate"]
    end
    EGO -->|"Kinematics observation 5×5, reward, terminated / truncated"| PRE["FlatKinematics wrapper<br/>normalise and clip, zero ego x, flatten to 25 values"]

    subgraph TRAIN["DQN training at moderate density (hdqn/dqn.py)"]
        ACT["ε-greedy action<br/>ε from 1 to 0.05 over the first 18,000 steps"]
        BUF["Replay buffer of (s, a, r, s', terminated)<br/>capacity 200,000: keeps all 60,000 transitions"]
        UPD["Huber TD update, batch 64, Adam<br/>target network copied every 500 steps"]
        QNET["Q-network 25-128-128-5"]
        VAL["Validation every 2,500 steps<br/>50 episodes, run's own training reward"]
        CKPT["best.pt: highest mean validation return"]
    end
    PRE --> ACT
    ACT -->|"action 0-4"| EGO
    PRE --> BUF
    BUF --> UPD --> QNET --> ACT
    QNET --> VAL --> CKPT

    subgraph BASE["Baselines (hdqn/policies.py)"]
        RND["Random policy"]
        RULE["Rule-based lane keeping<br/>thresholds tuned on validation seeds"]
    end

    subgraph EVAL["Evaluation (hdqn/evaluate.py, hdqn/experiment.py)"]
        TEST["Greedy rollouts: 100 test seeds × 3 densities<br/>common reward (collision −1), same seeds for every policy"]
        AGG["Episode metrics, crash types, step logs<br/>per-seed means, SD, bootstrap intervals"]
        OUT["Tables, figures (hdqn/plots.py), videos (hdqn/video.py)"]
    end
    CKPT --> TEST
    RND --> TEST
    RULE --> TEST
    TEST --> AGG --> OUT
```

*Figure 2. Block diagram of the training and evaluation pipeline.*

### 4.2 DQN agent

The Q-network is a multilayer perceptron, 25 → 128 → 128 → 5, with ReLU hidden layers and a linear output. Each output estimates *Q(s, a)*, the expected discounted return of taking action *a* in state *s* and acting greedily afterwards. The outputs are value estimates, not probabilities, so there is no softmax. Training is vanilla DQN (Mnih et al., 2015). At each environment step the agent acts ε-greedily, stores the transition and, after 1,000 warm-up steps, takes one gradient step. The gradient step minimises the Huber loss between *Q*<sub>θ</sub>(*s*, *a*) and the target

$$y = r + \gamma\,(1-\mathbb{1}_{\text{terminated}})\,\max_{a'} Q_{\text{target}}(s', a'),$$

computed on a mini-batch sampled uniformly from the replay buffer. The target network is a copy of the online network, refreshed every 500 environment steps. Only a crash sets `terminated`. The 30 s limit is an external cutoff, and the observation contains no clock, so a time-limit transition bootstraps from its final observation (Pardo et al., 2018). That observation is stored before the environment resets. At 1 Hz each transition covers one second, so the discount sets the planning horizon at roughly 1/(1 − γ) seconds: about 10 s for γ = 0.9 and about 100 s for γ = 0.99. Evaluation is always greedy (ε = 0). Exploration, replay sampling and reset seeds use separate random streams, so validation rollouts never perturb training. A run is bit-for-bit reproducible from its seed. Table 4 lists the final settings; the pilot study (Section 4.5) chose γ, the buffer size and the budget.

| Setting | Value |
|---|---|
| Network | MLP 25 → 128 → 128 → 5, ReLU, linear output |
| Loss, optimiser | Huber (smooth L1); Adam, learning rate 5·10⁻⁴; gradient-norm clipping at 10 |
| Discount γ | 0.99 |
| Replay | capacity 200,000 (holds every transition of a run); uniform sampling with replacement; batch 64 |
| Updates | one gradient step per environment step after 1,000 warm-up steps (59,001 updates per run) |
| Target network | hard copy every 500 environment steps |
| Exploration | ε linear from 1.0 to 0.05 over the first 30% of steps (18,000), then 0.05 |
| Budget | 60,000 environment interactions per run, at moderate density |
| Validation | every 2,500 steps: 50 greedy episodes on the fixed validation seeds |
| Checkpoint rule | highest mean validation return under the run's own training reward; earliest on ties |
| Training seeds | 0, 1, 2 (pilot seeds 100, 101 are disjoint) |

*Table 4. Final DQN configuration, identical for all four reward variants (from `runs/<experiment>/seed<k>/config.json`).*

### 4.3 Baselines

**Random policy.** It picks one of the five actions uniformly at random. Its generator is reseeded at every episode from the policy seed and the scenario seed, so its results are reproducible.

**Rule-based policy.** As the proposal specifies, this policy never changes lane and sets its speed from the observed gap ahead. The leader is the nearest observed vehicle ahead whose lateral offset is less than half a lane (2 m). The gap is measured bumper to bumper, as the centre distance minus 5 m. The policy outputs SLOWER if the gap is below max(`min_gap`, speed × `min_headway`) or the time to collision (gap / closing speed) is below `ttc`. It outputs FASTER if no leader is observed or the gap exceeds speed × `max_headway`, and IDLE otherwise. We tuned the thresholds like hyperparameters: a 2 × 3 × 2 × 2 grid (`min_gap` 6/10 m, `min_headway` 0.8/1.2/1.6 s, `max_headway` 2/3 s, `ttc` 3/5 s), with 50 validation episodes at moderate density per setting. The selection rule matched the DQN's checkpoint rule: highest mean return under the common reward, with ties going to the lower collision rate. The chosen setting was `min_gap` 6 m, `min_headway` 0.8 s, `max_headway` 3.0 s and `ttc` 5 s, with validation return 21.68, collision rate 0.08 and 635 m travelled. The top six settings were within 0.03 of each other in return. Validation collision rates across the grid ranged from 0.08 to 0.24, and the longer time-to-collision threshold was consistently better. The `min_gap` floor never came into play: speed × `min_headway` is already 16 m at 20 m/s, and the 6 m and 10 m settings gave identical results.

### 4.4 Rewards and the collision-penalty variants

Four training rewards differ only in the collision reward *c*: `pen0` (*c* = 0), `main` (*c* = −1, the library default), `pen3` (*c* = −3) and `pen10` (*c* = −10). All four are evaluated under the common default reward (*c* = −1), so their test numbers are directly comparable. Checkpoints are still selected under each run's own reward, because that reward defines the run's objective.

Because of the normalisation described in Section 3.2, changing *c* does more than change a penalty. A step without a crash earns (−*c* + 0.4·speed term + 0.1·lane term)/(0.5 − *c*). A crash lowers that step's reward by −*c*/(0.5 − *c*) compared with the same step without a crash. That amount also acts as a constant per-step survival bonus, and the speed term is weighted by 0.4/(0.5 − *c*). Table 5 lists these values. A stronger penalty therefore also weakens the incentive to drive fast, so the experiment really varies the ratio of crash cost to speed reward. Even *c* = 0 punishes crashes, because a crash ends the episode and forfeits all future step rewards, which are non-negative. With *c* = 0, however, a step at 20 m/s in the leftmost lane earns nothing, so surviving slowly is worth nothing. One more consequence: validation returns under different training rewards are on different scales, which is why every comparison uses the common reward.

| Variant | *c* | Crash-step drop / survival bonus −*c*/(0.5−*c*) | Speed weight 0.4/(0.5−*c*) |
|---|---|---|---|
| `pen0` | 0 | 0 | 0.80 |
| `main` | −1 | 0.67 | 0.27 |
| `pen3` | −3 | 0.86 | 0.11 |
| `pen10` | −10 | 0.95 | 0.04 |

*Table 5. Effect of the collision reward c on the normalised step reward (the notebook checks these values against the installed environment by setting the crash flag on a live vehicle).*

### 4.5 Pilot study and choice of the final configuration

The proposal left the budget and the starting hyperparameters to a pilot. The pilot trained the main reward on seeds 100 and 101 for 60,000 steps per run, with validation (30 episodes) every 2,500 steps. The first round varied γ ∈ {0.8, 0.9, 0.95, 0.99} with a 50,000-transition buffer (Table 6, Figure 3). Higher γ gave fewer collisions. A crash forfeits the rest of the episode's reward, and a short horizon discounts that loss away. Mean predicted Q-values stayed at plausible levels without diverging. For example, they reached about 16 at γ = 0.95, close to the 1/(1 − γ) = 20 ceiling for rewards of at most 1 per step. Yet in most runs the collision rate climbed again late in training, both in validation and in the training episodes, after reaching its lowest level somewhere between 10k and 40k steps. The rise was clearest for γ = 0.9 and 0.95 (Table 6).

| Setting (buffer 50k) | Seed | Validation collision rate per 10k-step block, 0–10k … 50–60k | Best step |
|---|---|---|---|
| γ = 0.8 | 100 | .70 .27 .39 .58 .46 .45 | 42.5k |
| γ = 0.8 | 101 | .63 .31 .28 .40 .51 .43 | 52.5k |
| γ = 0.9 | 100 | .57 .34 .43 .58 .43 .60 | 15k |
| γ = 0.9 | 101 | .59 .07 .10 .16 .48 .62 | 27.5k |
| γ = 0.95 | 100 | .48 .05 .20 .09 .22 .43 | 40k |
| γ = 0.95 | 101 | .36 .03 .06 .07 .06 .37 | 25k |
| γ = 0.99 | 100 | .25 .11 .03 .10 .24 .28 | 55k |
| γ = 0.99 | 101 | .22 .12 .06 .08 .06 .14 | 35k |

*Table 6. Pilot round 1 (from `EXPERIMENT_LOG.md`). Each block entry averages four validation rounds of 30 episodes.*

Our hypothesis was replay forgetting. Once the policy rarely crashes, a 50k buffer overwrites the early crash transitions, so the network underestimates crash risk and the policy becomes aggressive. The second pilot round tested this with a 200k buffer that holds the whole run. Up to step 50k these runs are bit-identical to the 50k-buffer runs (a determinism check), so only the last block can differ. In all four pairs the larger buffer lowered the collision rate in the 50–60k block: from .43 to .35 and from .37 to .20 for γ = 0.95, and from .28 to .09 and from .14 to .05 for γ = 0.99. This supports the forgetting explanation but does not prove it. It rests on two seeds and one 10k-step block, and γ = 0.95 still degraded with the larger buffer. Halving the learning rate to 2.5·10⁻⁴ (γ = 0.95, 200k buffer) slowed learning without removing the oscillation.

![Figure 3: Pilot learning curves](figures/pilot_learning_curves.png)

*Figure 3. Pilot learning curves for seeds 100 and 101 (thin lines: seeds; bold lines: means). Tags give γ, the buffer size if not 50k, and the learning rate if not 5·10⁻⁴. Panels: training collision rate (moving average, including exploratory actions), validation collision rate, validation distance and validation return.*

For the final runs we chose γ = 0.99 and a 200k buffer, keeping the learning rate at 5·10⁻⁴. The budget stayed at 60,000 interactions per run: this is the horizon the pilots cover, validation returns plateau from about 20k steps, and validation-based checkpoint selection guards against late oscillation. We raised the number of validation episodes from 30 to 50 to make checkpoint selection less noisy. The same settings were used for `main` and the three penalty variants, with training seeds 0, 1 and 2.

### 4.6 Work that did not enter the final pipeline

The first version of the project notebook asked a different question: *which* surrounding vehicles a highway DQN should observe. It also departed from the proposal's setup. It replaced the built-in observation with a custom 120 m sensor, used 10 Hz simulation with 5 Hz decisions and 30 vehicles, terminated episodes off-road, and chose checkpoints by lowest validation collision rate. That checkpoint rule ignores the reward trade-off and would have hidden the effect of the collision penalty. It also lacked the baselines, the penalty experiment, a common evaluation reward and the videos (`VALIDATION.md`). We restored the proposal's scope and reused the parts that were sound: the DQN core, terminated-versus-truncated bootstrapping, the disjoint seed ranges and the episode metrics. At the project owner's request, the vehicle-selection study was ported unchanged into `appendix/vehicle_selection/` and run in full. It is outside the proposal and is summarised in Appendix A. Of the pilot settings, γ ∈ {0.8, 0.9, 0.95}, the 50k buffer and the halved learning rate were explored but not used.

## 5. Software

### 5.1 Code we wrote

All project code is Python. The package `hdqn/` implements the pipeline, a command-line interface runs each stage, and a notebook generator presents the saved results. Every CLI command runs jobs in parallel processes (`--jobs N`) and skips work whose inputs (seeds, checkpoint hash, parameters, code hash) are unchanged. The evaluation stage refuses runs whose `config.json` contradicts the experiment's collision reward or whose budget and hyperparameters differ across seeds and experiments. It writes a `manifest.json` with checkpoint hashes, code hashes, the environment configuration and library versions.

| Component (lines) | Function | Input → output |
|---|---|---|
| `hdqn/envs.py` (95) | pinned `highway-fast-v0` config, `FlatKinematics` wrapper, densities, seed ranges, observation decoding | density, collision reward → Gymnasium env emitting 25-value observations |
| `hdqn/dqn.py` (339) | `DQNConfig`, Q-network, replay buffer, Bellman targets, training loop, validation, checkpointing | config, seed, collision reward → run folder (`config.json`, `train_episodes.csv`, `losses.csv`, `validation.csv`, `best.pt`, `last.pt`, `complete.json`) |
| `hdqn/policies.py` (115) | random and rule-based policies, grid tuning of rule thresholds | validation seeds → `rule_params.json`, `rule_tuning.csv` |
| `hdqn/evaluate.py` (191) | greedy rollouts, per-episode metrics, crash classification at the crash frame, step logs | policy, seeds, density → episode table, compressed step logs |
| `hdqn/experiment.py` (943) | CLI: `tune-rule`, `pilot`, `train`, `evaluate`, `aggregate`, `figures`, `videos`; parallelism, caching, consistency checks, statistics | run folders → `results/test/` (`episodes.csv`, `per_run.csv`, `summary.csv`, `crash_types.csv`, `tables.md`, `manifest.json`) |
| `hdqn/plots.py` (340) | learning curves, main comparison, penalty experiment, action shares, crash types | CSVs only → PNG and PDF figures |
| `hdqn/video.py` (140) | records every simulation frame with a text banner; reuses `evaluate.run_episode` and checks the video reproduces the logged episode | policy, density, seed → mp4 + metrics row |
| `tests/` (1,190; 50 tests) | Bellman masking, truncation bootstrapping, replay, ε schedule, checkpoint rule, determinism, metric arithmetic on a fake env, crash classification, rule tuning, CLI wiring, a tiny end-to-end pipeline | `python3 -m pytest -q tests` |
| `tools/build_nb.py` (1,015), `tools/extra_videos.py` (32) | generates `proj.ipynb` from the saved results; records three extra failure-mode videos | results → notebook, mp4 |
| `appendix/vehicle_selection/` (1,270 incl. 4 tests) | the out-of-scope selection study, ported from the first notebook version (`PORTING.md` lists every change) | CLI `--mode pilot/full` → its own results folder |

*Table 7. Project software. Line counts are of the source files.*

Crash classification needed care. Once a crash happens, the simulator makes both vehicles brake, and a faster ego can slide through its partner. Classified at the end of the decision interval, a rear-end crash would then look like the ego being struck from behind. `evaluate.py` therefore wraps the road's per-frame step for that episode only and classifies the crash at the first simulation frame where the ego is marked as crashed. The simulation itself is untouched.

### 5.2 Code written by others

| Software (version) | Used for |
|---|---|
| HighwayEnv / highway-env 1.12.1 (Leurent, 2018) | simulator: road, IDM/MOBIL traffic, `Kinematics` observation, `DiscreteMetaAction` controllers, reward, rendering |
| Gymnasium 1.2.2 (Towers et al., 2024) | environment API, observation wrapper base class |
| PyTorch 2.12.0 (Paszke et al., 2019), CPU | Q-network, Adam, Huber loss, checkpoints |
| NumPy 2.4.6, pandas 3.0.3 | replay storage, random streams, tables and aggregation |
| SciPy 1.17.1 | t-quantiles for the across-seed intervals in `summary.csv` |
| Matplotlib 3.10.9 | figures |
| imageio 2.38.1 + imageio-ffmpeg 0.6.0, Pillow 12.2.0, pygame-ce 2.5.8 | mp4 encoding, text banners, HighwayEnv's rendering backend (headless via the SDL dummy driver) |
| pytest 9.1.1; Jupyter (nbconvert 7.17.1, ipykernel 7.2.0); Git | tests, notebook execution, version control |

*Table 8. Third-party software. Python 3.14.5.*

## 6. Experiments and Evaluation

### 6.1 Setup

**Main experiment.** Three DQN runs (seeds 0, 1, 2) were trained at moderate density with the default reward. Each run's `best.pt` was evaluated greedily on 100 test scenarios per density (seeds 2·10⁹ + i, i = 0…99). The random policy (policy seed 0) and the tuned rule-based policy ran on the same scenarios.

**Collision-penalty experiment.** Three more variants (`pen0`, `pen3`, `pen10`) used the same configuration, budget and seeds, and only the training collision reward changed. They were evaluated exactly like `main`.

**Common evaluation reward.** Every evaluation uses the default reward (*c* = −1), whatever reward the policy was trained on. Table 9 defines the metrics the proposal listed.

| Metric | Definition (per episode, then averaged) |
|---|---|
| Collision rate | share of episodes that end in an ego crash |
| Collision-free completion rate | share of episodes that reach the 30 s limit without a crash; here always 100% minus the collision rate, since an episode ends either way |
| Distance travelled | ego x at the end minus ego x at the start (m) |
| Average speed | distance / episode duration (m/s); a crash shortens the duration |
| Lane changes per minute | ego lane-index changes between decisions, per minute driven |
| Episode return | sum of step rewards under the common reward (at most 30) |

*Table 9. Evaluation metrics.*

Collision rate and distance pull against each other. A policy that crashes early covers little distance, and an overly cautious one covers little distance without crashing, so the two must be read together.

**Statistics.** For the DQN the unit of replication is the training seed. Each seed's mean over 100 episodes is one data point, and we report mean ± SD across the three seeds together with the per-seed range. A 95% t-interval across seeds is saved in `summary.csv`, but with n = 3 its multiplier is 4.3, which makes it too wide to be informative. The baselines are fixed policies, so their intervals are 95% percentile bootstrap intervals over episodes (10,000 resamples). With three seeds we do not claim statistical significance. We call a difference consistent when every seed lies on the same side of the baseline's interval, and we treat it as suggestive, not established.

### 6.2 Main comparison

| Density | Policy | Collision (%) | Completion (%) | Distance (m) | Avg. speed (m/s) | Lane changes / min | Return |
|---|---|---|---|---|---|---|---|
| Light | Random | 72.0 [63.0, 81.0] | 28.0 [19.0, 37.0] | 449 [408, 489] | 24.91 [24.48, 25.34] | 17.53 [16.08, 18.95] | 14.58 [13.12, 15.99] |
| Light | Rule-based | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 756 [741, 771] | 25.20 [24.71, 25.69] | 0.00 [0.00, 0.00] | 25.11 [24.69, 25.53] |
| Light | DQN main | 2.7 ± 4.6 (0.0–8.0) | 97.3 ± 4.6 (92.0–100.0) | 676 ± 53 (641–737) | 22.70 ± 2.07 (21.37–25.08) | 16.03 ± 20.45 (2.70–39.58) | 23.44 ± 1.39 (22.31–24.99) |
| Moderate | Random | 97.0 [93.0, 100.0] | 3.0 [0.0, 7.0] | 266 [234, 300] | 24.58 [24.12, 25.04] | 17.23 [15.34, 19.10] | 8.27 [7.17, 9.42] |
| Moderate | Rule-based | 11.0 [5.0, 18.0] | 89.0 [82.0, 95.0] | 643 [627, 657] | 21.88 [21.59, 22.17] | 0.00 [0.00, 0.00] | 21.90 [21.34, 22.37] |
| Moderate | DQN main | 4.0 ± 5.3 (0.0–10.0) | 96.0 ± 5.3 (90.0–100.0) | 636 ± 7 (629–643) | 21.55 ± 0.59 (21.21–22.23) | 6.89 ± 5.32 (2.86–12.92) | 22.27 ± 0.17 (22.16–22.47) |
| Dense | Random | 98.0 [95.0, 100.0] | 2.0 [0.0, 5.0] | 157 [138, 179] | 23.87 [23.39, 24.35] | 18.60 [16.02, 21.18] | 4.62 [3.95, 5.37] |
| Dense | Rule-based | 80.0 [72.0, 88.0] | 20.0 [12.0, 28.0] | 335 [300, 373] | 21.24 [20.99, 21.50] | 0.00 [0.00, 0.00] | 11.01 [9.75, 12.35] |
| Dense | DQN main | 55.3 ± 10.5 (45.0–66.0) | 44.7 ± 10.5 (34.0–55.0) | 439 ± 24 (419–466) | 21.28 ± 0.52 (20.68–21.63) | 7.11 ± 1.88 (5.59–9.21) | 14.93 ± 0.84 (14.32–15.89) |

*Table 10. Main comparison on the test split (100 episodes per density and policy, same scenarios for all). Baselines: mean [95% bootstrap interval]. DQN: mean ± SD across 3 training seeds (per-seed range).*

![Figure 4: Main comparison by traffic density](figures/test_main_comparison.png)

*Figure 4. Main comparison by traffic density. Bars: baseline means with 95% bootstrap intervals, and the DQN mean over training seeds, with dots marking individual seeds. Panels: collision rate, completion rate, distance, average speed, lane changes per minute and episode return under the common reward.*

**Moderate density (training condition).** Table 10 and Figure 4 give the full comparison. The DQN collided in 4.0 ± 5.3% of episodes. Two seeds (0% and 2%) were below the rule-based interval [5.0, 18.0], and one (10%) was inside it, so the lower average collision rate is suggestive, not established. Distance (636 ± 7 m vs. 643 m) and return (22.27 ± 0.17 vs. 21.90) were essentially the same as the rule-based policy's. The DQN reached this level by changing lanes, 6.89 ± 5.32 times per minute, where the rule-based policy queues behind slower vehicles. Both policies drove close to the 20 m/s speed floor (21.55 and 21.88 m/s). The random policy crashed in 97% of episodes.

**Dense traffic.** Every policy failed often. The DQN collided in 55.3 ± 10.5% of episodes and the rule-based policy in 80.0%. All three DQN seeds were below the rule-based interval (45%, 55% and 66% vs. [72, 88]). They also travelled further (419–466 m vs. 335 [300, 373]) and earned a higher common return (14.32–15.89 vs. 11.01 [9.75, 12.35]). The direction is consistent, but a policy that crashes in half of its episodes is not a usable driving policy. Figure 5 shows the safety–progress trade-off per density: in dense traffic every DQN seed lies below and to the right of the rule-based policy, meaning fewer collisions and more distance.

**Light traffic.** Here the DQN generalised worse than the hand-written rule. The rule-based policy never crashed, travelled 756 m and averaged 25.20 m/s. The DQN collided in 2.7 ± 4.6% of episodes (one seed: 8%), averaged 22.70 m/s and travelled 676 ± 53 m. All three seeds covered less distance than the lower end of the rule-based interval (641, 649 and 737 m vs. 741 m). Lane-change behaviour also differed widely between seeds, from 2.70 to 39.58 changes per minute (Section 6.5).

![Figure 5: Safety versus progress by density](figures/tradeoff_by_density.png)

*Figure 5. Collision rate against distance travelled per episode, one panel per density (lower right is better). Baselines are shown with 95% bootstrap intervals; for DQN `main` the diamond is the mean and the dots are the three seeds. The moderate-density panel includes a zoomed inset.*

### 6.3 Learning behaviour of the final runs

![Figure 6: Learning curves of the final runs](figures/learning_curves.png)

*Figure 6. Learning curves of the 12 final runs (thin lines: seeds; bold lines: means), from training and validation logs, not test data. Panels: training collision rate (moving average), validation collision rate, validation distance, and validation return for `main` only, since returns under other training rewards are on different scales.*

In Figure 6, for the three penalised variants, the training collision rate fell to about 0.1 by roughly 20,000 steps, shortly after ε reached its floor at 18,000 steps, and it stayed near that level. Validation collision rates of `main` first reached 0.05 or less at 7,500 steps in all three seeds, and from then on validation return stayed between about 19 and 22.6. After 20k steps, validation collision rates still fluctuated between rounds, reaching maxima of 0.10, 0.28 and 0.34 for the three `main` seeds. This is why selecting a checkpoint matters. The selected `main` checkpoints came from steps 20,000, 35,000 and 60,000. `pen0` learned more slowly and less reliably: one of its seeds never got below a validation collision rate of 0.26 after 20k steps. The mean predicted Q-value of `main` was still rising at 60k steps (55.3–57.1 averaged over the last 10k steps). An agent that never crashes and earns *r* per step has value *r*/(1 − γ), between about 67 and 100 under the main reward, so the value estimates had not converged within the budget.

### 6.4 Collision-penalty experiment

| Density | Training collision reward | Collision (%) | Distance (m) | Avg. speed (m/s) | Lane changes / min | Return (common) |
|---|---|---|---|---|---|---|
| Light | 0 (`pen0`) | 13.0 ± 5.2 (10.0–19.0) | 777 ± 66 (701–821) | 27.20 ± 2.64 (24.22–29.24) | 7.40 ± 2.97 (4.06–9.75) | 25.68 ± 1.53 (23.91–26.67) |
| Light | −1 (`main`) | 2.7 ± 4.6 (0.0–8.0) | 676 ± 53 (641–737) | 22.70 ± 2.07 (21.37–25.08) | 16.03 ± 20.45 (2.70–39.58) | 23.44 ± 1.39 (22.31–24.99) |
| Light | −3 (`pen3`) | 0.7 ± 1.2 (0.0–2.0) | 644 ± 22 (618–661) | 21.51 ± 0.78 (20.61–22.02) | 4.06 ± 3.09 (1.74–7.57) | 22.01 ± 0.77 (21.14–22.60) |
| Light | −10 (`pen10`) | 0.3 ± 0.6 (0.0–1.0) | 641 ± 15 (627–657) | 21.36 ± 0.51 (20.91–21.91) | 29.74 ± 15.02 (18.34–46.76) | 22.15 ± 0.32 (21.90–22.51) |
| Moderate | 0 (`pen0`) | 43.0 ± 22.7 (17.0–59.0) | 620 ± 13 (609–635) | 25.57 ± 2.83 (22.30–27.39) | 10.22 ± 5.57 (4.05–14.90) | 20.55 ± 0.97 (19.62–21.56) |
| Moderate | −1 (`main`) | 4.0 ± 5.3 (0.0–10.0) | 636 ± 7 (629–643) | 21.55 ± 0.59 (21.21–22.23) | 6.89 ± 5.32 (2.86–12.92) | 22.27 ± 0.17 (22.16–22.47) |
| Moderate | −3 (`pen3`) | 4.7 ± 4.7 (1.0–10.0) | 606 ± 11 (600–618) | 20.70 ± 0.25 (20.43–20.92) | 7.48 ± 8.34 (2.27–17.10) | 21.31 ± 0.16 (21.14–21.45) |
| Moderate | −10 (`pen10`) | 1.0 ± 0.0 (1.0–1.0) | 611 ± 12 (600–624) | 20.42 ± 0.36 (20.10–20.81) | 13.37 ± 5.31 (7.68–18.20) | 21.51 ± 0.30 (21.21–21.80) |
| Dense | 0 (`pen0`) | 87.7 ± 16.2 (69.0–98.0) | 320 ± 66 (268–395) | 24.66 ± 2.30 (22.09–26.55) | 11.40 ± 5.14 (5.72–15.72) | 10.29 ± 2.75 (8.20–13.41) |
| Dense | −1 (`main`) | 55.3 ± 10.5 (45.0–66.0) | 439 ± 24 (419–466) | 21.28 ± 0.52 (20.68–21.63) | 7.11 ± 1.88 (5.59–9.21) | 14.93 ± 0.84 (14.32–15.89) |
| Dense | −3 (`pen3`) | 55.3 ± 8.4 (50.0–65.0) | 420 ± 37 (378–446) | 20.78 ± 0.53 (20.30–21.35) | 7.46 ± 1.65 (6.04–9.28) | 14.37 ± 1.57 (12.57–15.43) |
| Dense | −10 (`pen10`) | 54.3 ± 10.7 (42.0–61.0) | 420 ± 30 (392–451) | 20.50 ± 0.42 (20.18–20.97) | 5.81 ± 3.24 (2.26–8.61) | 14.33 ± 1.25 (13.21–15.69) |

*Table 11. Collision-penalty experiment (test split, evaluation always under the common reward; mean ± SD across 3 training seeds, per-seed range). Completion is 100% minus the collision rate.*

![Figure 7: Collision-penalty experiment](figures/test_penalty.png)

*Figure 7. Collision-penalty experiment: collision rate, distance and average speed by density (bars: means over training seeds; dots: seeds). The bottom-right panel plots collision rate against distance, with one point per run and density.*

Moving the training collision reward from 0 to −1 had the largest effect (Table 11, Figure 7). At every density the per-seed collision ranges of `pen0` and `main` do not overlap: 43.0% vs. 4.0% at moderate density, 87.7% vs. 55.3% in dense traffic and 13.0% vs. 2.7% in light traffic. This cost about 4 m/s of average speed at moderate density (25.57 vs. 21.55 m/s). Going further, to −3 and −10, lowered speed a little more at every density, to 20.70 and 20.42 m/s at moderate density. At moderate density these speeds lie below every `main` seed. There was no clear safety gain beyond the seed-to-seed spread: the collision ranges of `main`, `pen3` and `pen10` overlap at all densities, and in dense traffic all three collided in about 55% of episodes. Under the common reward, `main` scored highest at moderate and dense density, as expected for the policy trained on that reward. `pen0` scored highest in light traffic (25.68), where its fast driving paid off despite 13.0% collisions.

![Figure 8: Normalised reward weights and test outcomes against the collision reward](figures/penalty_reward_weights.png)

*Figure 8. Left: crash-step penalty −c/(0.5−c) and speed weight 0.4/(0.5−c) in the normalised training reward (Table 5). Middle and right: test collision rate and average speed against the training collision reward c, for each density (lines: means of three seeds; dots: seeds).*

The normalisation in Table 5 accounts for this pattern (Figure 8). At *c* = 0 surviving earns nothing by itself and speed carries the reward, so the policies drove fast. Their own validation reward even ranked checkpoints with 54% and 50% validation collision rates (`pen0` seeds 0 and 2) above safer ones. At *c* ≤ −1 the survival bonus (≥ 0.67 per step) dominates the speed term (≤ 0.27), so all penalised variants learned to drive close to the 20 m/s floor. A stronger penalty mostly shrinks the speed incentive further. Checkpoint selection also became less informative as the speed weight shrank. Under `pen10`, collision-free checkpoints differ in validation return only through the speed and right-lane terms, weighted 0.04 and about 0.01, and seed 2 selected its checkpoint from step 7,500. That policy never chooses IDLE or FASTER at test time, only lane changes and SLOWER, and it weaves at 46.76 lane changes per minute in light traffic.

### 6.5 Failure analysis

Each crash is classified at its first simulation frame (Section 5.1). `rear_end` means the partner was ahead in the ego's lane, so the ego ran into a slower leader. `struck_from_behind` means the partner was behind in the same lane. `lane_change` means the ego was still moving between lanes (lane ≠ target lane, or heading above 0.02 rad). `side` means the partner was in another lane while the ego was not changing lanes, and `unknown` means no crashed partner was found.

| Policy | Density | Collisions | rear_end | struck_from_behind | lane_change | side | unknown |
|---|---|---|---|---|---|---|---|
| Random | light | 72/100 | 29 | 0 | 43 | 0 | 0 |
| Random | moderate | 97/100 | 43 | 0 | 54 | 0 | 0 |
| Random | dense | 98/100 | 54 | 0 | 41 | 3 | 0 |
| Rule-based | light | 0/100 | 0 | 0 | 0 | 0 | 0 |
| Rule-based | moderate | 11/100 | 11 | 0 | 0 | 0 | 0 |
| Rule-based | dense | 80/100 | 78 | 0 | 0 | 2 | 0 |
| DQN main (3 seeds) | light | 8/300 | 8 | 0 | 0 | 0 | 0 |
| DQN main (3 seeds) | moderate | 12/300 | 12 | 0 | 0 | 0 | 0 |
| DQN main (3 seeds) | dense | 166/300 | 143 | 0 | 23 | 0 | 0 |

*Table 12. Crash types (episode counts; DQN summed over training seeds).*

![Figure 9: Crash types](figures/test_crash_types.png)

*Figure 9. Share of test episodes ending in each crash type, by policy and density (DQN `main` pooled over seeds).*

Rear-end crashes dominate for every policy except the random one (Table 12, Figure 9). All 11 rule-based crashes at moderate density and 78 of its 80 in dense traffic were rear-ends, and so were 143 of the DQN's 166 dense-traffic crashes. Figure 10 shows the mechanism. The rule-based ego is already at the 20 m/s floor and still requesting SLOWER when it hits a slower leader. A lane-keeping policy cannot avoid this crash with any thresholds. The DQN's way out is a lane change. In dense traffic that escape presumably fails because the adjacent lanes are occupied more often, though we did not measure lane occupancy. No policy was ever struck from behind, which is consistent with the IDM followers braking for the ego. Lane-change crashes are common for the random policy. For `main` they occur only in dense traffic (23 of 166). `pen3` and `pen10` have a handful at the lower densities (at most 4 per density), and the unpenalised `pen0` has many: 19 of its 39 crashes in light traffic and 41 of its 129 at moderate density.

![Figure 10: Rule-based crash in dense traffic](figures/scene_rule_dense_crash.png)

*Figure 10. Crash frame of the rule-based policy in dense traffic (test scenario 2000000000, t = 18 s): the ego is at 20.0 m/s and requesting SLOWER when it runs into its leader (the two crashed vehicles are drawn in red). From `test_rule_based_dense_failure1_2000000000.mp4`.*

![Figure 11: Action distribution at moderate density](figures/test_actions_moderate.png)

*Figure 11. Share of decisions per action at moderate density, pooled over test episodes (and over seeds for the DQN variants).*

Figure 11 shows how the policies act at moderate density. `main` chose LANE_LEFT 8.1% of the time, IDLE 24.9%, LANE_RIGHT 31.3%, FASTER 12.3% and SLOWER 23.5%. The rule-based policy chose IDLE 71.7%, FASTER 5.9% and SLOWER 22.4%. `pen0` used FASTER most (30.2%), while `pen3` and `pen10` almost never did (3.9% and 3.4%). A large share of LANE_RIGHT requests are no-ops, because a lane change toward the road edge acts as IDLE. For example, `main` seed 1 in light traffic issued 25.54 LANE_RIGHT requests per 30 s episode but changed lanes only 2.91 times. The network uses LANE_RIGHT as a way to stay in the rightmost lane, which earns the right-lane reward. Lane weaving is a different matter. `main` seed 0 changed lanes 19.79 times per 30 s episode in light traffic (39.58 per minute), and the reward contains no lane-change cost that would discourage this.

The video pipeline re-simulated selected test episodes and checked each video against the logged episode, comparing collision, distance and crash type (plus lane-change count for the extra set). All 13 videos matched. HighwayEnv draws lane dashes every 4.33 m, so at 0.2 s per frame and 20 m/s the dashes aliased and seemed to creep forward, making traffic look as if it drove backwards; the recorder therefore draws them 18 m apart, plays videos in real time and adds a caption strip, which changes only the rendering (`diagnostics/video_strobe/`). The DQN episodes come from `main` seed 0, whose moderate-density return is the median of the three seeds. That seed had no crash at moderate density, so the moderate-density DQN failure comes from seed 2. Table 13 lists the videos (in `results/videos/`).

| File | Policy, density | Outcome |
|---|---|---|
| `test_dqn_main_seed0_moderate_success1_2000000000.mp4` | DQN main seed 0, moderate | no crash, 668 m |
| `test_dqn_main_seed0_dense_success1_2000000001.mp4` | DQN main seed 0, dense | no crash, 606 m |
| `test_dqn_main_seed0_dense_failure1_2000000000.mp4` | DQN main seed 0, dense | rear-end crash at 423 m |
| `test_dqn_main_seed0_dense_failure2_2000000002.mp4` | DQN main seed 0, dense | lane-change crash at 287 m |
| `test_dqn_main_seed2_moderate_failure_2000000015.mp4` | DQN main seed 2, moderate | rear-end crash at 424 m |
| `test_dqn_main_seed0_light_weaving_2000000005.mp4` | DQN main seed 0, light | no crash, 29 lane changes in 30 s |
| `test_dqn_pen0_seed0_moderate_aggressive_2000000001.mp4` | DQN pen0 seed 0, moderate | lane-change crash at 668 m |
| `test_rule_based_moderate_success1_2000000000.mp4` | rule-based, moderate | no crash, 638 m |
| `test_rule_based_moderate_failure1_2000000012.mp4` | rule-based, moderate | rear-end crash at 603 m |
| `test_rule_based_moderate_failure2_2000000014.mp4` | rule-based, moderate | rear-end crash at 282 m |
| `test_rule_based_dense_success1_2000000005.mp4` | rule-based, dense | no crash, 628 m |
| `test_rule_based_dense_failure1_2000000000.mp4` | rule-based, dense | rear-end crash at 373 m |
| `test_rule_based_dense_failure2_2000000001.mp4` | rule-based, dense | rear-end crash at 98 m |

*Table 13. Videos of successes and common failures. Each picks the first qualifying test episode, except the weaving video, which picks the episode with the most lane changes.*

## 7. Discussion and Conclusion

**What we learned.** A small DQN with 60,000 interactions learned a policy that, at its training density, drives as efficiently as a tuned lane-keeping rule and collides less often on average. The difference comes almost entirely from one capability: changing lanes instead of queueing behind slow vehicles. The definition of the reward had a large effect on behaviour. Because HighwayEnv normalises the step reward, the default collision reward turns into a survival bonus of 0.67 per step against at most 0.27 for speed. The default agent therefore drives just above the 20 m/s floor, and making the penalty stronger mostly makes it slower still. "Collision penalty" is a misleading name for what the parameter controls. In effect it sets the ratio of crash cost to speed reward, and *c* = 0 still punishes crashes through the reward they forfeit. The discount factor also mattered: in the pilots, higher γ gave fewer collisions. With one decision per second, γ = 0.9 plans about 10 s ahead, which was apparently too short to value avoiding a crash that ends the rest of the episode. Our pilots also suggest that a replay buffer smaller than the run can make a nearly safe policy forget what crashes look like. This is a hypothesis the data support but do not prove.

**Expected and surprising results.** As expected, the DQN beat the random policy by a wide margin and did better than the rule-based policy in dense traffic, where lane changes are the only alternative to rear-ending a slow leader. Several results were surprising. First, the DQN was worse than the simple rule in light traffic, slower and covering less distance. We hypothesise two causes: the policy's caution was learned at moderate density, where it pays, and light traffic produces observations (more empty slots, longer gaps) that may be less common in training. We did not test either cause. Second, penalties stronger than −1 did not reduce dense-traffic crashes at all. All penalised variants collided in about 55% of dense episodes. This suggests, but does not show, that the action space rather than the incentive is the binding constraint. Third, seeds trained identically developed very different styles. One `main` seed weaves at 39.58 lane changes per minute in light traffic and another at 2.70. Validation-based checkpoint selection under a reward with almost no speed term picked a 7,500-step checkpoint for one `pen10` seed. Fourth, no policy was ever struck from behind, which is consistent with the simulated followers braking for the ego.

**Limitations.** The simulator is simplified. Traffic vehicles cannot collide with each other, decisions are made once per second, there are only three target speeds with a 20 m/s floor, and episodes last 30 s. The observation covers the ego and four vehicles, almost all of them ahead, so a same-lane leader can be pushed out of view by closer vehicles in other lanes, and fast vehicles approaching from behind are invisible. We trained only at moderate density, used a single pilot-chosen hyperparameter set selected on two pilot seeds, and ran three seeds per configuration, which is enough to see large effects and seed variability but not to establish small differences (Henderson et al., 2018). Q-values were still rising at the end of the budget. The rule-based baseline is deliberately simple: it never changes lanes. An IDM + MOBIL policy, as used by Hoel et al. (2018), would be a stronger reference. Finally, collision rates in this simulator say nothing direct about real-world safety.

**Future directions.** The following ideas are speculative and untested.
- *Action space.* Allowing target speeds below 20 m/s, or continuous acceleration, should remove the structural cause of most rear-end crashes. Repeating the dense-traffic evaluation would test whether the roughly 55% collision floor is an action-space artefact.
- *Reward design.* Disabling normalisation would decouple the crash penalty from the speed incentive. Adding a small lane-change cost would discourage weaving. Formulating safety as a constraint (constrained RL) instead of tuning a penalty would avoid the trade-off.
- *Generalisation.* Training across densities, by randomising or scheduling the density, would test whether the light-traffic gap comes from distribution shift.
- *Algorithms.* Double DQN or prioritized replay could be tried, and a reserved buffer of crash transitions would test the forgetting hypothesis directly. Ensembles or distributional value estimates could express uncertainty about rare crash states and support risk-aware action choice.
- *Safety layer.* Action masking or formal verification of the chosen action, in the spirit of Mirchevska et al. (2018), would bound collisions independently of training noise.
- *Observation.* Rear-facing slots, more vehicles and permutation-invariant encoders such as the interchangeable-object architecture of Hoel et al. (2018) could be added. At its own settings, the appendix study suggests that observation coverage was not the bottleneck.
- *Evaluation.* More seeds, a stronger IDM + MOBIL baseline and richer traffic simulators with interacting traffic would test how far these findings transfer.

If we led a research lab, we would invest in two directions over the next year or two. The first is benchmarks whose traffic reacts realistically and whose results transfer beyond one simulator. The second is learning methods that give explicit safety guarantees rather than safety that emerges from a penalty weight.

**Conclusion.** Within the proposal's scope, a vanilla DQN learned useful lane-change and speed decisions in `highway-fast-v0`. At the training density it matched the efficiency of a tuned lane-keeping rule with fewer collisions on average. In dense traffic it collided less often and travelled further in every seed, but it still crashed in about half of the episodes. In light traffic it fell short of the rule. In the collision-penalty experiment, under HighwayEnv's reward normalisation, removing the penalty made the policy fast and crash-prone, while penalties stronger than the default cost speed without a measurable safety gain. The dominant remaining failure, rear-ending a leader slower than 20 m/s, appears to come mainly from the action space rather than from the learning algorithm; testing this is a natural next step.

## References

- Alizadeh, A., Moghadam, M., Bicer, Y., Ure, N. K., Yavas, U., & Kurtulus, C. (2019). Automated lane change decision making using deep reinforcement learning in dynamic and uncertain highway environment. *2019 IEEE Intelligent Transportation Systems Conference (ITSC)*, 1399–1404.
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement learning that matters. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*, 3207–3214.
- Hoel, C.-J., Wolff, K., & Laine, L. (2018). Automated speed and lane change decision making using deep reinforcement learning. *21st IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 2148–2155.
- Kesting, A., Treiber, M., & Helbing, D. (2007). General lane-changing model MOBIL for car-following models. *Transportation Research Record, 1999*(1), 86–94.
- Leurent, E. (2018). *An environment for autonomous driving decision-making* [Computer software]. GitHub. <https://github.com/eleurent/highway-env>; documentation <https://highway-env.farama.org/>.
- Mirchevska, B., Pek, C., Werling, M., Althoff, M., & Boedecker, J. (2018). High-level decision making for safe and reasonable autonomous lane changing using reinforcement learning. *21st IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 2156–2162.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533.
- Pardo, F., Tavakoli, A., Levdik, V., & Kormushev, P. (2018). Time limits in reinforcement learning. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, PMLR 80, 4045–4054.
- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*.
- Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). Prioritized experience replay. *International Conference on Learning Representations (ICLR)*.
- Towers, M., et al. (2024). Gymnasium: A standard interface for reinforcement learning environments. arXiv:2407.17032.
- Treiber, M., Hennecke, A., & Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. *Physical Review E, 62*, 1805–1824.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *Proceedings of the AAAI Conference on Artificial Intelligence, 30*.
- Wang, P., Chan, C.-Y., & de La Fortelle, A. (2018). A reinforcement learning based approach for automated lane change maneuvers. *2018 IEEE Intelligent Vehicles Symposium (IV)*, 1379–1384.

---

## Appendix A. Vehicle-selection study (outside the proposal's scope)

This study is not part of the proposal. It is the research question of the first notebook version, kept at the project owner's request. It was ported unchanged into `appendix/vehicle_selection/`, and `PORTING.md` lists every change made in the port. None of its numbers can be compared with the main results, because it uses a different environment configuration, decision rate, observation and checkpoint rule.

**Question.** Which surrounding vehicles should a highway DQN observe? Each method fills the four non-ego observation slots from the vehicles within 120 m, front and rear, in all lanes:
- `nearest` takes the four smallest Euclidean distances.
- `risk` takes the four highest priority scores *s* = *w*<sub>lane</sub> (1 + λ*c*/*v*<sub>s</sub>) / (1 + |*d*<sub>x</sub>|/*d*<sub>s</sub>). Here *c* is the longitudinal closing speed, *d*<sub>s</sub> = 30 m, *v*<sub>s</sub> = 10 m/s and λ = 2, and the lane weights are 1.0, 0.8 and 0.3 for the same, adjacent and other lanes.
- `risk_no_closing` uses the same score without the closing term, as an ablation.

**Its own settings.** The study uses 10 Hz simulation with 5 Hz decisions (150 per episode), 30 traffic vehicles, the custom 120 m front-and-rear sensor and off-road termination. Training uses γ = 0.99, 150,000 steps, a 50,000-transition buffer, updates every 4 steps, a target copy every 1,000 steps, and ε decaying over 60% of training. Validation runs 10 episodes every 10,000 steps, and checkpoints are chosen by lowest validation collision rate, then progress. There were three seeds (7, 17, 27) per selector, and evaluation used 100 test episodes per density. The full run took 80 minutes of wall-clock time with 6 parallel jobs. It used 9 × 150,000 = 1,350,000 training interactions at the 5 Hz decision rate, which are not included in Table 3.

| Density | `nearest` | `risk` | `risk_no_closing` |
|---|---|---|---|
| Light (0.6) | 0.28 | 0.61 | 0.47 |
| Moderate (1.0) | 0.96 | 0.95 | 0.93 |
| Dense (1.5) | 1.00 | 1.00 | 0.99 |
| Partner observed 1 s before impact | 669 / 670 | 750 / 763 | 692 / 715 |

*Table A1. Test collision rate (mean over three training seeds) and partner coverage. The coverage row counts crashes whose partner was identified and whose decision history reaches 1 s before impact (`EXPERIMENT_LOG.md`, `partner_coverage.csv`).*

![Figure A1: Appendix selector results](figures/appendix_selection_collision_progress.png)

*Figure A1. Appendix study: episode collision rate (left) and mean longitudinal progress (right) against the traffic density multiplier for the three selectors (bold: mean over training runs; thin: individual runs).*

**Results.** Every selector collided in more than 90% of moderate and dense episodes. In light traffic `nearest` did best (0.28), but the per-seed values vary widely; `risk`, for example, ranged from 0.43 to 0.86. The collision partner was in the observation one second before impact in almost every crash: 669 of 670 for `nearest`, 750 of 763 for `risk` and 692 of 715 for `risk_no_closing`. Two seconds before impact the shares were somewhat lower (633/663, 677/750, 628/711).

**Why it does not answer its question.** The base agent never learned to avoid collisions under this design. With mean collision rates of 0.93–1.00 at moderate and dense traffic, there is no room for a better observation to show a safety benefit. The partner-coverage diagnostic also shows that the agent almost always saw the vehicle it later hit, so observation coverage was not the bottleneck. Why learning failed at these settings was not investigated. The 5 Hz decision rate, which shrinks the γ = 0.99 horizon to about 20 s of driving, and the 50k buffer over 150k steps are untested candidates. Answering the selection question would first need a base agent that drives safely under the study's settings.
