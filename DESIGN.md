# Design contract

Scope source: `../root_proposal.txt`. Python package `hdqn/`, tests in `tests/` (pytest, stdlib + installed deps only).
Interpreter: `python3` (~/py, Python 3.14). highway-env 1.12.1, gymnasium 1.2.2, torch 2.12 (CPU by default).

## Fixed decisions
- Env: `highway-fast-v0` defaults pinned in `hdqn/envs.py:BASE_CONFIG` (3 lanes, 20 vehicles, 30 s, 5 Hz sim, 1 Hz policy -> max 30 decisions/episode).
- Observation: built-in Kinematics, 5 slots x [presence, x, y, vx, vy], normalised, flattened to 25 float32; ego absolute x zeroed (`FlatKinematics`).
- Actions: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER (DiscreteMetaAction, target speeds 20/25/30 m/s).
- Densities (`vehicles_density`): light 0.6, moderate 1.0, dense 1.5. Training at moderate.
- Common evaluation reward: default env reward (collision -1, right lane 0.1, high speed 0.4, normalised). Every evaluation uses `make_env(density)` with the default collision reward, whatever the policy was trained on.
- Training-time reward: default, except the collision-penalty experiment varies `collision_reward`.
- Seeds: training resets drawn in [0, 1e9); validation 1e9+i; development 1_000_100_000+i; test 2e9+i (`envs.seeds`). Test seeds are used only for final evaluation.
- Checkpoint selection: highest mean validation return under the run's own training reward, earliest on ties. Rule-based thresholds are tuned on the same validation seeds with the same criterion (common reward).
- Terminated (crash) masks bootstrapping; truncated (time limit) bootstraps.
- Experiments: `main` (collision_reward -1); penalty variants `pen0` (0), `pen3` (-3), `pen10` (-10); 3 training seeds each (0, 1, 2), equal budgets. 100 test episodes per density per model; baselines on the same seeds.

## Policy protocol
Any object with `act(obs: np.ndarray[25]) -> int` and `reset(seed: int | None) -> None` (called at each episode start; stateless policies ignore it). `name` attribute (str).

## Module ownership and interfaces
- `hdqn/envs.py` (written): `make_env`, `env_config`, `decode`, `seeds`, constants.
- `hdqn/policies.py` (role B): `RandomPolicy(seed)`, `RuleBasedPolicy(params: RuleParams)`, `RuleParams` dataclass, `tune_rule_based(n_episodes, density) -> (RuleParams, DataFrame)`.
- `hdqn/dqn.py` (role A): `DQNConfig`, `QNetwork`, `ReplayBuffer`, `DQNPolicy(net)`, `train(cfg, seed, collision_reward, out_dir) -> Path(best.pt)`, `load_policy(path) -> DQNPolicy`.
- `hdqn/evaluate.py` (role C): `run_episode(env, policy, scenario_seed, log_steps=False) -> (dict, list[dict] | None)`, `run_episodes(policy, seeds, density="moderate", collision_reward=-1.0, log_path=None) -> DataFrame`, `summarize(df, by) -> DataFrame`.
- `hdqn/experiment.py` (role C): CLI orchestration (pilot, train, tune, evaluate, aggregate, figures, videos), parallel processes.
- `hdqn/plots.py`, `hdqn/video.py` (role C).

## Output layout
- `runs/<experiment>/seed<k>/`: `config.json`, `train_episodes.csv`, `losses.csv`, `validation.csv`, `best.pt`, `last.pt`, `complete.json`.
- `results/`: `<split>/` (evaluation CSVs, summary tables, `logs/` compressed step logs), `figures/`, `videos/`.

## Episode metrics schema (`evaluate.run_episodes` -> DataFrame, one row per episode)
`scenario_seed, episode, density, collision (0/1), completion (0/1: time limit reached without crash), steps, duration_s (steps / policy_frequency), distance_m (ego x end - start), avg_speed_mps (distance_m / duration_s), mean_speed_mps (mean ego speed over decisions), lane_changes (ego lane-index changes between decisions), lane_changes_per_min, lane_change_requests (actions 0/2), return (sum of env rewards under the env's collision_reward), a0..a4 (action counts), crash_type (rear_end | struck_from_behind | lane_change | side | unknown | "" when no crash)`.
Callers add identity columns: `policy, experiment, train_seed, split`.

Step logs (optional, csv.gz): one row per decision: `scenario_seed, t, action, reward, lane, target_lane, speed, x, y, crashed`.

## Cross-module signatures
- `dqn.train(cfg, seed, collision_reward, out_dir, validate_fn=None)`; `validate_fn` defaults to `evaluate.run_episodes` (injectable for tests).
- `policies.tune_rule_based(n_episodes=50, density="moderate", n_jobs=1, run_fn=None)`; `run_fn` defaults to `evaluate.run_episodes`.
- `plots.make_all(runs_dir, results_dir, split) -> list[Path]` (reads only the CSVs above).
- `video.record_episode(policy, density, scenario_seed, path, title=None) -> dict` (episode metrics row; mp4 at `path`).

## Implementation notes (added after build)
- Final DQN settings and their pilot evidence: `EXPERIMENT_LOG.md` (gamma 0.99, buffer 200k, 60k steps, 50 validation episodes every 2,500 steps).
- `run_episodes` also returns `density_value`; crash type is decided at the simulation frame of the crash (post-crash sliding distorts end-of-step geometry); `video.record_episode` reuses `evaluate.run_episode`.
- `evaluate` refuses runs whose `config.json` contradicts the experiment's collision reward or differs in budget/hyperparameters across seeds and experiments; per-(policy, density) parts are cached under `results/<split>/parts/` keyed by seeds, checkpoint hash and code hash.
- Tables: DQN rows mean ± SD across training seeds with the per-seed range; baselines mean with 95% bootstrap interval over episodes. Rule-tuning ties break on lower collision rate.
- Target speeds are the library default 20/25/30 m/s; the 20 m/s floor means a lane-keeping policy cannot follow slower leaders (reported, not changed).
- Videos, render only: `record_episode` patches `LaneGraphics` dashes to 6 m every 18 m during the rollout (the library's 4.33 m period aliases at 0.2 s per frame, so cars looked as if they drove backwards), writes at `simulation_frequency` fps (real time, 1 s end hold) and adds a caption strip below the frame. Dynamics and metrics are unchanged; diagnosis in `diagnostics/video_strobe/`.

## Follow-up: mixed-density training

The original fixed decisions above describe the proposal experiments. The requested
follow-up adds `DQNConfig.train_density` (light/moderate/dense/mixed) and
`validation_density` (light/moderate/dense/all), both defaulting to moderate.
Mixed training chooses a density uniformly at each episode reset with its own
`SeedSequence([training_seed, 4])` stream, without consuming the exploration, reset
or replay streams. Only `vehicles_density` changes and only before reset.

`tools.mixed_density` runs a fresh moderate-only control and a mixed-density arm,
each at the reference 60k-step budget and training seeds 0/1/2, with collision reward
-1. Both validate equally over light/moderate/dense (50 episodes per density, every
2500 steps). Selection is highest macro mean return, earliest on ties. The control
is retrained because the original checkpoints were selected on moderate density only.
Development evaluation uses identical scenarios and the common reward in both arms.
Results and run directories are separate: `runs/density/` and `results/density/`.
Episode sampling is equal in expectation; step exposure is measured, not assumed equal.
Per-density validation and actual interaction counts are retained. All-density
validation leaves training updates and random streams unchanged. New run identities
include both density settings; old configs missing them mean moderate-only for safe
reuse/comparison. Checkpoint environment metadata records all mixed training settings.

## Follow-up: Double DQN

`DQNConfig.double_dqn` is an opt-in boolean, default false. When enabled, the target
is `r + gamma * (1-terminated) * Q_target(s', argmax_a Q_online(s', a))`. Selection
and evaluation both run without gradients. The online prediction for the chosen
current action is the only quantity differentiated. Vanilla behavior and the
termination/truncation convention remain available under the default flag.
Saved configs and checkpoints record the flag; absence in old configs means false.
Completed vanilla runs can be reused as vanilla, but cannot be reused as Double DQN.

`tools.double_dqn` compares the existing moderate-only and mixed DQN controls with
six newly trained Double DQN agents, matching the Step 2 hyperparameters, budgets,
training seeds, environment and all-density checkpoint-selection rule. It checks
runtime versions and rejects mismatched controls. All twelve checkpoints are evaluated
on identical development scenarios under current inference code. Pairing is by
training seed within each training-density condition. Runs and results are separate
under `runs/double_dqn/` and `results/double_dqn/`. These are exploratory development
results, not a fresh held-out test evaluation or proof of Q-value overestimation.

## Follow-up: lower-speed controls and parallel validation

`DQNConfig.target_speeds=None` means historical controls; a supplied finite,
nonnegative, increasing, uniformly spaced grid is written into the environment's
DiscreteMetaAction configuration and saved metadata. The experiment adds 15 m/s
to 20/25/30 m/s, preserving five actions, 5 m/s increments and 25 m/s initial speed.
Reward normalization/ranges remain unchanged. Missing grids in old run identities
normalize to None. Loaded policies carry the grid into evaluation and rendering.

`validation_workers` is an execution option, not a learning hyperparameter. The
default is one. Persistent spawn workers validate immutable CPU network snapshots;
results are assembled in original density/scenario order. The parent training
RNGs, transitions, update schedule and checkpoint-selection rule stay unchanged.
Worker count is recorded separately in config/completion metadata. Custom injected
validation functions remain serial. Tests require bit-exact training/validation
equivalence, and a real-checkpoint benchmark checks every episode metric.

`tools.speed_range` reuses completed mixed DQN controls and trains three lower-speed
agents. All non-treatment hyperparameters/environment fields and runtime versions
must match. Development pairing is within training seed and traffic density.
