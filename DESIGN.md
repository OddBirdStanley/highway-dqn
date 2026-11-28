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
- `results/`: evaluation CSVs, summary tables, `figures/`, `videos/`, `logs/` (compressed step logs).
