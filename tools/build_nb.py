"""Builds proj.ipynb (sources only; nbconvert executes it)."""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(sys.argv[1])
cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------- 0. title
md(r"""
# Learning to Navigate Highway Traffic with Deep Q-Networks

**Project summary.** We train a reinforcement-learning agent to drive on a simulated highway with a Deep Q-Network (DQN) written in PyTorch. At every decision the agent chooses one of five actions (change lane left, change lane right, keep lane and target speed, speed up, slow down) from numerical observations of its own motion and of nearby traffic. The goal is to balance efficient travel against collision avoidance. The simulator is HighwayEnv's `highway-fast-v0`. The agent is trained in moderate traffic and evaluated in light, moderate and dense traffic against a random policy and a rule-based policy. All three policies get the same observation and the same evaluation scenarios. A secondary experiment changes the collision penalty while keeping the training budget equal.

**Research question.** Can a learned policy maintain efficient travel and a low collision rate across different traffic densities? Hoel, Wolff and Laine (2018) trained a DQN to make speed and lane-change decisions for a simulated truck-trailer. Their work is our starting point.

**Suggested learning order:** environment → observation → baselines → Q-values and the DQN update → checks → tiny demonstration → pilot → main experiment → collision-penalty experiment → failures. Read one section, look at its output, then move on.

| Module | Proposal role | Contents |
|---|---|---|
| `hdqn/envs.py` | B | pinned environment config, observation flattening, densities, seed ranges |
| `hdqn/policies.py` | B | random and rule-based policies, rule-threshold tuning |
| `hdqn/dqn.py` | A | Q-network, replay buffer, target network, training loop, checkpoints |
| `hdqn/evaluate.py` | C | rollouts, episode metrics, crash types, step logs |
| `hdqn/experiment.py`, `plots.py`, `video.py` | C | command-line pipeline, tables, figures, videos |
""")

md(r"""
### How to run

The heavy work goes through the command-line pipeline, run from the repository root. Each command skips work whose inputs (seeds, checkpoint hashes, parameters, code) have not changed, and `--jobs N` runs N processes.

| Step | Command | Writes |
|---|---|---|
| 1. Tune the rule-based thresholds on validation seeds | `python3 -m hdqn.experiment tune-rule --episodes 50 --jobs 4` | `results/rule_params.json`, `rule_tuning.csv` |
| 2. Pilot runs (budget, discount factor) | `python3 -m hdqn.experiment pilot --runs-dir runs/pilot --tag g0.9 --seeds 100 101 --set total_steps=60000 gamma=0.9 --jobs 2` (one tag per setting) | `runs/pilot/<tag>/seed<k>/` |
| 3. Train `main`, `pen0`, `pen3`, `pen10` with 3 seeds each | `python3 -m hdqn.experiment train --seeds 0 1 2 --set <pilot choices> --jobs 6` | `runs/<experiment>/seed<k>/` |
| 4. Evaluate every policy on the test seeds | `python3 -m hdqn.experiment evaluate --split test --episodes 100 --jobs 6` | `results/test/episodes.csv`, `logs/` |
| 5. Tables | `python3 -m hdqn.experiment aggregate --split test` | `results/test/summary.csv`, `per_run.csv`, `crash_types.csv`, `tables.md` |
| 6. Figures | `python3 -m hdqn.experiment figures --split test` | `results/figures/` |
| 7. Videos | `python3 -m hdqn.experiment videos --split test --jobs 4` | `results/videos/`, `index.csv` |
| Tests | `python3 -m pytest -q tests` | |

Before the single test evaluation, `--split development` gives a sanity pass on separate development seeds. Test seeds are evaluated only once, after every choice is frozen.

**What this notebook does.** It explains the method, runs fast checks and a tiny training demonstration (seconds, development seeds only), and loads and presents the results that the commands above saved. It never trains the real models and never runs a policy on test seeds. Any cell whose input does not exist yet prints `not available yet: <path>`. To refresh the notebook after the pipeline finishes, run `jupyter nbconvert --to notebook --execute --inplace proj.ipynb` (about a minute).
""")

# ---------------------------------------------------------------- 1. setup
md(r"""
## 1. Setup

The project runs locally on CPU. Importing `hdqn.envs` sets `SDL_VIDEODRIVER=dummy`, so HighwayEnv renders headless without a display. The table records the library versions this notebook ran with. The project used highway-env 1.12.1, gymnasium 1.2.2 and torch 2.12.
""")

code(r"""
import dataclasses
import inspect
import json
import re
import sys
import tempfile
import textwrap
import time
from importlib import metadata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, Markdown, Video, display

ROOT = Path.cwd()
assert (ROOT / "hdqn").is_dir(), f"start Jupyter in the repository root (cwd: {ROOT})"
from hdqn import dqn, envs, evaluate, experiment, policies  # envs: headless SDL

RUNS, RESULTS, SPLIT = Path("runs"), Path("results"), "test"
APPENDIX = Path("appendix/vehicle_selection/results/vehicle_selection_v1")
torch.set_num_threads(1)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 180)
pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "missing"


VERSIONS = {n: version(n) for n in ("highway-env", "gymnasium", "torch", "numpy", "pandas",
                                    "matplotlib", "scipy", "imageio", "imageio-ffmpeg", "pygame-ce")}
VERSIONS["python"] = sys.version.split()[0]
display(pd.DataFrame({"version": VERSIONS}))
if VERSIONS["highway-env"] != "1.12.1":
    print("WARNING: the project used highway-env 1.12.1; behaviour may differ.")
""")

code(r"""
# Helpers for loading saved results; missing files are reported, never fatal.
def available(path):
    if Path(path).exists():
        return True
    print(f"not available yet: {path}")
    return False


def load_csv(path, **kw):
    return pd.read_csv(path, **kw) if available(path) else None


def load_json(path):
    return json.loads(Path(path).read_text()) if available(path) else None


def quiet_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def show_png(path, width=950):
    if available(path):
        display(Image(filename=str(path), width=width))


def show_source(*objects):
    for obj in objects:
        print(inspect.getsource(obj))


def md_sections(text, pattern):
    # Markdown sections whose heading matches `pattern` (regex, case-insensitive).
    parts = re.split(r"(?m)^(?=#{1,6} )", text)
    return [p for p in parts if p.startswith("#") and re.search(pattern, p.splitlines()[0], re.I)]


def demote(text, levels=2):
    # Shift Markdown headings down so saved reports nest under the notebook's sections.
    return re.sub(r"(?m)^(#{1,4}) ", lambda m: "#" * (len(m.group(1)) + levels) + " ", text)
""")

# ---------------------------------------------------------------- 2. environment
md(r"""
## 2. Environment

`highway-fast-v0` is a straight highway with 3 lanes and 20 traffic vehicles. Traffic follows IDM car-following with MOBIL lane changes. In this faster variant the simulation runs at 5 Hz and only collisions involving the ego vehicle are checked: traffic vehicles cannot crash into each other. The policy acts at 1 Hz, so each decision is held for 1 s (5 simulation frames). An episode lasts 30 s, which means **at most 30 decisions**. It ends early when the ego crashes.

We keep the library defaults. `envs.BASE_CONFIG` writes them out explicitly so that a library upgrade cannot change them silently. Only two settings vary:
- `vehicles_density`, between the light, moderate and dense conditions;
- `collision_reward`, at training time only, in the collision-penalty experiment.

The table checks the pinned values against the installed library's defaults.
""")

code(r"""
import gymnasium as gym
from highway_env.envs.highway_env import HighwayEnvFast

lib = HighwayEnvFast.default_config()
probe = gym.make(envs.ENV_ID)             # library defaults, for the observation settings
obs_type = probe.unwrapped.observation_type
rows = []
for key, value in envs.BASE_CONFIG.items():
    if key == "observation":
        for sub, v in value.items():
            default = lib["observation"]["type"] if sub == "type" else getattr(obs_type, sub)
            rows.append((f"observation.{sub}", v, default))
    elif key == "action":
        rows.append(("action.type", value["type"], lib["action"]["type"]))
    else:
        rows.append((key, value, lib.get(key)))
probe.close()
cfg_table = pd.DataFrame(rows, columns=["setting", "pinned (envs.BASE_CONFIG)", "highway-fast-v0 default"])
cfg_table["same"] = [a == b for a, b in zip(cfg_table.iloc[:, 1], cfg_table.iloc[:, 2])]
display(cfg_table.set_index("setting"))
assert cfg_table["same"].all()
""")

md(r"""
**Traffic densities.** `vehicles_density` scales the initial gaps between traffic vehicles (spacing ∝ 1/density). The number of vehicles stays at 20. Training uses moderate traffic, the library default of 1.0. Evaluation covers all three densities.
""")

code(r"""
display(pd.DataFrame({"vehicles_density": envs.DENSITIES,
                      "used for": {d: "training + evaluation" if d == envs.TRAIN_DENSITY else "evaluation"
                                   for d in envs.DENSITIES}}))
""")

md(r"""
**Actions.** `DiscreteMetaAction` has five meta-actions. HighwayEnv's built-in controllers turn each one into steering and acceleration. `IDLE` keeps the current target lane and target speed; it does not mean stop. `FASTER` and `SLOWER` move the target speed one step along a fixed list of target speeds, and a proportional controller then tracks that speed. A lane change toward the road edge is clipped to the current lane, so it acts like `IDLE`.
""")

code(r"""
env = envs.make_env("moderate")
obs, _ = env.reset(seed=envs.seeds("development", 1)[0])
base = env.unwrapped
TARGET_SPEEDS = base.action_type.target_speeds
print("action map:", base.action_type.actions)
assert base.action_type.actions == envs.ACTIONS
print("target speeds (m/s):", TARGET_SPEEDS.tolist())
print(f"ego starts at {base.vehicle.speed:.0f} m/s (target {base.vehicle.target_speed:.0f} m/s) in lane {base.vehicle.lane_index[2]}")
traffic = [v.speed for v in base.road.vehicles if v is not base.vehicle]
print(f"traffic speeds at reset in this scenario: {min(traffic):.1f} to {max(traffic):.1f} m/s")
""")

md(r"""
**Observation.** We use the built-in `Kinematics` observation: 5 slots × `[presence, x, y, vx, vy]`, normalised and flattened into **25 float32 values** (the `FlatKinematics` wrapper).
- Slot 0 is the ego. Its `y`, `vx` and `vy` are absolute. Its absolute `x` is set to 0, because the library clips it to 1 after 200 m and the road position carries no useful information.
- Slots 1–4 hold up to four other vehicles within 200 m, with positions and velocities relative to the ego, sorted by longitudinal distance.
- Vehicles more than two car lengths (10 m) behind the ego are not observed (`see_behind=False`). Empty slots are all zeros, and `presence` tells an empty slot apart from a real vehicle.
- Normalisation divides x by 200 m, y by 12 m and velocities by 80 m/s, then clips to [−1, 1].

The table decodes the reset observation of one development scenario. Lanes are 4 m apart: y = 0, 4, 8 m are lanes 0 (left), 1 and 2 (right).
""")

code(r"""
raw = obs.reshape(envs.N_SLOTS, len(envs.FEATURES))
si = envs.decode(obs)
obs_table = pd.DataFrame(raw, columns=[f"{f} (input)" for f in envs.FEATURES],
                         index=["ego (absolute)"] + [f"vehicle {i} (relative)" for i in range(1, envs.N_SLOTS)])
for j, name in enumerate(["x [m]", "y [m]", "vx [m/s]", "vy [m/s]"], start=1):
    obs_table[name] = si[:, j]
display(obs_table.round(3))
print("shape", obs.shape, obs.dtype, "| inside observation space:", env.observation_space.contains(obs))
env.close()
""")

md(r"""
**One rendered frame** of the same scenario. The ego is green and traffic is blue. The frame shows less road ahead than the observation covers. Under the SDL dummy driver, HighwayEnv's viewer turns off drawing, so the code re-enables it after the viewer is created, as `hdqn/video.py` does. Rendering only draws; it does not change the simulation.
""")

code(r"""
env = envs.make_env("moderate", render=True)
env.reset(seed=envs.seeds("development", 1)[0])
base = env.unwrapped
base.render()                 # creates the viewer
base.viewer.enabled = True    # dummy SDL driver disables drawing; offscreen drawing works
frame = base.render()
env.close()
fig, ax = plt.subplots(figsize=(12, 3))
ax.imshow(frame)
ax.set_axis_off()
ax.set_title(f"development scenario {envs.seeds('development', 1)[0]} at reset (moderate density)", loc="left", fontsize=9)
plt.show()
""")

# ---------------------------------------------------------------- 3. baselines
md(r"""
## 3. Baselines

Both baselines follow the same policy protocol as the DQN: `act(obs) -> action` and `reset(seed)` at each episode start. They receive the same 25-value observation and are evaluated on the same scenario seeds.

**Random policy.** Picks one of the five actions uniformly at random. Its generator is re-seeded at each episode from (policy seed, scenario seed), so its results are reproducible.
""")

code(r"""
show_source(policies.RandomPolicy)
""")

md(r"""
**Rule-based policy.** As the proposal specifies, it stays in its lane and adjusts speed to the observed gap ahead. The leader is the nearest observed vehicle ahead whose lateral offset is under half a lane. The gap is bumper to bumper (centre distance − 5 m).
- `SLOWER` if gap < max(`min_gap_m`, speed × `min_headway_s`), or if the time to collision gap / closing speed is below `ttc_s`;
- `FASTER` if there is no observed leader or gap > speed × `max_headway_s`;
- `IDLE` otherwise. It never requests a lane change.
""")

code(r"""
show_source(policies.RuleParams, policies.RuleBasedPolicy.act)
""")

md(r"""
**Threshold tuning.** We tune the thresholds like a hyperparameter: a grid search on the validation seeds at moderate density, scored with the common evaluation reward. The selection rule matches the DQN's checkpoint rule: highest mean return, with ties going to the lower collision rate. Test seeds are not used.
""")

code(r"""
print("grid:", policies.GRID)
spec = load_json(RESULTS / "rule_tuning.json")
tuning = load_csv(RESULTS / "rule_tuning.csv")
RULE_PARAMS = experiment.load_rule_params(RESULTS)   # None until tune-rule has run
if spec is not None and tuning is not None:
    print(f"{len(tuning)} combinations x {spec['n_episodes']} validation episodes, {spec['density']} density, "
          f"seeds {spec['seeds'][0]}..{spec['seeds'][-1]}")
if tuning is not None:
    ranked = tuning.sort_values(["return_mean", "collision_rate"], ascending=[False, True], kind="stable")
    ranked = ranked.reset_index(drop=True)
    keys = list(policies.GRID)
    if RULE_PARAMS is not None:
        ranked.insert(0, "chosen", (ranked[keys] == pd.Series({k: RULE_PARAMS[k] for k in keys})).all(axis=1))
    print("top 8 of the grid (by mean validation return):")
    display(ranked.head(8))
print("chosen thresholds (results/rule_params.json):", RULE_PARAMS)
""")

md(r"""
**A structural limit.** The rule-based policy can only slow down to the lowest target speed. A lane-keeping policy therefore cannot match a leader that is slower than that, and it closes in on such a leader whatever its thresholds are. Traffic slows down behind other vehicles, so this happens more often in dense traffic. A second limit comes from the observation: only the four longitudinally nearest vehicles are visible, so a same-lane leader can be pushed out of the observation by closer vehicles in other lanes. The DQN faces the same observation limit, but it can change lanes.
""")

code(r"""
print(f"lowest target speed: {TARGET_SPEEDS.min():.0f} m/s; a lane-keeping policy cannot match a slower leader")
""")

md(r"""
**A quick look at the metrics.** Both baselines run on three development scenarios. The point is to show the per-episode metrics; three episodes are not a result. Section 8 defines the metrics.
""")

code(r"""
rule = policies.RuleBasedPolicy(policies.RuleParams(**RULE_PARAMS) if RULE_PARAMS else None)
demo_seeds = envs.seeds("development", 3)
cols = ["policy", "scenario_seed", "collision", "completion", "steps", "distance_m", "avg_speed_mps",
        "lane_changes", "return", "crash_type"]
baseline_demo = pd.concat([evaluate.run_episodes(p, demo_seeds).assign(policy=p.name)
                           for p in (policies.RandomPolicy(experiment.RANDOM_POLICY_SEED), rule)])
display(baseline_demo[cols].reset_index(drop=True))
""")

# ---------------------------------------------------------------- 4. DQN
md(r"""
## 4. Deep Q-Network

The network maps the 25-value observation through two hidden layers of 128 ReLU units to **five unrestricted Q-values**, one per action. There is no softmax. $Q(s,a)$ estimates the expected discounted return of taking action $a$ now and acting greedily afterwards. These are value estimates, not action probabilities. The greedy policy picks the largest one.

- **Exploration:** with probability $\epsilon$ take a random action, otherwise the greedy one. $\epsilon$ decays linearly from `eps_start` to `eps_end` over the first `exploration_fraction` of the budget, then stays constant. Evaluation is always greedy ($\epsilon = 0$).
- **Replay:** every transition $(s, a, r, s', \text{terminated})$ goes into a ring buffer. Gradient steps use uniformly sampled mini-batches, which breaks up temporal correlation and reuses data.
- **Target network:** a copy of the online network, hard-copied every `target_update` environment steps. The bootstrap target comes from this copy, so it does not shift with every gradient step.
- **Update:** minimise the Huber loss between $Q_\theta(s,a)$ and the bootstrap target below, using Adam and gradient-norm clipping.

$$y = r + \gamma\,(1-\mathbb{1}_{\text{terminated}})\,\max_{a'} Q_{\text{target}}(s',a')$$

**Terminated vs truncated.** A crash is a true terminal state, so it does not bootstrap. The 30 s limit is an external cutoff of a continuing driving task, and the observation contains no clock. A time-limit transition therefore **does** bootstrap from its final observation, which is stored before the environment is reset. This is vanilla DQN, not Double DQN.

**Time scale.** At 1 Hz each transition covers 1 s and an episode has at most 30 transitions. The discount sets the planning horizon: about $1/(1-\gamma)$ decisions, which is also seconds here. That is about 10 s for $\gamma = 0.9$; $\gamma = 0.99$ gives about 100 s, more than an episode. Each step reward is normalised to [0, 1] (Section 9), so an episode return is at most 30.

The key code, straight from `hdqn/dqn.py`:
""")

code(r"""
show_source(dqn.QNetwork, dqn.bellman_targets, dqn.dqn_update, dqn.epsilon_at)
""")

md(r"""
The interaction loop of `dqn.train`: action selection, storing the transition (only `terminated` masks the bootstrap), updates, target copies and episode resets.
""")

code(r"""
src = inspect.getsource(dqn.train).splitlines()
start = next(i for i, line in enumerate(src) if "for step in range" in line)
stop = next(i for i, line in enumerate(src) if "if step % cfg.val_every" in line)
print(textwrap.dedent("\n".join(src[start:stop])))
""")

md(r"""
**Hyperparameters.** `DQNConfig` holds every learning hyperparameter. The values used in the final runs are read from `runs/main/seed0/config.json`, not typed here. All four experiments share them; the evaluation step refuses mixed configurations. The architecture (25 → 128 → 128 → 5) is the one in the proposal.

**Checkpoint selection.** Every `val_every` steps the greedy policy runs on `val_episodes` validation scenarios (seeds $10^9 + i$) under the run's own training reward. `best.pt` is the checkpoint with the highest mean validation return, keeping the earliest on ties. That is the checkpoint we evaluate. The validation seeds are separate from the training and test seeds.
""")

code(r"""
HP_NOTES = {
    "total_steps": "training budget: environment interactions (decisions) per run",
    "learning_starts": "steps collected before the first gradient step",
    "buffer_size": "replay capacity in transitions (oldest overwritten)",
    "batch_size": "transitions per gradient step, sampled uniformly",
    "lr": "Adam learning rate",
    "gamma": "discount factor; horizon about 1/(1-gamma) decisions = seconds",
    "train_freq": "environment steps between update rounds",
    "gradient_steps": "gradient steps per update round",
    "target_update": "environment steps between hard copies online -> target",
    "eps_start": "initial exploration probability",
    "eps_end": "final exploration probability",
    "exploration_fraction": "share of total_steps over which epsilon decays linearly",
    "hidden": "hidden layer widths (ReLU)",
    "max_grad_norm": "gradient-norm clipping threshold",
    "val_every": "environment steps between validations (checkpoint candidates)",
    "val_episodes": "validation episodes per check",
    "device": "torch device",
}
DEFAULTS = dataclasses.asdict(dqn.DQNConfig())
MAIN_CFG = load_json(RUNS / "main" / "seed0" / "config.json")
used = MAIN_CFG["dqn"] if MAIN_CFG else {}
fmt = lambda v: ",".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)  # str: no display rounding
hp = pd.DataFrame({"default (DQNConfig)": {k: fmt(v) for k, v in DEFAULTS.items()},
                   "runs/main": {k: fmt(used[k]) if k in used else "not available yet" for k in DEFAULTS},
                   "meaning": HP_NOTES})
display(hp)


def set_args(dqn_cfg, always=()):
    # --set overrides that turn DQNConfig() into dqn_cfg (plus the keys in `always`)
    return " ".join(f"{k}={fmt(dqn_cfg[k])}" for k, d in DEFAULTS.items()
                    if k in dqn_cfg and (k in always or fmt(dqn_cfg[k]) != fmt(d)))


cfg = dqn.DQNConfig(**{k: tuple(v) if k == "hidden" else v for k, v in used.items()}) if used else dqn.DQNConfig()
label = "runs/main" if used else "defaults (final config not available yet)"
updates = (cfg.total_steps - cfg.learning_starts) // cfg.train_freq * cfg.gradient_steps + cfg.gradient_steps
print(f"derived ({label}): ~{updates:,} gradient steps per run, epsilon reaches {cfg.eps_end} at step "
      f"{int(cfg.exploration_fraction * cfg.total_steps):,}, {cfg.total_steps // cfg.target_update} target copies, "
      f"{-(-cfg.total_steps // cfg.val_every)} validations")
net = dqn.QNetwork(hidden=cfg.hidden)
print("network:", net.layers, f"\nparameters: {sum(p.numel() for p in net.parameters()):,}")
if used:
    print("training command:", "python3 -m hdqn.experiment train --seeds 0 1 2",
          f"--set {set_args(used)}" if set_args(used) else "")
""")

# ---------------------------------------------------------------- 5. checks
md(r"""
## 5. Checks

A few fast checks of the conventions above. The full suite covers metric arithmetic on a fake environment, crash classification, checkpoint rules, run reuse, the CLI wiring and an end-to-end tiny pipeline. Run it with `python3 -m pytest -q tests`.

**Bellman masking.** With a target network that returns 2 for every action, the target is $r$ for a terminated transition and $r + 2\gamma$ for one that is not terminated, including time-limit truncations.
""")

code(r"""
class ConstantQ(torch.nn.Module):
    def forward(self, x):
        return torch.full((len(x), envs.N_ACTIONS), 2.0)


gamma = 0.9
y = dqn.bellman_targets(ConstantQ(), rewards=torch.tensor([1.0, 1.0]), next_obs=torch.zeros(2, envs.OBS_SIZE),
                        terminated=torch.tensor([1.0, 0.0]), gamma=gamma)
print("targets [terminated, not terminated]:", y.tolist())
assert torch.allclose(y, torch.tensor([1.0, 1.0 + gamma * 2.0]))

cfg_e = dqn.DQNConfig(total_steps=1000, learning_starts=100, exploration_fraction=0.5)
eps = [dqn.epsilon_at(s, cfg_e) for s in (0, 250, 500, 999)]
print("epsilon at steps 0, 250, 500, 999:", [round(e, 3) for e in eps])
assert eps[0] == cfg_e.eps_start and abs(eps[2] - cfg_e.eps_end) < 1e-12 and eps[3] == eps[2]
""")

md(r"""
**Observation shape and space** along a random-policy episode: 25 float32 values inside the declared box, ego `x` = 0, presence flags 0 or 1.
""")

code(r"""
def check_obs(o, space):
    assert o.shape == (envs.OBS_SIZE,) and o.dtype == np.float32 and space.contains(o)
    o = o.reshape(envs.N_SLOTS, len(envs.FEATURES))
    assert o[0, 1] == 0.0 and set(np.unique(o[:, 0])) <= {0.0, 1.0}


env = envs.make_env("moderate")
obs, _ = env.reset(seed=envs.seeds("development", 1)[0])
check_obs(obs, env.observation_space)
rng = np.random.default_rng(0)
n, terminated, truncated = 1, False, False
while not (terminated or truncated):
    obs, _, terminated, truncated, _ = env.step(int(rng.integers(envs.N_ACTIONS)))
    check_obs(obs, env.observation_space)
    n += 1
env.close()
print(f"{n} observations checked; the episode ended by {'crash' if terminated else 'time limit'}")
""")

md(r"""
**Determinism.** A fixed policy on a fixed scenario seed gives an identical episode (metrics and full step log), whether the environment is reused or freshly created. Comparisons between policies on the same seeds rely on this.
""")

code(r"""
seed = envs.seeds("development", 1)[0]
for make_policy in (lambda: policies.RuleBasedPolicy(), lambda: policies.RandomPolicy(0)):
    env = envs.make_env("moderate")
    results = [evaluate.run_episode(env, make_policy(), seed, log_steps=True) for _ in range(2)]  # reused env
    env.close()
    env = envs.make_env("moderate")
    results.append(evaluate.run_episode(env, make_policy(), seed, log_steps=True))               # fresh env
    env.close()
    assert results[0] == results[1] == results[2]
    row, log = results[0]
    print(f"{make_policy().name}: 3 identical rollouts of seed {seed} "
          f"({row['steps']} decisions, distance {row['distance_m']:.1f} m, collision {row['collision']})")
""")

# ---------------------------------------------------------------- 6. tiny demo
md(r"""
## 6. Tiny training demonstration (plumbing only)

This runs `dqn.train` for a few hundred steps into a temporary directory, reloads `best.pt` and evaluates it on three development scenarios. It shows the files a run writes, the validation log and the raw Q-values. **The policy is essentially untrained**: the real budget comes from the pilot (Section 7) and real runs go through the CLI.
""")

code(r"""
demo_cfg = dqn.DQNConfig(total_steps=300, learning_starts=100, batch_size=32, target_update=100,
                         val_every=150, val_episodes=2, exploration_fraction=0.5)
t0 = time.perf_counter()
with tempfile.TemporaryDirectory() as tmp:
    best = dqn.train(demo_cfg, seed=0, collision_reward=envs.DEFAULT_COLLISION_REWARD, out_dir=Path(tmp) / "demo")
    print("files:", sorted(p.name for p in best.parent.iterdir()))
    display(pd.read_csv(best.parent / "validation.csv"))
    print("training episodes:", len(pd.read_csv(best.parent / "train_episodes.csv")),
          "| logged loss rows:", len(pd.read_csv(best.parent / "losses.csv")))
    demo_policy = dqn.load_policy(best)
    print("best checkpoint: step", demo_policy.checkpoint["step"])
    env = envs.make_env("moderate")
    obs, _ = env.reset(seed=envs.seeds("development", 1)[0])
    env.close()
    q = demo_policy.q_values(obs)
    print("Q-values:", {a: round(float(v), 3) for a, v in zip(envs.ACTIONS.values(), q)},
          "-> greedy:", envs.ACTIONS[demo_policy.act(obs)], "(not probabilities: no softmax, no sum to 1)")
    demo_eval = evaluate.run_episodes(demo_policy, envs.seeds("development", 3))
display(demo_eval[cols[1:]])
print(f"demonstration took {time.perf_counter() - t0:.0f} s")
""")

# ---------------------------------------------------------------- 7. pilot
md(r"""
## 7. Pilot and training budget

The proposal fixes the training budget after a pilot and reports it as a number of environment interactions. The pilot trains the main configuration (collision reward −1) on separate pilot seeds (100, 101; the final runs use 0, 1, 2) for several discount factors. The tag `g0.9` means $\gamma = 0.9$. Validation uses the validation seeds only.

When reading the curves, look for:
- the step where validation return levels off (the budget);
- the $\gamma$ with the best and most stable validation return;
- how much the two seeds disagree.

Training returns include exploratory actions. Validation is greedy.
""")

code(r"""
def run_table(run_dirs):
    rows = []
    for run in run_dirs:
        cfg_ = quiet_json(run / "config.json") or {}
        d = cfg_.get("dqn", {})
        val = pd.read_csv(run / "validation.csv") if (run / "validation.csv").exists() else None
        done = quiet_json(run / "complete.json")
        row = {"group": run.parent.name, "seed": int(run.name[4:]), "collision_reward": cfg_.get("collision_reward"), "gamma": d.get("gamma"),
               "total_steps": d.get("total_steps"),
               "steps_validated": int(val["step"].max()) if val is not None and len(val) else 0,
               "status": "complete" if done else "incomplete"}
        if val is not None and len(val):
            b, last = val.loc[val["return"].idxmax()], val.iloc[-1]   # idxmax: earliest on ties
            row.update(best_step=int(b["step"]), best_val_return=b["return"], best_val_collision=b["collision"],
                       last_val_return=last["return"], last_val_collision=last["collision"])
        rows.append(row)
    return pd.DataFrame(rows)


def mean_curve(curves, n=200):
    curves = [(np.asarray(x, float), np.asarray(y, float)) for x, y in curves if len(x) > 1]
    if not curves:
        return None
    lo, hi = max(x.min() for x, _ in curves), min(x.max() for x, _ in curves)
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, n)
    return grid, np.mean([np.interp(grid, x, y) for x, y in curves], axis=0)


def plot_runs(groups, title, window=50):
    # groups: {label: [run_dir, ...]}; thin lines = runs, bold = mean over the steps all runs cover
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, max(len(groups), 1)))
    panels = [("train_episodes.csv", "return", "training return (moving avg, 50 episodes)"),
              ("validation.csv", "return", "validation return"),
              ("validation.csv", "collision", "validation collision rate")]
    for ax, (fname, col, ylabel) in zip(axes, panels):
        for color, (label, runs) in zip(colors, groups.items()):
            curves = []
            for run in runs:
                if not (run / fname).exists():
                    continue
                df = pd.read_csv(run / fname)
                if df.empty:
                    continue
                yv = df[col].rolling(window, min_periods=5).mean() if fname.startswith("train") else df[col]
                ax.plot(df["step"], yv, color=color, lw=0.7, alpha=0.4)
                curves.append((df["step"], yv.bfill()))
            m = mean_curve(curves)
            if m is not None:
                ax.plot(*m, color=color, lw=2, label=label)
        ax.set_xlabel("environment steps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    plt.show()


PILOT_DIRS = (sorted(p for p in (RUNS / "pilot").glob("*/seed*") if experiment.RUN_DIR_RE.match(p.name))
              if available(RUNS / "pilot") else [])
if PILOT_DIRS:
    pilot = run_table(PILOT_DIRS).set_index(["group", "seed"])
    display(pilot)
    groups = {}
    for p in PILOT_DIRS:
        groups.setdefault(p.parent.name, []).append(p)
    gamma_of = lambda runs: (quiet_json(runs[0] / "config.json") or {}).get("dqn", {}).get("gamma", 0)
    groups = dict(sorted(groups.items(), key=lambda kv: gamma_of(kv[1])))
    print("commands:")
    for tag, runs in groups.items():
        cfg_ = quiet_json(runs[0] / "config.json")
        if cfg_:
            print(f"  python3 -m hdqn.experiment pilot --runs-dir runs/pilot --tag {tag} "
                  f"--seeds {' '.join(r.name[4:] for r in runs)} --set {set_args(cfg_['dqn'], always=('gamma',))}")
    plot_runs(groups, "Pilot runs (collision reward -1, pilot seeds; one colour per tag)")
""")

md(r"""
**Budget and hyperparameter choice.** Read from `EXPERIMENT_LOG.md` (the experiment log) when it exists, and from the configuration of the final runs.
""")

code(r"""
log_path = Path("EXPERIMENT_LOG.md")
if available(log_path):
    text = log_path.read_text()
    picked = md_sections(text, r"pilot|budget|gamma|discount|hyperparam|choice")
    display(Markdown(demote("\n\n".join(picked) if picked else text)))
FINAL_DIRS = [p for exp in experiment.EXPERIMENTS for p in sorted((RUNS / exp).glob("seed*"))
              if experiment.RUN_DIR_RE.match(p.name)]
if MAIN_CFG:
    print(f"final configuration (runs/main/seed0): total_steps={MAIN_CFG['dqn']['total_steps']:,}, "
          f"gamma={MAIN_CFG['dqn']['gamma']}; overrides: {set_args(MAIN_CFG['dqn']) or 'none'}")
if FINAL_DIRS:
    final = run_table(FINAL_DIRS).rename(columns={"group": "experiment"})
    display(final.set_index(["experiment", "seed"]))
    done = final[final["status"] == "complete"]
    per_run_steps = sorted({int(v) for v in done["total_steps"]})
    print(f"budget: {', '.join(f'{v:,}' for v in per_run_steps) or '?'} environment interactions per run; "
          f"{int(done['total_steps'].sum()):,} in total over {len(done)} completed runs "
          f"(planned: {len(experiment.EXPERIMENTS)} experiments x {len(experiment.TRAIN_SEEDS)} seeds)")
else:
    print(f"not available yet: {RUNS}/<experiment>/seed<k> for {list(experiment.EXPERIMENTS)}")
""")

# ---------------------------------------------------------------- 8. main experiment
md(r"""
## 8. Main experiment

**Protocol.** The DQN is trained at moderate density (collision reward −1) with training seeds 0, 1 and 2. Each run's `best.pt` is evaluated greedily on **100 test scenarios per density**. The random and rule-based baselines run on the same scenario seeds. Every evaluation uses the common evaluation reward: the default reward with collision reward −1. Test seeds ($2\cdot10^9 + i$) were not used for any choice.

| Metric | Definition (per episode) |
|---|---|
| Collision rate | share of episodes that end in an ego crash |
| Collision-free completion | share of episodes that reach the 30 s limit without a crash |
| Distance travelled | ego x at the end − ego x at the start (m) |
| Average speed | distance / episode duration (m/s); a crash shortens the duration |
| Lane changes per minute | ego lane-index changes between decisions, per minute driven |
| Episode return | sum of step rewards under the common evaluation reward (≤ 30) |

Collision rate and distance pull against each other: a policy that crashes early travels less, and a cautious policy travels less without crashing. Read them together.

**Variability.** For the DQN the unit is the **training seed**. Each seed's mean over 100 episodes is one data point; tables give mean ± SD across the 3 seeds with the per-seed range (a 95 % t-interval across seeds is in `summary.csv`, but with n = 3 its multiplier of 4.3 makes it very wide). The figures show the individual seeds as dots. The baselines are fixed policies, so their intervals are 95 % bootstrap intervals over episodes. Every policy sees the same scenarios, so the comparison is paired.
""")

code(r"""
split_dir = RESULTS / SPLIT
manifest = load_json(split_dir / "manifest.json")
if manifest:
    print(f"split {manifest['split']}: {manifest['episodes']} episodes per policy and density, seeds "
          f"{manifest['seeds'][0]}..{manifest['seeds'][-1]}, densities {manifest['densities']}, "
          f"evaluation collision reward {manifest['collision_reward']}")
    print("rule-based thresholds:", manifest["rule_params"])
    if manifest["checkpoints"]:
        display(pd.DataFrame(manifest["checkpoints"]).T[["experiment", "train_seed", "path"]])
tables_md = (split_dir / "tables.md").read_text() if available(split_dir / "tables.md") else None
if tables_md:
    head, _, _ = tables_md.partition("## Collision-penalty experiment")
    display(Markdown(demote(head)))
""")

md(r"""
Per-seed results of the DQN (each cell is one training seed's mean over the test episodes):
""")

code(r"""
per_run = load_csv(split_dir / "per_run.csv")
DENS = list(envs.DENSITIES)
if per_run is not None:
    d = per_run[(per_run["policy"] == "dqn") & (per_run["experiment"] == "main")].copy()
    if len(d):
        d["collision %"] = 100 * d["collision"]
        pv = d.pivot_table(index="train_seed", columns="density",
                           values=["collision %", "distance_m", "avg_speed_mps", "return"])
        display(pv.reindex(columns=DENS, level=1).round(2))
    else:
        print("no DQN main runs in", split_dir / "per_run.csv")
""")

code(r"""
figs = RESULTS / "figures"
show_png(figs / f"{SPLIT}_main_comparison.png")
show_png(figs / f"{SPLIT}_actions_moderate.png", width=750)
""")

md(r"""
Learning curves of all final runs: thin lines are seeds and bold lines are means. These come from the training and validation logs, not from test data.
""")

code(r"""
show_png(figs / "learning_curves.png")
""")

# ---------------------------------------------------------------- 9. penalty experiment
md(r"""
## 9. Collision-penalty experiment

The proposal asks how changing the collision penalty affects driving behaviour, at equal training budgets. Four training rewards differ only in `collision_reward` $c$: `pen0` ($c = 0$), `main` ($c = -1$, the default), `pen3` ($c = -3$) and `pen10` ($c = -10$). Each has 3 seeds and the same DQN configuration and budget. **All of them are evaluated under the common default reward**, so their numbers are directly comparable. Checkpoint selection uses each run's own training reward, because that reward defines its objective.

**What $c$ does under `normalize_reward=True`.** HighwayEnv sums $c\cdot\text{crashed} + 0.1\cdot\text{right lane} + 0.4\cdot\text{speed}$ (each term in [0, 1]). It then maps the range $[c,\;0.5]$ linearly to [0, 1], so **every step reward is in [0, 1] whatever $c$ is**. Two consequences:
- a crash lowers that step's reward by $-c/(0.5-c)$ compared with the same step without a crash: 0, 0.67, 0.86 and 0.95 for $c = 0, -1, -3, -10$;
- the weight of the speed term becomes $0.4/(0.5-c)$: 0.8, 0.27, 0.11 and 0.04.

A stronger penalty therefore also weakens the incentive to drive fast. The experiment varies the ratio of crash penalty to speed reward.

Even `pen0` penalises crashes, because a crash ends the episode and forfeits all the future (non-negative) step rewards. The table checks these numbers against the installed environment by setting the crash flag on a live vehicle.
""")

code(r"""
from highway_env.envs.highway_env import HighwayEnv

print(inspect.getsource(HighwayEnv._reward))
names = {v: k for k, v in experiment.EXPERIMENTS.items()}
rows = []
for c in sorted(experiment.EXPERIMENTS.values(), reverse=True):
    env = envs.make_env("moderate", collision_reward=c)
    env.reset(seed=envs.seeds("development", 1)[0])
    base = env.unwrapped
    r_ok = base._reward(1)
    base.vehicle.crashed = True
    r_crash = base._reward(1)
    env.close()
    rows.append({"experiment": names[c], "collision_reward c": c, "-c/(0.5-c)": -c / (0.5 - c) + 0.0,
                 "measured crash drop": r_ok - r_crash, "speed weight 0.4/(0.5-c)": 0.4 / (0.5 - c),
                 "right-lane weight 0.1/(0.5-c)": 0.1 / (0.5 - c)})
pen_table = pd.DataFrame(rows).set_index("experiment")
display(pen_table.round(3))
assert np.allclose(pen_table["-c/(0.5-c)"], pen_table["measured crash drop"])
""")

code(r"""
if tables_md:
    _, sep, tail = tables_md.partition("## Collision-penalty experiment")
    display(Markdown(demote(sep + tail)))
show_png(figs / f"{SPLIT}_penalty.png")
if per_run is not None:
    d = per_run[(per_run["policy"] == "dqn") & per_run["experiment"].isin(list(experiment.EXPERIMENTS))].copy()
    if len(d):
        d["collision %"] = 100 * d["collision"]
        order = sorted(experiment.EXPERIMENTS, key=lambda e: -experiment.EXPERIMENTS[e])
        pv = d.pivot_table(index=["experiment", "train_seed"], columns="density", values=["collision %", "distance_m"])
        pv = pv.reindex(columns=DENS, level=1)
        print("per training seed (mean over test episodes):")
        display(pv.reindex([e for e in order if e in pv.index.get_level_values(0)], level=0).round(1))
""")

# ---------------------------------------------------------------- 10. failures
md(r"""
## 10. Failure analysis

Each crash is classified at the simulation frame where it happens (`evaluate.classify_crash`):

| Crash type | Meaning |
|---|---|
| `rear_end` | ego in its lane, partner in the same lane **ahead**: the ego ran into a slower leader |
| `struck_from_behind` | partner in the same lane **behind**: a faster follower ran into the ego |
| `lane_change` | the ego was still moving between lanes (lane ≠ target lane, or heading > 0.02 rad) |
| `side` | partner in another lane while the ego was not changing lanes, e.g. a vehicle merging into the ego |
| `unknown` | no crashed partner found |

The type has to be read at the crash frame. Afterwards both vehicles brake, and a faster ego can pass through its partner, which would turn a rear-end crash into "struck from behind".
""")

code(r"""
crashes = load_csv(split_dir / "crash_types.csv")
if crashes is not None:
    display(crashes)
show_png(figs / f"{SPLIT}_crash_types.png", width=800)
""")

md(r"""
**Step logs before crashes.** For each decision the evaluation logs the action, the reward, the ego lane and target lane, speed and position *after* that decision interval. The excerpts show the last five decisions of the first two crashes at moderate density (dense if there are none) for two policies: the DQN `main` seed with the median moderate-density return (the same seed the videos use), and the rule-based policy.
""")

code(r"""
EPISODES = experiment.read_episodes(split_dir / "episodes.csv") if available(split_dir / "episodes.csv") else None
if EPISODES is not None:
    sources = []
    dqn_mod = EPISODES[(EPISODES["policy"] == "dqn") & (EPISODES["experiment"] == "main") & (EPISODES["density"] == "moderate")]
    if len(dqn_mod):
        k = experiment.median_seed(dqn_mod.groupby("train_seed")["return"].mean().to_dict())
        sources.append((f"DQN main seed {k}", f"main_seed{k}", "dqn", "main", k))
    sources.append(("Rule-based", "rule_based", "rule_based", experiment.BASELINE, experiment.NO_SEED))
    for title, label, pol, exp, ts in sources:
        sel = EPISODES[(EPISODES["policy"] == pol) & (EPISODES["experiment"] == exp) & (EPISODES["train_seed"] == ts)
                       & (EPISODES["collision"] == 1)]
        dens = next((d for d in ("moderate", "dense") if (sel["density"] == d).any()), None)
        if dens is None:
            print(f"{title}: no crashes at moderate or dense density")
            continue
        log_file = split_dir / "logs" / f"{label}_{dens}.csv.gz"
        if not available(log_file):
            continue
        log = pd.read_csv(log_file)
        for _, ep in sel[sel["density"] == dens].sort_values("episode").head(2).iterrows():
            steps = log[log["scenario_seed"] == ep["scenario_seed"]].tail(5).copy()
            steps["action"] = steps["action"].map(envs.ACTIONS)
            display(Markdown(f"**{title}, {dens}, scenario {ep['scenario_seed']}: `{ep['crash_type']}` crash "
                             f"after {ep['steps']} decisions, {ep['distance_m']:.0f} m**"))
            display(steps[["t", "action", "reward", "lane", "target_lane", "speed", "x", "crashed"]].round(2))
""")

md(r"""
**Videos.** `videos --split test` re-simulates the selected episodes with rendering: for the DQN `main` median seed and for the rule-based policy, at moderate and dense density, the first collision-free episode and the first two crashes. It checks that each video reproduces the logged episode (`match`). Videos play in real time, carry a caption strip below the road, and redraw lane dashes 18 m apart during recording to avoid a strobe effect. One success and one failure are embedded below; the others are linked.
""")

code(r"""
MAX_EMBED = 3_000_000   # bytes per embedded video; keeps the notebook small
index = load_csv(RESULTS / "videos" / "index.csv", keep_default_na=False)
if index is not None:
    index = index[index["split"].astype(str) == SPLIT]
    if index.empty:
        print(f"no {SPLIT} videos in {RESULTS / 'videos' / 'index.csv'} yet")
    display(index[["policy", "experiment", "train_seed", "density", "kind", "rank", "scenario_seed",
                   "collision", "distance_m", "crash_type", "match"]])
    embedded = []
    for kind in ("success", "failure"):
        cand = index[index["kind"] == kind]
        cand = pd.concat([cand[cand["policy"] == "dqn"], cand[cand["policy"] != "dqn"]])
        for _, r in cand.iterrows():
            p = Path(r["path"])
            if p.exists() and p.stat().st_size <= MAX_EMBED:
                crash = f", {r['crash_type']} crash" if r["crash_type"] else ""
                who = f"DQN {r['experiment']} seed {r['train_seed']}" if r["policy"] == "dqn" else "Rule-based"
                display(Markdown(f"**{kind}: {who}, {r['density']}, scenario {r['scenario_seed']}{crash}** "
                                 f"({p.stat().st_size / 1e3:.0f} kB)"))
                display(Video(str(p), embed=True, width=720, html_attributes="controls loop muted"))
                embedded.append(str(p))
                break
    others = [p for p in index["path"] if p not in embedded]
    if others:
        display(Markdown("Other videos:\n\n" + "\n".join(f"- [{Path(p).name}]({p})" for p in others)))
""")

# ---------------------------------------------------------------- 11. conclusions
md(r"""
## 11. Conclusions

The cell below reads the key numbers from `results/test/summary.csv`: DQN cells are mean ± SD across training seeds (per-seed range), baseline cells are mean [95 % bootstrap interval], as in Section 8. Nothing in it is typed by hand.
""")

code(r"""
summary = load_csv(split_dir / "summary.csv")


def cell(pol, exp, dens, metric, scale=1.0, dec=1):
    r = summary[(summary["policy"] == pol) & (summary["experiment"] == exp)
                & (summary["density"] == dens) & (summary["metric"] == metric)]
    if r.empty:
        return "-"
    r = r.iloc[0]
    s = f"{r['mean'] * scale:.{dec}f}"
    if r.get("ci_method") == "t95_train_seeds" and np.isfinite(r["std"]):
        return s + f" ± {r['std'] * scale:.{dec}f} ({r['seed_min'] * scale:.{dec}f}–{r['seed_max'] * scale:.{dec}f})"
    return s + (f" [{r['ci_low'] * scale:.{dec}f}, {r['ci_high'] * scale:.{dec}f}]" if np.isfinite(r["ci_low"]) else "")


if summary is not None:
    groups = [("random", experiment.BASELINE, "Random"), ("rule_based", experiment.BASELINE, "Rule-based")]
    groups += [("dqn", e, f"DQN {e} (c={c:g})") for e, c in sorted(experiment.EXPERIMENTS.items(), key=lambda kv: -kv[1])]
    rows = [{"density": dens, "policy": label,
             "collision %": cell(p, e, dens, "collision", 100), "completion %": cell(p, e, dens, "completion", 100),
             "distance m": cell(p, e, dens, "distance_m", 1, 0), "avg speed m/s": cell(p, e, dens, "avg_speed_mps", 1, 2),
             "lane changes/min": cell(p, e, dens, "lane_changes_per_min", 1, 2), "return": cell(p, e, dens, "return", 1, 2)}
            for dens in DENS for p, e, label in groups]
    key = pd.DataFrame(rows)
    key = key[key.iloc[:, 2:].ne("-").any(axis=1)].set_index(["density", "policy"])
    display(key)
    means = summary[summary["metric"].isin(["collision", "distance_m"])].pivot_table(
        index=["policy", "experiment", "density"], columns="metric", values="mean")
    for dens in DENS:
        try:
            dq, rb = means.loc[("dqn", "main", dens)], means.loc[("rule_based", experiment.BASELINE, dens)]
        except KeyError:
            continue
        print(f"{dens:>8}: DQN main collision {100 * dq['collision']:.1f}% vs rule-based {100 * rb['collision']:.1f}%; "
              f"distance {dq['distance_m']:.0f} m vs {rb['distance_m']:.0f} m")
""")

md(r"""
**Summary of findings (test split, 100 episodes per density, 3 training seeds per DQN configuration).**

- **At the training density (moderate)** the DQN collides in 4.0 % ± 5.3 of episodes (seeds 0–10 %), against 11 % for the rule-based policy and 97 % for the random policy. It covers about the same distance as the rule-based policy (636 m vs 643 m) and earns a slightly higher common return (22.3 vs 21.9). It gets there by changing lanes (about 7 per minute) instead of queueing behind slower vehicles.
- **Dense traffic** is hard for every policy: the DQN collides in 55 % ± 10 of episodes and the rule-based policy in 80 %. The DQN still travels further (439 m vs 335 m). Most crashes are rear-ends (143 of 166 for the DQN, 78 of 80 for the rule-based policy). The lowest target speed is 20 m/s, so once a vehicle is boxed in behind a slower leader, braking alone cannot prevent the crash.
- **Light traffic** shows a generalisation gap. The rule-based policy is perfect (0 % collisions, 756 m), while the DQN is more cautious than it needs to be (22.7 m/s, 676 m, 2.7 % collisions). One seed weaves between lanes (40 lane changes per minute), a behaviour that the reward never penalises.
- **Collision penalty.** Moving the training collision reward from 0 to −1 cuts moderate-density collisions from 43 % to 4 % at a cost of about 4 m/s of speed. Going further (−3, −10) lowers speed a little more (20.7 and 20.4 m/s) but gives no clear safety gain beyond the seed-to-seed spread, and in dense traffic all three penalised variants collide in about 55 % of episodes. Because `normalize_reward=True` rescales every step reward into [0, 1], a stronger penalty mainly shrinks the speed incentive; c = 0 still punishes crashes through the reward it forfeits for the rest of the episode.
- **Variability.** The three training seeds of one configuration differ noticeably: moderate-density collisions range from 0 to 10 %, and lane changes per minute in light traffic from 3 to 40. Only three seeds, a single pilot-chosen hyperparameter set, a simplified simulator (`highway-fast-v0`: traffic vehicles cannot collide with each other, 1 Hz decisions, three target speeds) and an observation of the ego plus four nearby vehicles, almost all of them ahead, limit how far these results generalise.
""")

# ---------------------------------------------------------------- appendix
md(r"""
## Appendix A. Vehicle-selection study (outside the proposal's scope)

**This study is not part of the proposal.** The notebook as first received asked a different question: *which* surrounding vehicles a highway DQN should observe. At the owner's request it is kept as an appendix, ported unchanged into `appendix/vehicle_selection/` (changes listed in its `PORTING.md`). It has **its own environment settings**, which differ from Sections 2–11:
- 10 Hz simulation and 5 Hz policy;
- 30 traffic vehicles;
- a custom 120 m sensor that sees front and rear;
- off-road termination, $\gamma = 0.99$;
- checkpoints chosen by lowest validation collision rate, then progress.

None of its numbers can be compared with the main results.

**Selectors.** Each method fills the four non-ego slots from the vehicles within 120 m (front and rear, all lanes):
- `nearest`: the four smallest Euclidean distances;
- `risk`: the four highest priority scores $s = w_{\text{lane}}\,\dfrac{1 + \lambda c/v_s}{1 + |d_x|/d_s}$, where $c$ is the longitudinal closing speed, $d_s = 30$ m, $v_s = 10$ m/s, $\lambda = 2$, and lane weights are 1.0 / 0.8 / 0.3 for same / adjacent / other lanes;
- `risk_no_closing`: the same score with the closing term removed (ablation).

Chosen vehicles are always encoded in distance order. One DQN is trained per selector, with the same budget and seeds.

**Partner coverage.** For crashes with a known partner, the study checks the decision 1 s and 2 s before the first crash frame. It asks whether the partner was outside the sensor range, in range but left out by the selector, or selected into the observation. `selected_given_in_range` is the share selected among in-range partners. These are descriptive diagnostics: an omitted partner suggests a mechanism but does not prove that observing it would have prevented the crash.

**How to run:**

`python3 -m appendix.vehicle_selection.run --mode pilot --jobs 6`, then `--mode full --allow-full --jobs 6`.

Outputs go to `appendix/vehicle_selection/results/vehicle_selection_v1/<mode>/`. Pilot mode is 20k steps, 1 seed and 10 development episodes. Full mode is 150k steps, 3 seeds and 100 test episodes. The cells below show the full results when they exist and fall back to the pilot.
""")

code(r"""
full_ready = (APPENDIX / "full" / "per_training_run.csv").exists()
if not full_ready:
    print(f"not available yet: {APPENDIX / 'full' / 'per_training_run.csv'} (falling back to the pilot)")
APP_DIR = APPENDIX / ("full" if full_ready else "pilot")
app_spec = load_json(APP_DIR / "experiment.json")
if app_spec:
    t = app_spec["train"]
    print(f"showing {APP_DIR}: mode {app_spec['mode']}, split {app_spec['evaluation_split']}, "
          f"{len(app_spec['evaluation_seeds'])} episodes per density, training seeds {app_spec['training_seeds']}, "
          f"{t['total_steps']:,} steps, gamma {t['gamma']}")
    if app_spec["mode"] != "full":
        print("PILOT: one short run per selector on development seeds; a plumbing and trend check, not a result.")
    # Settings that differ from the main project; unset keys resolve to library defaults.
    def flat(cfg_):
        out = {}
        for k, v in cfg_.items():
            out.update({f"{k}.{s}": w for s, w in v.items()} if isinstance(v, dict) else {k: v})
        return out
    lib_flat = flat(lib)
    lib_flat.update({f"observation.{s}": getattr(obs_type, s) for s in envs.BASE_CONFIG["observation"] if s != "type"})
    lib_flat["action.target_speeds"] = TARGET_SPEEDS.tolist()
    a_env, m_env = flat(app_spec["environment"]), flat(envs.BASE_CONFIG)
    skip = ("screen_", "offscreen_rendering", "show_trajectories", "observation.")  # rendering; replaced obs
    rows = [("policy input", "custom 120 m sensor: ego + 4 selected vehicles, front and rear",
             "built-in Kinematics: ego + 4 nearest, ahead or up to 10 m behind")]
    for k in sorted(set(a_env) | set(m_env)):
        a, m = a_env.get(k, lib_flat.get(k)), m_env.get(k, lib_flat.get(k))
        if a != m and not k.startswith(skip):
            rows.append((k, a, m))
    rows.append(("gamma / checkpoint rule", f"{t['gamma']} / lowest validation collision rate, then progress",
                 "pilot choice / highest validation return"))
    display(pd.DataFrame(rows, columns=["setting", "appendix", "main project"]).set_index("setting"))
""")

code(r"""
app_runs = load_csv(APP_DIR / "per_training_run.csv")
if app_runs is not None:
    agg = app_runs.groupby(["method", "density_value", "density"]).agg(
        seeds=("train_seed", "nunique"), episodes=("episodes", "sum"), collision_rate=("collision_rate", "mean"),
        completion_rate=("completion_rate", "mean"), progress_m=("progress_m", "mean"),
        avg_speed_mps=("avg_speed_mps", "mean"), lane_changes_per_min=("lane_changes_per_min", "mean"),
        approach_selection_fraction=("approach_selection_fraction", "mean"))
    print("mean over training seeds:")
    display(agg.reset_index(level="density_value", drop=True).round(3))
cov = load_csv(APP_DIR / "partner_coverage.csv")
if cov is not None and len(cov):
    c = cov.groupby(["method", "lead_seconds"])[["collision_events", "known_partner", "eligible_history",
                                                 "candidate_in_range", "partner_selected", "selector_excluded"]].sum()
    c["selected_given_in_range"] = c["partner_selected"] / c["candidate_in_range"].replace(0, np.nan)
    print("partner coverage, summed over densities and seeds:")
    display(c.round(3))
""")

code(r"""
show_png(APP_DIR / "collision_and_progress.png", width=850)
show_png(APP_DIR / "training_curves.png", width=850)
show_png(APP_DIR / "selector_comparison.png", width=850)
show_png(APP_DIR / "failure_example.png", width=850)   # scene 1 s before the first logged crash
if (APP_DIR / "risk_example.mp4").exists():
    display(Markdown(f"Example video (not embedded): [{APP_DIR / 'risk_example.mp4'}]({APP_DIR / 'risk_example.mp4'})"))
""")

# ---------------------------------------------------------------- references
md(r"""
## References

- Hoel, C.-J., Wolff, K., & Laine, L. (2018). Automated Speed and Lane Change Decision Making using Deep Reinforcement Learning. *IEEE ITSC*, 2148–2155.
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529–533.
- HighwayEnv documentation: <https://highway-env.farama.org/> (observations, actions, `highway-fast-v0`).
- Gymnasium, handling time limits: <https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/>
- Project scope: `../root_proposal.txt`; design contract: `DESIGN.md`; review of the original notebook: `VALIDATION.md`.
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbformat.validate(nb)
OUT.write_text(nbformat.writes(nb))
print(f"wrote {OUT} ({len(cells)} cells)")
