"""DQN: Q-network, replay buffer, target network, training loop (proposal role A).

Vanilla DQN (Mnih et al. 2015): epsilon-greedy exploration, uniform experience replay,
hard-copied target network, Huber loss on r + gamma * (1 - terminated) * max_a' Q_target(s', a').
Only `terminated` (crash) masks bootstrapping; a time-limit truncation bootstraps from the
final observation, which is stored before the environment is reset.
"""
import copy
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import envs

VALIDATION_COLUMNS = ("return", "collision", "distance_m", "avg_speed_mps", "completion")
LOSS_LOG_EVERY = 50  # updates averaged into one losses.csv row


@dataclass(frozen=True)
class DQNConfig:
    """All learning hyperparameters (starting values; the pilot tunes them)."""
    total_steps: int = 50_000          # env interactions
    learning_starts: int = 1_000       # env steps before the first update
    buffer_size: int = 50_000
    batch_size: int = 64
    lr: float = 5e-4
    gamma: float = 0.9
    train_freq: int = 1                # env steps between update rounds
    gradient_steps: int = 1            # updates per round
    target_update: int = 500           # env steps between hard target copies
    eps_start: float = 1.0
    eps_end: float = 0.05
    exploration_fraction: float = 0.3  # share of total_steps for the linear decay
    hidden: tuple = (128, 128)
    max_grad_norm: float = 10.0
    val_every: int = 2_500             # env steps between validations
    val_episodes: int = 30
    device: str = "cpu"

    def __post_init__(self):
        object.__setattr__(self, "hidden", tuple(int(h) for h in self.hidden))
        if not self.total_steps > 0 or not self.total_steps >= self.learning_starts >= self.batch_size:
            raise ValueError("need total_steps >= learning_starts >= batch_size, total_steps > 0")
        if min(self.train_freq, self.gradient_steps, self.target_update, self.val_every,
               self.val_episodes, self.buffer_size) < 1:
            raise ValueError("frequencies, counts and buffer_size must be >= 1")
        if not 0.0 <= self.gamma < 1.0 or not 0.0 < self.exploration_fraction <= 1.0:
            raise ValueError("need 0 <= gamma < 1 and 0 < exploration_fraction <= 1")


class QNetwork(nn.Module):
    """obs -> hidden ReLU layers -> one unbounded Q-value per action (no softmax)."""

    def __init__(self, obs_size=envs.OBS_SIZE, n_actions=envs.N_ACTIONS, hidden=(128, 128)):
        super().__init__()
        layers, width = [], obs_size
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, n_actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class ReplayBuffer:
    """Fixed-capacity numpy ring buffer of (obs, action, reward, next_obs, terminated)."""

    def __init__(self, capacity, obs_size, seed, device="cpu"):
        self.capacity, self.size, self.index = int(capacity), 0, 0
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((self.capacity, obs_size), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.index
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i], self.terminated[i] = action, reward, float(terminated)
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Uniform with replacement -> (obs, actions, rewards, next_obs, terminated) tensors."""
        idx = self.rng.integers(0, self.size, size=batch_size)
        return tuple(torch.from_numpy(a[idx]).to(self.device) for a in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.terminated))


class DQNPolicy:
    """Greedy policy over a QNetwork (exploration disabled)."""

    name = "dqn"

    def __init__(self, net, device="cpu", name=None):
        self.net, self.device = net, torch.device(device)
        if name is not None:
            self.name = name
        self.checkpoint = None

    def reset(self, seed=None):
        pass

    @torch.no_grad()
    def q_values(self, obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        return self.net(x.unsqueeze(0)).squeeze(0)

    def act(self, obs):
        return int(self.q_values(obs).argmax().item())


@torch.no_grad()
def bellman_targets(target_net, rewards, next_obs, terminated, gamma):
    return rewards + gamma * (1.0 - terminated) * target_net(next_obs).max(dim=1).values


def dqn_update(online, target_net, optimizer, batch, gamma, max_grad_norm):
    """One gradient step; returns detached (loss, mean predicted Q) tensors (no device sync)."""
    obs, actions, rewards, next_obs, terminated = batch
    predicted = online(obs).gather(1, actions[:, None]).squeeze(1)
    expected = bellman_targets(target_net, rewards, next_obs, terminated, gamma)
    loss = F.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), max_grad_norm)
    optimizer.step()
    return loss.detach(), predicted.detach().mean()


def epsilon_at(step, cfg):
    """Linear decay from eps_start (step 0) to eps_end (exploration_fraction * total_steps)."""
    fraction = min(step / max(1.0, cfg.exploration_fraction * cfg.total_steps), 1.0)
    return cfg.eps_start + fraction * (cfg.eps_end - cfg.eps_start)


def library_versions():
    out = {}
    for name in ("highway-env", "gymnasium", "torch", "numpy", "pandas"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "missing"
    out["python"] = sys.version.split()[0]
    return out


def _run_identity(cfg, seed, collision_reward):
    ident = {"dqn": asdict(cfg), "seed": int(seed), "collision_reward": float(collision_reward),
             "train_density": envs.TRAIN_DENSITY,
             "env": envs.env_config(envs.TRAIN_DENSITY, collision_reward)}
    return json.loads(json.dumps(ident))  # tuples -> lists, as read back from disk


def _atomic_write(path, write):
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def _write_json(path, obj):
    _atomic_write(path, lambda p: p.write_text(json.dumps(obj, indent=2) + "\n"))


def _write_csv(path, rows, columns):
    _atomic_write(path, lambda p: pd.DataFrame(rows, columns=columns).to_csv(p, index=False))


def _save_checkpoint(path, net, cfg, seed, collision_reward, step, validation):
    # Plain types and tensors only, so torch.load(weights_only=True) accepts it.
    ckpt = {"state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            "config": asdict(cfg), "seed": int(seed), "collision_reward": float(collision_reward),
            "step": int(step), "validation": {k: float(v) for k, v in validation.items()},
            "obs_size": envs.OBS_SIZE, "n_actions": envs.N_ACTIONS,
            "env_config": envs.env_config(envs.TRAIN_DENSITY, collision_reward),
            "versions": library_versions()}
    _atomic_write(path, lambda p: torch.save(ckpt, p))


def _prepare_out_dir(out_dir, identity):
    """Returns best.pt of an identical completed run, else None after readying out_dir."""
    if out_dir.exists() and any(out_dir.iterdir()):
        if (out_dir / "complete.json").exists():
            try:
                previous = json.loads((out_dir / "config.json").read_text())
            except (OSError, ValueError):
                previous = None
            if previous is not None and {k: previous.get(k) for k in identity} == identity:
                print(f"reusing completed run {out_dir}", flush=True)
                return out_dir / "best.pt"
            raise FileExistsError(f"{out_dir} holds a completed run with a different config")
        aside = Path(f"{out_dir}_interrupted_{time.time_ns()}")
        out_dir.rename(aside)
        print(f"moved incomplete run aside to {aside}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    return None


def train(cfg, seed, collision_reward, out_dir, validate_fn=None):
    """Train one DQN run into out_dir; returns the path to best.pt."""
    out_dir = Path(out_dir)
    identity = _run_identity(cfg, seed, collision_reward)
    reused = _prepare_out_dir(out_dir, identity)
    if reused is not None:
        return reused
    if validate_fn is None:
        from .evaluate import run_episodes as validate_fn
    _write_json(out_dir / "config.json", dict(identity, versions=library_versions()))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    # Separate streams: validation and updates never shift exploration or reset seeds.
    explore_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    reset_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    device = torch.device(cfg.device)
    replay = ReplayBuffer(cfg.buffer_size, envs.OBS_SIZE, np.random.SeedSequence([seed, 3]), device)

    online = QNetwork(envs.OBS_SIZE, envs.N_ACTIONS, cfg.hidden).to(device)
    target_net = copy.deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    greedy = DQNPolicy(online, device)
    val_seeds = envs.seeds("validation", cfg.val_episodes)

    episodes, losses, validations = [], [], []
    loss_sum = q_sum = torch.zeros((), device=device)
    window = updates = 0
    best_step, best_return = None, -math.inf
    val_time = 0.0
    env = envs.make_env(envs.TRAIN_DENSITY, collision_reward)
    started = time.perf_counter()
    try:
        obs, _ = env.reset(seed=int(reset_rng.integers(0, envs.TRAIN_SEED_HIGH)))
        ep_return, ep_len = 0.0, 0
        for step in range(1, cfg.total_steps + 1):
            epsilon = epsilon_at(step - 1, cfg)
            if explore_rng.random() < epsilon:
                action = int(explore_rng.integers(envs.N_ACTIONS))
            else:
                action = greedy.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            # Final observation stored before any reset; only a crash masks bootstrapping.
            replay.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            ep_return += float(reward)
            ep_len += 1

            if step >= cfg.learning_starts and step % cfg.train_freq == 0:
                for _ in range(cfg.gradient_steps):
                    loss, q_mean = dqn_update(online, target_net, optimizer,
                                              replay.sample(cfg.batch_size),
                                              cfg.gamma, cfg.max_grad_norm)
                    updates += 1
                    window += 1
                    loss_sum, q_sum = loss_sum + loss, q_sum + q_mean
                    if window == LOSS_LOG_EVERY:
                        losses.append({"step": step, "loss": loss_sum.item() / window,
                                       "q_mean": q_sum.item() / window, "epsilon": epsilon})
                        loss_sum = q_sum = torch.zeros((), device=device)
                        window = 0
            if step % cfg.target_update == 0:
                target_net.load_state_dict(online.state_dict())

            if terminated or truncated:
                episodes.append({"step": step, "episode": len(episodes), "return": ep_return,
                                 "length": ep_len,
                                 "collision": int(env.unwrapped.vehicle.crashed),
                                 "epsilon": epsilon})
                obs, _ = env.reset(seed=int(reset_rng.integers(0, envs.TRAIN_SEED_HIGH)))
                ep_return, ep_len = 0.0, 0

            if step % cfg.val_every == 0 or step == cfg.total_steps:
                t0 = time.perf_counter()
                online.eval()
                df = validate_fn(greedy, val_seeds, density=envs.TRAIN_DENSITY,
                                 collision_reward=collision_reward)
                online.train()
                val_time += time.perf_counter() - t0
                metrics = {c: float(df[c].mean()) for c in VALIDATION_COLUMNS}
                elapsed = time.perf_counter() - started
                validations.append({"step": step, **metrics, "elapsed_s": elapsed})
                # Highest mean validation return under the run's own reward; earliest on ties.
                if best_step is None or metrics["return"] > best_return:
                    best_step, best_return = step, metrics["return"]
                    _save_checkpoint(out_dir / "best.pt", online, cfg, seed, collision_reward,
                                     step, metrics)
                _save_checkpoint(out_dir / "last.pt", online, cfg, seed, collision_reward,
                                 step, metrics)
                _write_csv(out_dir / "train_episodes.csv", episodes,
                           ["step", "episode", "return", "length", "collision", "epsilon"])
                _write_csv(out_dir / "losses.csv", losses, ["step", "loss", "q_mean", "epsilon"])
                _write_csv(out_dir / "validation.csv", validations,
                           ["step", *VALIDATION_COLUMNS, "elapsed_s"])
                print(f"dqn seed={seed} cr={collision_reward:g} step={step}/{cfg.total_steps} "
                      f"eps={epsilon:.2f} val return={metrics['return']:.3f} "
                      f"coll={metrics['collision']:.2f} dist={metrics['distance_m']:.0f}m "
                      f"best@{best_step} {step / elapsed:.0f} steps/s elapsed={elapsed:.0f}s",
                      flush=True)
    finally:
        env.close()

    elapsed = time.perf_counter() - started
    _write_json(out_dir / "complete.json", {
        "steps": cfg.total_steps, "updates": updates, "episodes": len(episodes),
        "elapsed_s": elapsed, "val_elapsed_s": val_time,
        "steps_per_s": cfg.total_steps / elapsed,
        "best_step": best_step, "best_return": best_return, "versions": library_versions()})
    return out_dir / "best.pt"


def load_policy(path, device="cpu"):
    """best.pt / last.pt -> greedy DQNPolicy; the checkpoint dict is policy.checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    net = QNetwork(ckpt["obs_size"], ckpt["n_actions"], tuple(ckpt["config"]["hidden"]))
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    policy = DQNPolicy(net, device)
    policy.checkpoint = ckpt
    return policy
