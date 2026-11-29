"""World-only sweep (no rendering) over test scenarios, to see how general the per-video findings are.
python3 sweep.py POLICY DENSITY N OUT.csv     (POLICY = dqn:<ckpt> | rule; run from the repo root)
Per episode: min NPC speed, NPC-NPC body overlaps (|dx|<5 m and |dy|<2 m) and how many were inside
the camera window, NPC hard-braking (<-3 m/s^2) samples before / after t = 2 s, ego crash."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from hdqn import envs, evaluate  # noqa: E402
from highway_env.road.road import Road  # noqa: E402

pol_spec, density, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if pol_spec.startswith("dqn:"):
    from hdqn.dqn import load_policy
    policy = load_policy(pol_spec[4:])
else:
    from hdqn.policies import RuleBasedPolicy, RuleParams
    policy = RuleBasedPolicy(RuleParams(**json.load(open("results/test/manifest.json"))["rule_params"]))

LOG = {"base": None, "frames": []}
_orig = Road.step


def step(self, dt):
    b = LOG["base"]
    if b is not None and self is b.road:
        LOG["frames"].append(np.array([[v.position[0], v.position[1], v.speed, v is b.vehicle]
                                       for v in self.vehicles]))
    return _orig(self, dt)


Road.step = step
env = envs.make_env(density)
rows = []
for seed in envs.seeds("test", n):
    LOG["frames"] = []
    LOG["base"] = env.unwrapped
    row, _ = evaluate.run_episode(env, policy, seed)
    b = env.unwrapped
    LOG["frames"].append(np.array([[v.position[0], v.position[1], v.speed, v is b.vehicle] for v in b.road.vehicles]))
    F = np.stack(LOG["frames"])                # (frames, vehicles, 4); vehicle 0 is the ego
    X, Y, V = F[:, 1:, 0], F[:, 1:, 1], F[:, 1:, 2]
    ex, ey = F[:, 0, 0], F[:, 0, 1]
    acc = np.diff(V, axis=0) / 0.2
    t = np.arange(acc.shape[0]) * 0.2
    dx = np.abs(X[:, :, None] - X[:, None, :])
    dy = np.abs(Y[:, :, None] - Y[:, None, :])
    iu = np.triu_indices(X.shape[1], 1)
    ov = (dx < 5) & (dy < 2)
    ovp = ov[:, iu[0], iu[1]]
    inwin = ((X - ex[:, None] > -33) & (X - ex[:, None] < 76) & (np.abs(Y - ey[:, None]) < 14))
    ov_vis = ovp & (inwin[:, iu[0]] | inwin[:, iu[1]])
    rows.append({"seed": seed, "density": density, "policy": pol_spec, "collision": row["collision"],
                 "frames": F.shape[0], "min_npc_speed": float(V.min()), "neg_speed_samples": int((V < 0).sum()),
                 "overlap_samples": int(ovp.sum()), "overlap_pairs": int(ovp.any(0).sum()),
                 "overlap_samples_in_window": int(ov_vis.sum()),
                 "hard_brake_samples_t_lt_2": int((acc[t < 2] < -3).sum()),
                 "hard_brake_samples_t_ge_2": int((acc[t >= 2] < -3).sum()),
                 "hard_brake_npcs_t_lt_2": int((acc[t < 2] < -3).any(0).sum())})
env.close()
pd.DataFrame(rows).to_csv(out, index=False)
d = pd.DataFrame(rows)
print(pol_spec, density, "episodes", len(d), "min npc speed", round(d.min_npc_speed.min(), 2),
      "neg samples", d.neg_speed_samples.sum(), "episodes w/ overlap", int((d.overlap_samples > 0).sum()),
      "overlap samples", d.overlap_samples.sum(), "in window", d.overlap_samples_in_window.sum(),
      "hard-brake samples t<2", d.hard_brake_samples_t_lt_2.sum(), "t>=2", d.hard_brake_samples_t_ge_2.sum(),
      "mean NPCs hard-braking in first 2 s", round(d.hard_brake_npcs_t_lt_2.mean(), 2))
