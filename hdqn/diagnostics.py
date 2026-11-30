"""Decision-time crash diagnostics, separate from the published evaluation outputs.

Run: python -m hdqn.diagnostics --episodes 100
Simulator truth is recorded for diagnosis only; the policy still receives the same
25-value observation and chooses its action before the diagnostic callback runs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import dqn, envs, evaluate


def following_metrics(ego_speed, gap, closing_speed):
    """Bumper gap in m, longitudinal closing speed in m/s; TTC assumes constant speeds."""
    headway = gap / ego_speed if ego_speed > 0 else math.inf
    ttc = max(gap, 0.0) / closing_speed if closing_speed > 0 else math.inf
    return headway, ttc


def observed_slots(obs, base):
    """Match actual vehicles to the normalized slots the policy received.

    Compare in normalized space, including clipping, using the pinned FlatKinematics
    feature layout. Reject normalization changes instead of silently mismatching slots.
    """
    observation = base.observation_type
    ranges = observation.features_range
    expected = {"x": [-envs.X_RANGE, envs.X_RANGE],
                "y": [-envs.Y_RANGE, envs.Y_RANGE],
                "vx": [-envs.V_RANGE, envs.V_RANGE],
                "vy": [-envs.V_RANGE, envs.V_RANGE]}
    if any(not np.allclose(ranges[k], v) for k, v in expected.items()):
        raise ValueError("diagnostics require the pinned Kinematics normalization ranges")
    rows = np.asarray(obs).reshape(envs.N_SLOTS, len(envs.FEATURES))
    ego, slots = base.vehicle, {}
    scale = np.array([envs.X_RANGE, envs.Y_RANGE, envs.V_RANGE, envs.V_RANGE])
    for index, vehicle in enumerate(base.road.vehicles):
        if vehicle is ego:
            continue
        relative = np.concatenate((vehicle.position - ego.position,
                                   vehicle.velocity - ego.velocity))
        normalized = np.clip(relative / scale, -1.0, 1.0)
        matches = [slot for slot in range(1, envs.N_SLOTS)
                   if rows[slot, 0] > 0.5 and np.allclose(
                       rows[slot, 1:], normalized, rtol=0, atol=2e-6)]
        if matches:
            slots[index] = matches[0]
    return slots


class DecisionTrace:
    def __init__(self, policy):
        self.policy = policy
        self.rows = []
        self.snapshots = []
        self.partner_index = None

    def on_decision(self, obs, action, base):
        ego = base.vehicle
        vehicles = base.road.vehicles
        slots = observed_slots(obs, base)
        leader, _ = base.road.neighbour_vehicles(ego, ego.lane_index)
        leader_index = next((i for i, v in enumerate(vehicles) if v is leader), None)
        gap = closing = headway = ttc = math.nan
        if leader is not None:
            gap = float(leader.position[0] - ego.position[0] - (ego.LENGTH + leader.LENGTH) / 2)
            closing = float(ego.velocity[0] - leader.velocity[0])
            headway, ttc = following_metrics(float(ego.velocity[0]), gap, closing)
        targets = np.asarray(ego.target_speeds)
        q = self.policy.q_values(obs).detach().cpu().numpy()
        row = {"decision_t_s": len(self.rows) / base.config["policy_frequency"],
               "action": action, "action_name": envs.ACTIONS[action],
               "speed_before_mps": float(ego.speed), "lane_before": int(ego.lane_index[2]),
               "target_lane_before": int(ego.target_lane_index[2]),
               "target_speed_before_mps": float(ego.target_speed),
               "min_target_speed_mps": float(targets.min()),
               "at_min_target": bool(np.isclose(ego.target_speed, targets.min())),
               "leader_index": leader_index, "leader_gap_m": gap,
               "leader_closing_mps": closing, "leader_headway_s": headway, "leader_ttc_s": ttc,
               "leader_observed": None if leader is None else leader_index in slots,
               "leader_slot": slots.get(leader_index),
               "visible_vehicle_indices": json.dumps(sorted(slots)),
               "q_slowing_disadvantage": float(q.max() - q[4]),
               **{f"q_{i}": float(value) for i, value in enumerate(q)},
               **{f"obs_{i}": float(value) for i, value in enumerate(obs)}}
        # Retain only the geometry needed to inspect the eventual collision partner.
        snapshot = {i: (float(v.position[0] - ego.position[0] - (v.LENGTH + ego.LENGTH) / 2),
                        float(ego.velocity[0] - v.velocity[0]), i in slots)
                    for i, v in enumerate(vehicles) if v is not ego}
        self.rows.append(row)
        self.snapshots.append(snapshot)

    def on_crash(self, base):
        partner = evaluate.crash_partner(base)
        self.partner_index = next((i for i, v in enumerate(base.road.vehicles) if v is partner), None)

    def finish(self, metrics, post_steps):
        for before, snapshot, after in zip(self.rows, self.snapshots, post_steps):
            gap, closing, visible = snapshot.get(self.partner_index, (math.nan, math.nan, None))
            before.update({"scenario_seed": metrics["scenario_seed"],
                           "crash_type": metrics["crash_type"],
                           "episode_collision": metrics["collision"],
                           "seconds_to_episode_end": metrics["duration_s"] - before["decision_t_s"],
                           "partner_index": self.partner_index,
                           "partner_observed": visible, "partner_longitudinal_gap_m": gap,
                           "partner_closing_mps": closing,
                           "target_speed_after_mps": after["target_speed_after_mps"],
                           "reward": after["reward"], "crashed_after": after["crashed"],
                           "speed_after_mps": after["speed"]})
        return pd.DataFrame(self.rows)


def trace_episode(env, policy, seed):
    trace = DecisionTrace(policy)
    targets_after = []
    original_step = env.step

    def step(action):
        result = original_step(action)
        targets_after.append(float(env.unwrapped.vehicle.target_speed))
        return result

    # Patch the outer wrapper only for this rollout, and restore even on failure.
    had_step = "step" in vars(env)
    prior_step = vars(env).get("step")
    env.step = step
    try:
        metrics, post = evaluate.run_episode(env, policy, seed, log_steps=True,
                                             on_decision=trace.on_decision, on_crash=trace.on_crash)
    finally:
        if had_step:
            env.step = prior_step
        else:
            del env.step
        env.unwrapped.road.__dict__.pop("step", None)
    for row, target in zip(post, targets_after):
        row["target_speed_after_mps"] = target
    return metrics, trace.finish(metrics, post)


def summarize_traces(episodes, steps):
    """Episode-level flags, not causal classifications or independent samples per step."""
    rows = []
    for _, episode in episodes.iterrows():
        trace = steps[(steps["train_seed"] == episode["train_seed"])
                      & (steps["scenario_seed"] == episode["scenario_seed"])]
        last = trace.iloc[-1]
        # Three seconds is a diagnostic threshold, not a proven safety boundary.
        danger = trace[trace["leader_ttc_s"] < 3.0]
        rows.append({**episode.to_dict(),
                     "last_action": last["action_name"],
                     "last_leader_ttc_s": last["leader_ttc_s"],
                     "last_target_before_mps": last["target_speed_before_mps"],
                     "last_target_after_mps": last["target_speed_after_mps"],
                     "last_at_min_target": last["at_min_target"],
                     "last_partner_observed": last["partner_observed"],
                     "last_q_slowing_disadvantage": last["q_slowing_disadvantage"],
                     "decisions_ttc_under_3s": len(danger),
                     "danger_decisions_not_slower": int((danger["action"] != 4).sum()),
                     "danger_decisions_at_min_target": int(danger["at_min_target"].sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--experiment", choices=["main", "pen0", "pen3", "pen10"], default="main")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--density", choices=list(envs.DENSITIES), default="dense")
    parser.add_argument("--out", type=Path, default=Path("results/diagnostics/dense_main"))
    args = parser.parse_args(argv)
    if args.episodes <= 0 or len(set(args.train_seeds)) != len(args.train_seeds):
        parser.error("episodes must be positive and train-seeds must be unique")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output directory is not empty; choose a new --out")
    torch.set_num_threads(1)
    seeds = envs.seeds("development", args.episodes)
    episodes, traces, checkpoints = [], [], {}
    for train_seed in args.train_seeds:
        path = args.runs_dir / args.experiment / f"seed{train_seed}" / "best.pt"
        policy = dqn.load_policy(path)
        # Loading a compatible network alone does not establish environment compatibility.
        saved = policy.checkpoint["env_config"]
        expected = envs.env_config()
        if {k: v for k, v in saved.items() if k != "collision_reward"} != {
                k: v for k, v in expected.items() if k != "collision_reward"}:
            parser.error(f"{path}: checkpoint environment differs from the pinned baseline")
        checkpoints[str(train_seed)] = {"path": str(path),
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        env = envs.make_env(args.density)
        try:
            for seed in seeds:
                metrics, trace = trace_episode(env, policy, seed)
                episodes.append(dict(metrics, train_seed=train_seed, density=args.density,
                                     experiment=args.experiment, split="development"))
                traces.append(trace.assign(train_seed=train_seed))
        finally:
            env.close()
        print(f"Traced {args.experiment} seed {train_seed}: {args.episodes} episodes", flush=True)
    episodes, steps = pd.DataFrame(episodes), pd.concat(traces, ignore_index=True)
    summary = summarize_traces(episodes, steps)
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate.write_csv_atomic(episodes, args.out / "episodes.csv")
    evaluate.write_csv_atomic(steps, args.out / "decisions.csv.gz", compression="gzip")
    evaluate.write_csv_atomic(summary, args.out / "failure_summary.csv")
    # One complete, deterministic example; no hand-picked action fragments.
    failures = summary[summary["crash_type"] == "rear_end"]
    if not failures.empty:
        example = failures.iloc[0]
        selected = steps[(steps["train_seed"] == example["train_seed"])
                         & (steps["scenario_seed"] == example["scenario_seed"])]
        evaluate.write_csv_atomic(selected, args.out / "example_rear_end.csv")
    manifest = {"split": "development", "scenario_seeds": seeds, "density": args.density,
                "experiment": args.experiment, "checkpoints": checkpoints,
                "versions": dqn.library_versions(), "environment": envs.env_config(args.density),
                "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                  for p in [__file__, envs.__file__, evaluate.__file__, dqn.__file__]},
                "definitions": {"timing": "before chosen action is applied; 1-second decision intervals",
                                "leader": "simulator leader in current lane; may differ from collision partner",
                                "ttc": "longitudinal bumper gap / positive closing speed; constant velocities",
                                "partner": "nearest crashed vehicle at first ego-collision frame",
                                "q_values": "learned action values, not collision probabilities",
                                "danger_threshold_s": 3.0}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.groupby("train_seed")["collision"].agg(["count", "mean"]).to_string())
    print(f"Wrote diagnostics to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
