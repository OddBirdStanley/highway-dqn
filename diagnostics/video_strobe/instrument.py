"""Re-run one recorded video episode through the repo's own pipeline (hdqn.video.record_episode)
with read-only instrumentation, writing everything to an output directory.

Run from the repo root:
  python3 <viddiag>/instrument.py NAME POLICY DENSITY SCENARIO_SEED "TITLE" OUTDIR
    POLICY = dqn:<checkpoint path> | rule

Outputs in OUTDIR/NAME/:
  sim.csv.gz       one row per (sim frame, vehicle): the PRE-step state at frame s plus the command
                   applied over s -> s+1 and what the IDM saw (front vehicle in the current lane and,
                   during a lane change, in the target lane). The final post-episode state is
                   logged with frame = last step and empty command fields.
  captures.csv     one row per frame captured by FrameCapture: env.steps at capture, banner fields,
                   camera origin, ego position.
  capture_pos.npz  positions of every vehicle at each capture (for image-vs-state checks).
  raw.npz          the captured images (no banner) and the bannered frames exactly as written.
  rerun.mp4        the MP4 written by record_episode for this re-run.
  row.json         run_episode's metrics row.
Instrumentation only reads state (and calls the pure Road.neighbour_vehicles); it never writes it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from hdqn import envs, video  # noqa: E402  (envs sets SDL dummy driver first)
from highway_env.road.road import Road  # noqa: E402
from highway_env.vehicle.behavior import IDMVehicle  # noqa: E402

name, pol_spec, density, seed, title, outdir = sys.argv[1:7]
seed = int(seed)
out = Path(outdir) / name
out.mkdir(parents=True, exist_ok=True)

STATE = {"base": None, "ids": {}, "rows": [], "caps": [], "cap_pos": [], "cap_obj": None}


def vid(v):
    ids = STATE["ids"]
    if id(v) not in ids:
        ids[id(v)] = len(ids)
    return ids[id(v)]


def idm_acc(v, front):
    """IDMVehicle.acceleration(v, front) without side effects."""
    return float(IDMVehicle.acceleration(v, ego_vehicle=v, front_vehicle=front))


def snapshot(frame, with_cmd):
    base = STATE["base"]
    road = base.road
    for v in road.vehicles:
        i = vid(v)
        row = {"frame": frame, "vid": i, "ego": int(v is base.vehicle),
               "x": float(v.position[0]), "y": float(v.position[1]),
               "heading": float(v.heading), "speed": float(v.speed),
               "lane": int(v.lane_index[2]),
               "target_lane": int(getattr(v, "target_lane_index", v.lane_index)[2]),
               "target_speed": float(getattr(v, "target_speed", np.nan)),
               "crashed": int(v.crashed), "check_collisions": int(v.check_collisions)}
        if with_cmd:
            row["acc_cmd"] = float(v.action.get("acceleration", np.nan)) if isinstance(v.action, dict) else np.nan
            row["steer_cmd"] = float(v.action.get("steering", np.nan)) if isinstance(v.action, dict) else np.nan
            if v is not base.vehicle and isinstance(v, IDMVehicle):
                f, r = road.neighbour_vehicles(v, v.lane_index)
                row["front_vid"] = vid(f) if f is not None else -1
                row["front_gap"] = float(v.lane_distance_to(f)) if f is not None else np.nan
                row["front_speed"] = float(f.speed) if f is not None else np.nan
                row["acc_idm_cur"] = idm_acc(v, f)
                if v.lane_index != v.target_lane_index:
                    f2, _ = road.neighbour_vehicles(v, v.target_lane_index)
                    row["tfront_vid"] = vid(f2) if f2 is not None else -1
                    row["tfront_gap"] = float(v.lane_distance_to(f2)) if f2 is not None else np.nan
                    row["acc_idm_tgt"] = idm_acc(v, f2)
        STATE["rows"].append(row)


_orig_step = Road.step


def logged_step(self, dt):
    base = STATE["base"]
    if base is not None and self is base.road:
        snapshot(base.steps, with_cmd=True)
    return _orig_step(self, dt)


Road.step = logged_step


class LoggedCapture(video.FrameCapture):
    def __init__(self, base):
        super().__init__(base)
        STATE["base"] = base
        STATE["cap_obj"] = self

    def _capture_frame(self):
        super()._capture_frame()
        b = self.base
        vw = b.viewer
        STATE["caps"].append({"idx": len(self.frames) - 1, "steps": int(b.steps), "t_label": self.frames[-1][1],
                              "speed_label": self.frames[-1][2], "crashed_label": int(self.frames[-1][3]),
                              "action_label": self.frames[-1][4] or "-",
                              "ego_x": float(b.vehicle.position[0]), "ego_y": float(b.vehicle.position[1]),
                              "ego_speed": float(b.vehicle.speed),
                              "origin_x": float(vw.sim_surface.origin[0]), "origin_y": float(vw.sim_surface.origin[1]),
                              "scaling": float(vw.sim_surface.scaling), "viewer_enabled": int(vw.enabled),
                              "time": float(b.time)})
        STATE["cap_pos"].append(np.array([[vid(v), v.position[0], v.position[1], v.heading, v.crashed]
                                          for v in b.road.vehicles]))


video.FrameCapture = LoggedCapture

if pol_spec.startswith("dqn:"):
    from hdqn.dqn import load_policy
    policy = load_policy(pol_spec[4:])
elif pol_spec == "rule":
    from hdqn.policies import RuleBasedPolicy, RuleParams
    params = json.load(open("results/test/manifest.json"))["rule_params"]
    policy = RuleBasedPolicy(RuleParams(**params))
else:
    raise SystemExit(f"bad policy {pol_spec}")

# Wrap _Filming.act to record the policy's decisions with the env step count at decision time.
decisions = []
_orig_act = video._Filming.act


def logged_act(self, obs):
    a = _orig_act(self, obs)
    decisions.append({"steps": int(self.base.steps), "action": int(a), "label": envs.ACTIONS[a]})
    return a


video._Filming.act = logged_act

row = video.record_episode(policy, density, seed, out / "rerun.mp4", title=title)
# final post-episode state (frame = last env step)
base = STATE["base"]
snapshot(base.steps, with_cmd=False)

pd.DataFrame(STATE["rows"]).to_csv(out / "sim.csv.gz", index=False, compression="gzip")
pd.DataFrame(STATE["caps"]).to_csv(out / "captures.csv", index=False)
pd.DataFrame(decisions).to_csv(out / "decisions.csv", index=False)
np.savez_compressed(out / "capture_pos.npz", *STATE["cap_pos"])
cap = STATE["cap_obj"]
raw = np.stack([f[0] for f in cap.frames])
caption = getattr(video, "_caption", lambda img, t: img)   # caption strip added by the render fix
bannered = [caption(video._banner(img, title, t, act or "-", sp, cr), t) for img, t, sp, cr, act in cap.frames]
bannered.extend([bannered[-1]] * int(video.HOLD_S * base.config["simulation_frequency"]))
np.savez_compressed(out / "raw.npz", raw=raw, bannered=np.stack(bannered))
json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}, open(out / "row.json", "w"), indent=1)
print(name, "frames", len(cap.frames), "written", row["n_frames"], "collision", row["collision"],
      "distance", row["distance_m"], "crash_type", row["crash_type"])
