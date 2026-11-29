"""Analyse one instrumented re-run (see instrument.py).
python3 analyze.py RUNDIR [ORIG.mp4]
Writes RUNDIR/analysis.json, RUNDIR/hard_decel.csv, RUNDIR/overlaps.csv, RUNDIR/screen_backward.csv
and prints a summary.
Defaults match the videos before the render fix; for videos recorded after it, set
STRIPE_P=18 DASH_ROWS=0.2,0.5 PLAYBACK_FPS=5 in the environment."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

run = Path(sys.argv[1])
orig_mp4 = sys.argv[2] if len(sys.argv) > 2 else None
DT = 0.2
SCALE = 5.5
W, H = 600, 150
STRIPE_P = float(os.environ.get("STRIPE_P", 4.33))   # m, LaneGraphics.STRIPE_SPACING (start-to-start period)
LEN, WID = 5.0, 2.0
PLAYBACK_FPS = float(os.environ.get("PLAYBACK_FPS", 10.0))   # MP4 fps (2 * simulation_frequency before the fix)
DASH_ROWS = [float(x) for x in os.environ.get("DASH_ROWS", "0.45,0.85").split(",")]  # white share of a dashed row

sim = pd.read_csv(run / "sim.csv.gz")
caps = pd.read_csv(run / "captures.csv", keep_default_na=False)
dec = pd.read_csv(run / "decisions.csv")
row = json.load(open(run / "row.json"))
nf = int(sim.frame.max()) + 1
nv = int(sim.vid.max()) + 1
ego_id = int(sim.loc[sim.ego == 1, "vid"].iloc[0])


def grid(col, fill=np.nan):
    a = np.full((nf, nv), fill, dtype=float)
    a[sim.frame.values, sim.vid.values] = sim[col].values
    return a


X, Y, V, HD = grid("x"), grid("y"), grid("speed"), grid("heading")
LANE, TLANE, CR = grid("lane"), grid("target_lane"), grid("crashed")
ACC = grid("acc_cmd")
pre = sim.set_index(["frame", "vid"])
npcs = [i for i in range(nv) if i != ego_id]
res = {"run": run.name, "sim_frames": nf, "vehicles": nv, "collision": row["collision"],
       "distance_m": row["distance_m"]}

# ---------------------------------------------------------------- A. capture pipeline integrity
st = caps.steps.values
A = {"captures": int(len(caps)), "sim_frames_incl_initial": nf,
     "steps_start": int(st[0]), "steps_end": int(st[-1]),
     "steps_strictly_consecutive": bool(np.all(np.diff(st) == 1)),
     "duplicate_steps": int(len(st) - len(set(st))),
     "t_label_eq_steps_over_5": bool(np.allclose(caps.t_label.values, st / 5.0)),
     "speed_label_max_abs_err": float(np.max(np.abs(caps.speed_label.values - V[st, ego_id]))),
     "crashed_label_mismatch": int(np.sum(caps.crashed_label.values != CR[st, ego_id])),
     "viewer_enabled_all": bool(caps.viewer_enabled.all())}
# action label: frame at steps s (> 0) belongs to decision ceil(s/5)-1 (the action that produced it)
exp_lab = ["-" if s == 0 else dec.label.iloc[int(math.ceil(s / 5)) - 1] for s in st]
A["action_label_mismatch"] = int(sum(a != b for a, b in zip(exp_lab, caps.action_label.values)))
A["decision_steps_ok"] = bool(np.all(dec.steps.values == np.arange(len(dec)) * 5))
ox = X[st, ego_id] - 0.3 * W / SCALE
oy = Y[st, ego_id] - 0.5 * H / SCALE
A["camera_origin_max_err_m"] = float(max(np.abs(caps.origin_x - ox).max(), np.abs(caps.origin_y - oy).max()))

# image vs state: detect blue (IDM) / red (crashed) bodies, match to expected positions at s-1, s, s+1
z = np.load(run / "raw.npz")
raw = z["raw"]
BLUE, RED = np.array([100, 200, 255]), np.array([255, 100, 100])


def detect(img):
    out = []
    for col in (BLUE, RED):
        m = np.all(img == col, axis=2)
        lab, n = ndimage.label(m)
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            if 150 <= len(xs) <= 400:          # one car body (~25x10 px); skip merged/clipped blobs
                out.append((xs.mean(), ys.mean()))
    return np.array(out)


def expected(s_state, s_cam):
    """Screen centres of all non-ego vehicles at state s_state seen by the camera of state s_cam
    (camera follows the ego, so use the ego at s_state for a self-consistent frame)."""
    oxs = X[s_state, ego_id] - 0.3 * W / SCALE
    oys = Y[s_state, ego_id] - 0.5 * H / SCALE
    return np.stack([(X[s_state, npcs] - oxs) * SCALE, (Y[s_state, npcs] - oys) * SCALE], 1)


vecs = {-1: [], 0: [], 1: []}
for ci, s in enumerate(st):
    det = detect(raw[ci])
    if len(det) == 0:
        continue
    for off in (-1, 0, 1):
        s2 = s + off
        if not (0 <= s2 < nf):
            continue
        e = expected(s2, s2)
        diff = det[:, None, :] - e[None, :, :]
        k = np.sqrt((diff ** 2).sum(-1)).argmin(1)
        vecs[off].extend(diff[np.arange(len(det)), k].tolist())
bias = np.median(np.array(vecs[0]), axis=0)        # constant drawing offset (centroid vs centre)
A["image_bias_px"] = bias.tolist()
errs = {k: np.sqrt(((np.array(v) - bias) ** 2).sum(1)) for k, v in vecs.items() if v}
A["image_match_median_px_after_bias"] = {str(k): float(np.median(v)) for k, v in errs.items()}
A["image_match_p95_px_after_bias"] = {str(k): float(np.percentile(v, 95)) for k, v in errs.items()}
A["image_match_frac_within_1.5px"] = {str(k): float(np.mean(v <= 1.5)) for k, v in errs.items()}
A["image_detections"] = len(vecs[0])
res["pipeline"] = A

# ---------------------------------------------------------------- B. playback
res["playback"] = {"mp4_fps": PLAYBACK_FPS, "sim_frame_period_s": DT,
                   "speedup_vs_real_time": PLAYBACK_FPS * DT,
                   "episode_sim_s": (nf - 1) * DT, "video_s": (len(z["bannered"])) / PLAYBACK_FPS}

# ---------------------------------------------------------------- C/D. framing, stripe aliasing
def wrapP(d):
    return (d + STRIPE_P / 2) % STRIPE_P - STRIPE_P / 2


def visible(s, i):
    px = (X[s, i] - (X[s, ego_id] - 0.3 * W / SCALE)) * SCALE
    py = (Y[s, i] - (Y[s, ego_id] - 0.5 * H / SCALE)) * SCALE
    return (-10 < px < W + 10) and (-5 < py < H + 5)


dxe = np.diff(X[:, ego_id])                          # true ego displacement per frame (m)
app = wrapP(dxe)                                     # what the world-fixed stripes convey (m)
D = {"ego_speed_mean": float(np.nanmean(V[:, ego_id])),
     "ego_disp_per_frame_m_mean": float(np.mean(dxe)),
     "apparent_ego_disp_per_frame_m_mean": float(np.mean(app)),
     "frames_stripes_move_forward_(ego_looks_reversing)": int(np.sum(app < 0)),
     "frames_stripes_nearly_static_(|app|<0.25m)": int(np.sum(np.abs(app) < 0.25)),
     "frames_total": int(len(app))}
# measured stripe phase from the frames (dashed rows)
Ppx = STRIPE_P * SCALE


def stripe_phase(img):
    white = np.all(img == 255, axis=2)
    frac = white.mean(1)
    rows = [r for r in range(H) if DASH_ROWS[0] < frac[r] < DASH_ROWS[1]]
    if not rows:
        return None
    xs = np.arange(W)
    zsum = 0
    for r in rows:
        zsum += np.sum(white[r] * np.exp(-2j * np.pi * xs / Ppx))
    return np.angle(zsum)


ph = [stripe_phase(f) for f in raw]
meas, pred = [], []
for ci in range(len(st) - 1):
    if ph[ci] is None or ph[ci + 1] is None:
        continue
    dph = (ph[ci + 1] - ph[ci] + np.pi) % (2 * np.pi) - np.pi
    meas.append(-dph / (2 * np.pi) * Ppx)           # screen shift of the stripe pattern (px, +right)
    s = st[ci]
    pred.append(-app[s] * SCALE)                    # aliased prediction (stripes move opposite to ego)
meas, pred = np.array(meas), np.array(pred)
true_shift = -dxe[st[:-1]] * SCALE
D["stripe_measured_vs_aliased_pred_mae_px"] = float(np.mean(np.abs(meas - pred))) if len(meas) else None
D["stripe_measured_vs_true_shift_mae_px"] = float(np.mean(np.abs(meas - true_shift[:len(meas)]))) if len(meas) else None
D["stripe_measured_sign_forward_frames"] = int(np.sum(meas > 0.3))
D["stripe_measured_frames"] = int(len(meas))
D["stripe_measured_shift_by_ego_target_speed"] = {}
for ts in (20, 25, 30):
    sel = [k for k in range(len(meas)) if abs(V[st[k], ego_id] - ts) < 0.5 and abs(V[st[k] + 1, ego_id] - ts) < 0.5]
    if sel:
        D["stripe_measured_shift_by_ego_target_speed"][str(ts)] = {
            "frames": len(sel), "measured_px_mean": float(np.mean(meas[sel])),
            "aliased_pred_px_mean": float(np.mean(pred[sel])), "true_px_mean": float(np.mean(true_shift[sel]))}

# per visible NPC-frame: screen motion vs world motion
recs = []
for s in range(nf - 1):
    for i in npcs:
        if not (visible(s, i) and visible(s + 1, i)):
            continue
        dxi = X[s + 1, i] - X[s, i]
        scr = (dxi - dxe[s]) * SCALE                # px per frame on screen (+ right = forward)
        road_rel = dxi - dxe[s] + app[s]            # motion relative to the (aliased) stripes, m/frame
        recs.append({"frame": s, "t": s * DT, "video_t": s / PLAYBACK_FPS, "vid": i,
                     "npc_speed": V[s, i], "ego_speed": V[s, ego_id], "screen_px_per_frame": scr,
                     "road_rel_m_per_frame": road_rel, "npc_acc": (V[s + 1, i] - V[s, i]) / DT,
                     "ego_acc": (V[s + 1, ego_id] - V[s, ego_id]) / DT})
vis = pd.DataFrame(recs)
C = {"visible_npc_frames": int(len(vis))}
if len(vis):
    C["npc_world_speed_min_visible"] = float(vis.npc_speed.min())
    C["frac_moving_left_on_screen"] = float((vis.screen_px_per_frame < -0.5).mean())
    C["frac_slower_than_ego"] = float((vis.npc_speed < vis.ego_speed).mean())
    C["frac_backward_vs_stripes"] = float((vis.road_rel_m_per_frame < -0.05).mean())
    C["frac_backward_vs_stripes_when_ego_at_20"] = float(
        (vis[(vis.ego_speed - 20).abs() < 0.5].road_rel_m_per_frame < -0.05).mean()) if ((vis.ego_speed - 20).abs() < 0.5).any() else None
    C["npc_speed_visible_quantiles"] = [float(q) for q in vis.npc_speed.quantile([0, .1, .5, .9, 1])]
    # on-screen deceleration: relative accel (npc - ego)
    vis["rel_acc"] = vis.npc_acc - vis.ego_acc
    hard_rel = vis[vis.rel_acc < -3]
    C["onscreen_rel_decel_lt_-3_frames"] = int(len(hard_rel))
    C["of_which_npc_itself_brakes_lt_-3"] = int((hard_rel.npc_acc < -3).sum())
    C["of_which_only_ego_accelerating"] = int(((hard_rel.npc_acc >= -3) & (hard_rel.ego_acc > 0)).sum())
    C["ego_acc_quantiles"] = [float(q) for q in np.quantile(np.diff(V[:, ego_id]) / DT, [0, .05, .5, .95, 1])]
    vis.to_csv(run / "screen_motion.csv", index=False)
res["framing"] = C
res["stripes"] = D

# ---------------------------------------------------------------- E. negative speeds
E = {"min_speed_any_vehicle": float(np.nanmin(V)), "min_speed_npc": float(np.nanmin(V[:, npcs])),
     "negative_speed_samples": int(np.sum(V < 0)),
     "min_npc_speed_vid_frame": [int(x) for x in np.unravel_index(np.nanargmin(V[:, npcs]), V[:, npcs].shape)]}
E["min_npc_speed_vid_frame"][1] = npcs[E["min_npc_speed_vid_frame"][1]]
res["negative_speed"] = E

# position jumps (impact transitions): |dx - v cos(h) dt| large
jumps = []
for s in range(nf - 1):
    for i in range(nv):
        exp_dx = V[s, i] * math.cos(HD[s, i]) * DT
        dxi = X[s + 1, i] - X[s, i]
        if abs(dxi - exp_dx) > 0.3:
            jumps.append({"frame": s, "vid": i, "dx": dxi, "expected": exp_dx, "crashed_after": CR[s + 1, i]})
res["position_jumps"] = jumps

# ---------------------------------------------------------------- F. hard decelerations of NPCs
ev = []
for i in npcs:
    for s in range(nf - 1):
        a = (V[s + 1, i] - V[s, i]) / DT
        if a >= -3:
            continue
        r = pre.loc[(s, i)]
        fv = int(r.front_vid) if not pd.isna(r.get("front_vid", np.nan)) else -1
        tfv = int(r.tfront_vid) if not pd.isna(r.get("tfront_vid", np.nan)) else None
        cause = []
        if CR[s, i]:
            cause.append("crashed(ego collision partner)")
        lc = LANE[s, i] != TLANE[s, i]
        binding_tgt = lc and not pd.isna(r.get("acc_idm_tgt", np.nan)) and r.acc_idm_tgt < r.acc_idm_cur
        leader = tfv if binding_tgt else fv
        gap = r.tfront_gap if binding_tgt else r.front_gap
        if binding_tgt:
            cause.append("own lane change: leader in target lane")
        if leader is not None and leader >= 0:
            who = "ego" if leader == ego_id else "npc"
            # leader recently entered this lane? (lane 1 s ago differed, or leader mid lane change)
            lane_now = TLANE[s, i] if binding_tgt else LANE[s, i]
            s_back = max(0, s - 5)
            entered = LANE[s_back, leader] != lane_now or TLANE[s, leader] != LANE[s, leader] or abs(HD[s, leader]) > 0.02
            leaving = TLANE[s, leader] != lane_now
            overlap = gap < LEN
            cause.append(f"leader={who}")
            if overlap:
                cause.append("bodies overlap (gap<5m)")
            if entered and not leaving:
                cause.append("leader cut in")
            if leaving and LANE[s, leader] == lane_now:
                cause.append("leader is leaving the lane")
            elif LANE[s, leader] != lane_now:
                cause.append("leader counted from adjacent lane (on_lane margin)")
            dv = V[s, i] - V[s, leader]
        else:
            dv = np.nan
        ev.append({"vid": i, "frame": s, "t": s * DT, "video_t": s / PLAYBACK_FPS, "acc": a,
                   "speed": V[s, i], "lane": LANE[s, i], "target_lane": TLANE[s, i],
                   "leader": leader, "gap_center_m": gap, "closing_speed": dv,
                   "visible": visible(s, i),
                   "leader_visible": bool(leader is not None and leader >= 0 and visible(s, leader)),
                   "cause": "; ".join(cause)})
evd = pd.DataFrame(ev)
F = {"hard_decel_samples": int(len(evd))}
if len(evd):
    evd = evd.sort_values(["vid", "frame"])
    evd["burst"] = (evd.groupby("vid").frame.diff() != 1).cumsum()
    bursts = evd.groupby("burst").agg(vid=("vid", "first"), t0=("t", "first"), t1=("t", "last"),
                                      video_t0=("video_t", "first"), min_acc=("acc", "min"),
                                      v_start=("speed", "first"), visible=("visible", "max"),
                                      leader_visible=("leader_visible", "first"),
                                      leader=("leader", "first"), gap0=("gap_center_m", "first"),
                                      cause=("cause", "first")).reset_index(drop=True)
    F["bursts"] = int(len(bursts))
    F["bursts_visible"] = int(bursts.visible.sum())
    F["bursts_visible_leader_offscreen"] = int((bursts.visible & ~bursts.leader_visible).sum())
    F["bursts_starting_t0"] = int((bursts.t0 == 0).sum())
    F["bursts_after_t2"] = int((bursts.t0 >= 2).sum())
    F["min_acc"] = float(evd.acc.min())
    F["cause_counts_bursts"] = bursts.cause.value_counts().to_dict()
    bursts.to_csv(run / "hard_decel_bursts.csv", index=False)
    evd.to_csv(run / "hard_decel.csv", index=False)
res["hard_decel"] = F

# ---------------------------------------------------------------- G. NPC-NPC overlaps
ov = []
for s in range(nf):
    for a_i, i in enumerate(npcs):
        for j in npcs[a_i + 1:]:
            if abs(X[s, i] - X[s, j]) < LEN and abs(Y[s, i] - Y[s, j]) < WID:
                ov.append({"frame": s, "t": s * DT, "video_t": s / PLAYBACK_FPS, "a": i, "b": j,
                           "dx": X[s, j] - X[s, i], "dy": Y[s, j] - Y[s, i],
                           "visible": visible(s, i) or visible(s, j)})
ovd = pd.DataFrame(ov)
G = {"overlap_samples": int(len(ovd))}
if len(ovd):
    G["overlap_pairs"] = int(ovd.groupby(["a", "b"]).ngroups)
    G["overlap_samples_visible"] = int(ovd.visible.sum())
    G["overlap_pairs_visible"] = int(ovd[ovd.visible].groupby(["a", "b"]).ngroups)
    ovd.to_csv(run / "overlaps.csv", index=False)
res["npc_overlaps"] = G

json.dump(res, open(run / "analysis.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
if len(evd):
    print(bursts.to_string())
