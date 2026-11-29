"""Pick concrete footage examples from screen_motion.csv / hard_decel_bursts.csv.
python3 examples.py VIDDIAG_DIR"""
import sys
from pathlib import Path
import pandas as pd
D = Path(sys.argv[1])
names = [l.split("\t")[0] for l in open(D / "videos.tsv")]
allb = []
for n in names:
    run = D / "runs" / n
    vis = pd.read_csv(run / "screen_motion.csv")
    sim = pd.read_csv(run / "sim.csv.gz")
    ego = sim[sim.ego == 1].set_index("frame")
    # longest run of consecutive frames moving left on screen, per vehicle
    vis = vis.sort_values(["vid", "frame"])
    vis["left"] = vis.screen_px_per_frame < -0.5
    best = None
    for vid, g in vis.groupby("vid"):
        g = g[g.left]
        if g.empty:
            continue
        grp = (g.frame.diff() != 1).cumsum()
        for _, h in g.groupby(grp):
            if best is None or len(h) > len(best):
                best = h
    if best is not None:
        b = best
        print(f"{n}: vid {int(b.vid.iloc[0])} moves left on screen for {len(b)} frames, sim t {b.t.iloc[0]:.1f}-{b.t.iloc[-1]+0.2:.1f} s"
              f" (video {b.video_t.iloc[0]:.1f}-{b.video_t.iloc[-1]+0.1:.1f} s, frames #{int(b.frame.iloc[0])}-#{int(b.frame.iloc[-1])+1});"
              f" npc speed {b.npc_speed.min():.1f}-{b.npc_speed.max():.1f} m/s, ego {b.ego_speed.min():.1f}-{b.ego_speed.max():.1f} m/s,"
              f" screen {b.screen_px_per_frame.mean():.1f} px/frame, vs stripes {b.road_rel_m_per_frame.mean()/0.2:+.1f} m/s")
    # ego acceleration episodes (FASTER) and the on-screen effect
    acc = ego.speed.diff().shift(-1) / 0.2
    up = acc[acc > 3]
    if len(up):
        grp = (pd.Series(up.index, index=up.index).diff() != 1).cumsum()
        spans = [(int(g.index[0]), int(g.index[-1])) for _, g in up.groupby(grp)]
        print(f"   ego accel>3 m/s^2 spans (frames): {spans[:8]}")
    b = pd.read_csv(run / "hard_decel_bursts.csv")
    b["run"] = n
    allb.append(b)
B = pd.concat(allb, ignore_index=True)

def cat(r):
    c = r.cause
    if c.startswith("crashed"):
        return "crash partner (a=-v)"
    if r.t0 == 0 and "leader=npc" in c and "cut in" not in c:
        return "spawn transient (from t=0)"
    if "leader=ego" in c:
        return "ego ahead (ego lane change)"
    if "cut in" in c:
        return "npc cut-in"
    if "leaving" in c or "adjacent" in c:
        return "leader leaving lane / adjacent-lane margin"
    if "own lane change" in c:
        return "own lane change"
    return "closing on slower npc"
B["category"] = B.apply(cat, axis=1)
B.to_csv(D / "hard_decel_bursts_all.csv", index=False)
print()
print(B.groupby("category").agg(bursts=("vid", "size"), visible=("visible", "sum"),
      visible_leader_offscreen=("leader_visible", lambda s: int(((~s) & B.loc[s.index, "visible"]).sum())),
      min_acc=("min_acc", "min"), mean_dur_s=("t1", lambda s: float((s - B.loc[s.index, "t0"] + 0.2).mean()))).to_string())
print()
print(B[B.category != "spawn transient (from t=0)"][["run", "vid", "t0", "t1", "video_t0", "min_acc", "v_start", "visible", "leader_visible", "leader", "gap0", "category"]].to_string(index=False))
