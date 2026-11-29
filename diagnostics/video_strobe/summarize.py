"""Table over all runs: python3 summarize.py VIDDIAG_DIR"""
import json, sys, re
from pathlib import Path
import pandas as pd
D = Path(sys.argv[1])
rows = []
for line in open(D / "videos.tsv"):
    name = line.split("\t")[0]
    r = json.load(open(D / "runs" / name / "analysis.json"))
    cmp = open(D / "runs" / name / "compare_out.txt").read()
    log = open(D / f"runs_{name}.log").read().strip().splitlines()[-1]
    p, f, s, h, o = r["pipeline"], r["framing"], r["stripes"], r["hard_decel"], r["npc_overlaps"]
    fr = re.search(r"frames: orig (\d+) rerun (\d+)", cmp)
    rows.append({
        "run": name, "orig_frames": int(fr.group(1)), "rerun_frames": int(fr.group(2)),
        "decoded_identical": "identical frames %s/%s" % (fr.group(2), fr.group(2)) in cmp,
        "reorder": int(re.search(r"not their own index: (\d+)", cmp).group(1)),
        "dist": round(r["distance_m"], 4), "coll": r["collision"],
        "caps": p["captures"], "consec": p["steps_strictly_consecutive"],
        "lbl_err": p["action_label_mismatch"] + p["crashed_label_mismatch"] + (p["speed_label_max_abs_err"] > 0) + (not p["t_label_eq_steps_over_5"]),
        "img_med_px(-1/0/+1)": "/".join(f"{p['image_match_median_px_after_bias'][k]:.2f}" for k in ("-1", "0", "1")),
        "ego_v": round(s["ego_speed_mean"], 1),
        "stripe_fwd_frames": f"{s['frames_stripes_move_forward_(ego_looks_reversing)']}/{s['frames_total']}",
        "stripe_mae_px": round(s["stripe_measured_vs_aliased_pred_mae_px"], 3),
        "npc_vis_frames": f["visible_npc_frames"],
        "left_on_screen": round(f.get("frac_moving_left_on_screen", float("nan")), 2),
        "back_vs_stripes": round(f.get("frac_backward_vs_stripes", float("nan")), 2),
        "min_v": round(r["negative_speed"]["min_speed_any_vehicle"], 1),
        "jumps": len(r["position_jumps"]),
        "hd_bursts": h.get("bursts", 0), "hd_t0": h.get("bursts_starting_t0", 0), "hd_after2s": h.get("bursts_after_t2", 0),
        "hd_vis": h.get("bursts_visible", 0), "hd_vis_leader_off": h.get("bursts_visible_leader_offscreen", 0),
        "rel_decel_frames": f.get("onscreen_rel_decel_lt_-3_frames", 0), "rel_decel_ego_only": f.get("of_which_only_ego_accelerating", 0),
        "overlap_pairs": o.get("overlap_pairs", 0), "overlap_vis": o.get("overlap_pairs_visible", 0),
    })
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(df.to_string(index=False))
df.to_csv(D / "summary_all.csv", index=False)
