"""Extra failure-mode videos chosen from results/test/episodes.csv. Run: python3 -m tools.extra_videos"""
from pathlib import Path

import pandas as pd

from hdqn import dqn, video

ep = pd.read_csv("results/test/episodes.csv", float_precision="round_trip")
out = Path("results/videos")
cases = [
    ("weaving", ep.query("experiment=='main' and train_seed==0 and density=='light'")
        .sort_values(["lane_changes", "episode"], ascending=[False, True]).iloc[0]),
    ("aggressive", ep.query("experiment=='pen0' and train_seed==0 and density=='moderate' and collision==1")
        .sort_values("episode").iloc[0]),
    ("failure", ep.query("experiment=='main' and train_seed==2 and density=='moderate' and collision==1")
        .sort_values("episode").iloc[0]),
]
rows = []
for kind, r in cases:
    exp, seed, dens, sc = r["experiment"], int(r["train_seed"]), r["density"], int(r["scenario_seed"])
    pol = dqn.load_policy(f"runs/{exp}/seed{seed}/best.pt")
    path = out / f"test_dqn_{exp}_seed{seed}_{dens}_{kind}_{sc}.mp4"
    got = video.record_episode(pol, dens, sc, path, title=f"DQN {exp} seed {seed} | {dens} | {kind}")
    logged_ct = "" if pd.isna(r["crash_type"]) else r["crash_type"]
    match = (got["collision"] == r["collision"] and abs(got["distance_m"] - r["distance_m"]) < 1e-6
             and got["lane_changes"] == r["lane_changes"] and got["crash_type"] == logged_ct)
    rows.append({"kind": kind, "experiment": exp, "train_seed": seed, "density": dens,
                 "scenario_seed": sc, "collision": got["collision"], "distance_m": got["distance_m"],
                 "lane_changes": got["lane_changes"], "crash_type": got["crash_type"],
                 "file": path.name, "match": match})
    print(rows[-1])
pd.DataFrame(rows).to_csv(out / "extra_index.csv", index=False)
