"""Compare an original MP4 with the instrumented re-run.
python3 compare.py ORIG.mp4 RUNDIR
Prints frame counts, per-frame mean abs diff (orig decoded vs re-run decoded, orig decoded vs
bannered raw frame), and whether each decoded original frame's best match among the raw
bannered frames is its own index (detects reordering / duplication / skips)."""
import sys
import imageio.v2 as iio
import numpy as np

orig = np.stack([f for f in iio.get_reader(sys.argv[1])]).astype(np.int16)
run = sys.argv[2]
rerun = np.stack([f for f in iio.get_reader(f"{run}/rerun.mp4")]).astype(np.int16)
z = np.load(f"{run}/raw.npz")
ban = z["bannered"].astype(np.int16)
print("frames: orig", len(orig), "rerun", len(rerun), "bannered raw", len(ban))
n = min(len(orig), len(rerun), len(ban))
d_rr = np.abs(orig[:n] - rerun[:n]).mean(axis=(1, 2, 3))
d_raw = np.abs(orig[:n] - ban[:n]).mean(axis=(1, 2, 3))
print(f"orig vs rerun decoded: max per-frame MAE {d_rr.max():.4f}, identical frames {(d_rr == 0).sum()}/{n}")
print(f"orig decoded vs bannered raw: mean MAE {d_raw.mean():.3f}, max {d_raw.max():.3f}")
# best match among raw frames (exclude the hold copies at the end: they are identical to the last frame)
nraw = len(z["raw"])
bad = []
for i in range(n):
    d = np.abs(ban[:nraw] - orig[i]).mean(axis=(1, 2, 3))
    j = int(d.argmin())
    exp = min(i, nraw - 1)
    if j != exp:
        bad.append((i, j, float(d[exp]), float(d[j])))
print("frames whose best raw match is not their own index:", len(bad), bad[:10])
# consecutive-frame difference in the original (duplicate frames would show 0 before the hold)
cons = np.abs(np.diff(orig, axis=0)).mean(axis=(1, 2, 3))
print("orig consecutive-frame MAE: min over pre-hold frames", f"{cons[:nraw-1].min():.3f}",
      "zero-diff pre-hold pairs", int((cons[:nraw-1] < 0.05).sum()), "| hold pairs", np.round(cons[nraw-1:], 3).tolist())
