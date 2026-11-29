# Video diagnosis: "cars drive backwards or slow down without reason"

Diagnosis of the 13 videos in `results/videos/` as recorded at commit 410d21e, before the render fix; the code was unmodified while it ran. Everything above "After the fix" describes those old videos (2× playback, 4.33 m dashes). The scripts are in this folder: `V=diagnostics/video_strobe`, run from the repository root.

Spot-checked against the installed highway-env 1.12.1 source: `LaneGraphics.STRIPE_SPACING = 4.33`, spawn spacing `12 + speed`, IDM `DISTANCE_WANTED = 10`, `TIME_WANTED = 1.5`, `ACC_MAX = 6`, `MIN_SPEED = -40`. The kymograph `frames/kymo_mod_success_0_75.png` shows the stripes drifting forward.

## Causes

| # | Cause | Kind | Symptom | Confidence |
|---|---|---|---|---|
| 1 | Lane stripes repeat every 4.33 m and frames are 0.2 s apart. At 20 m/s the ego moves 4.0 m per frame, so the stripes appear to move forward 0.33 m per frame, and every car looks 21.65 m/s slower than it is. | perception (sampling) | backwards | high (pixels) |
| 2 | The camera follows the ego and most other cars are slower: 74% of visible other-car frames move left on screen. | perception (framing) | backwards | high (fact) |
| 3 | Start-of-episode braking: cars in the same lane spawn 16–40 m apart, but the traffic model (IDM) wants about 44 m. They brake at −6 m/s² from t=0 for up to 2.8 s, often for a leader that is off-screen. | simulator behaviour | slow down (first ~1.5 s of video) | high |
| 4 | Ego accelerations (up to +9.4 m/s²) look like other cars braking. | perception | slow down (mid-episode) | high (fact) |
| 5 | Playback at 2× real time (5 Hz frames written at 10 fps), so accelerations look 4× stronger per second of video. | perception | amplifies 3 and 4 | high (fact) |
| 6 | Real braking: traffic reacting to ego cut-ins (7 bursts, down to −6 m/s²) and crash partners stopping with a = −v (5, down to −20 m/s²). | simulator behaviour | isolated slow-downs | high |

## Commands

```
# from the repository root, V=diagnostics/video_strobe
cut -f1 $V/videos.tsv | xargs -P 4 -n 1 $V/run_one.sh   # instrument.py + compare.py + analyze.py
python3 $V/summarize.py $V      # summary_all.csv
python3 $V/examples.py $V       # examples + hard_decel_bursts_all.csv
python3 $V/kymo.py results/videos/<v>.mp4 $V/frames/<out>.png FIRST LAST ROWSCALE
python3 $V/sheet.py results/videos/<v>.mp4 FIRST COUNT $V/frames/<out>.png [STEP]
python3 $V/sweep.py <dqn:runs/main/seed0/best.pt|rule> <light|moderate|dense> 100 $V/sweep/<out>.csv
```

- `instrument.py`:
  - Hooks `Road.step` read-only and logs, at every simulation frame, each vehicle's state before the step and its IDM inputs.
  - Subclasses `FrameCapture` to log, for each captured frame, the step, the camera origin, the banner fields and the vehicle positions.
  - Logs every decision.
- Outputs: per video in `$V/runs/<name>/` (plus `$V/runs_<name>.log`), images in `$V/frames/`, the 600-episode sweep in `$V/sweep/`. `runs/` and `sweep/` are large and not committed; the commands regenerate them. `run_one.sh` writes to `$OUT/runs` when `OUT` is set.
- Hard-coded assumptions (there are no absolute paths):
  - Run from the repository root. `instrument.py` and `sweep.py` import `hdqn` from `.` and read `results/test/manifest.json`; `run_one.sh` reads `results/videos/<file>.mp4`.
  - `analyze.py`: `SCALE = 5.5` px/m, frame `600 × 150`, `DT = 0.2` s. `STRIPE_P` (4.33 m), `PLAYBACK_FPS` (10) and `DASH_ROWS` (0.45,0.85, the white share of a dashed pixel row) can be overridden by environment variables of the same names.
  - `kymo.py`: banner band 22 px, rendered frame 150 px high (rows below are the caption strip after the fix); `DASH_ROWS` as above.
  - `sheet.py`: draws the frame index in a fixed box at x 540–600, y 130–150.
  - `compare.py`: assumes the frame layout that `instrument.py` rebuilds (banner, plus the caption strip once `hdqn.video` has one).
- Changes made when the scripts were copied here: the environment overrides above, `OUT` in `run_one.sh`, the 150-row crop in `kymo.py` and the caption strip in `instrument.py`. With the defaults they reproduce the diagnosis outputs exactly (checked byte for byte on `runs/mod_success/analysis.json` and `frames/kymo_mod_success_0_75.png`).
- Images in `frames/`: `mod_succ_0.png` (moderate success frames 0–11), `dense_success1_0_14.png`, `s2_mod_failure_crash.png` (`sheet.py`); `kymo_*.png` (`kymo.py`, row scale 4 for `kymo_mod_success_0_75*.png`); `kymo_mod_success_0_75_after.png` is from the re-recorded video.

## Reproduction

- All 13 videos were re-recorded. Frame counts match, and distances match `index.csv` / `extra_index.csv` exactly.
- The re-recorded MP4s decode to the same pixels as the originals (max per-frame MAE 0.0000).
- Original MP4 vs the uncompressed bannered frames: MAE 0.26–0.43, which is compression only. Every decoded frame's best match is the frame with its own index.

## A. Recording pipeline (all 13 videos)

- **Frame count:** frames = 5 × steps + 1, then 5 hold frames.
  - Simulation steps are strictly consecutive (0..N), with no duplicates or skips.
  - Before the hold, consecutive frames always differ.
- **Banner labels:**
  - The time label is `t` = steps / 5.
  - Speed label error is 0.0.
  - Crash flag and action labels have 0 mismatches. Frame 5k+j carries decision k.
- **Camera and drawing:**
  - The camera origin is the ego position − (32.7, 13.6) m (error 6e-14).
  - `viewer.enabled` is True at every capture.
  - Car bodies detected in the frames match the logged positions after a constant −2.2/−1.0 px drawing offset.
  - At the frame's own step: median error 0.24–0.63 px, with ≥97% within 1.5 px. Against the step before or after: 1.1–10 px.
- **Playback rate:** 0.2 s frames written at 10 fps, so 2.0× real time.
- **Bug:** the end-of-video hold is int(1.0 × 5) = 5 frames at 10 fps, i.e. 0.5 s instead of 1 s.

## B. Lane-stripe aliasing (pixel measurements)

Stripe shift was measured from the Fourier phase at the 23.8 px stripe period.

- Measured shift vs the aliased prediction `wrap(Δx_ego, 4.33 m)`: MAE 0.04–0.10 px.
- Against the true shift, the error is 23.8 px.

| ego speed | frame pairs | measured | aliased prediction | true |
|---|---|---|---|---|
| 20 m/s | 1021 | +1.86 px/frame (forward) | +1.86 | −21.96 |
| 25 m/s | 166 | −3.56 | −3.56 | −27.38 |
| 30 m/s | 77 | −9.09 | −9.09 | −32.90 |

- The stripes move forward in 1087 of 1470 frame pairs. The ego is at 20 m/s in 69% of frames.
- Kymographs:
  - `frames/kymo_mod_success_0_75.png`: the slant flips to forward around frame 6.
  - `frames/kymo_mod_success_65_95.png`: it flips back at frame 75, on FASTER.
- Derived: whenever the ego is between 10.8 and 32.5 m/s, another car appears to move at v − 21.65 m/s relative to the stripes. 92% of visible other-car frames look backward relative to the stripes.

## C. Framing

- 6552 visible other-car frames. 74% move left on screen: 22% in the light weaving clip, 94% in dense.
- All real speeds are positive. The minimum is 6.4 m/s, a crash partner.
- Examples (video time = simulation time / 2):
  - moderate_success1: vehicle 3 moves left for frames 0–111 (0–11.1 s) at 15.7–21.6 m/s, while the ego goes 20–29 m/s.
  - rule-based moderate_failure1: vehicle 2 moves left for frames 0–150, at 18.4–21.9 m/s.
  - rule-based dense_success1: vehicle 2 moves left for frames 0–150.
  - light_weaving: vehicle 1 moves left for frames 0–27.
- The camera also follows the ego's y, so the road scrolls vertically on every ego lane change.

## D. Negative speed

- 0 samples in 13 videos (minimum 5.1 m/s).
- 0 in a 600-episode sweep: 100 test seeds × 3 densities × 2 policies (DQN main seed 0 and rule-based). Minimum 3.5 m/s.

## E. Hard braking by other cars (below −3 m/s²): 118 bursts

| category | bursts | visible | visible, leader off-screen | min accel |
|---|---|---|---|---|
| spawn transient (t=0) | 102 | 21 | 11 | −6 |
| ego cut-in / ego lane change | 7 | 6 | 0 | −6 |
| crash partner a=−v | 5 | 5 | 1 | −20.2 |
| leader leaving lane / adjacent-lane margin | 2 | 0 | – | −3.2 |
| NPC cut-in | 1 | 0 | – | −6 |
| closing on a slower NPC | 1 | 0 | – | −3.4 |

- **Mechanism (light / moderate / dense):**
  - The `create_random` spawn offset is (1/density)(12+v)e^(−15/40) = 39.5 / 23.7 / 15.8 m.
  - The IDM desired gap at 22.5 m/s is 43.75 m, so the IDM commands −3.7 / −10.2 / −23 m/s², clipped to −6.
  - The logged gaps at t=0 are 39–42 / 21–26 / 14–17 m.
- **Example, spawn braking:** dense_success1, frames 0–14 (`frames/dense_success1_0_14.png`).
  - Three cars in the ego's starting lane drop from 22.8 / 23.3 / 23.8 m/s to 14.1 / 11.7 / 13.0 m/s.
  - Vehicle 4's leader is off-screen.
- **Sweep, hard-braking samples at t < 2 s vs t ≥ 2 s (DQN):** light 930/112, moderate 3021/164, dense 6050/468. On average 4.7 / 7.3 / 11.0 of the 20 other cars brake hard in the first 2 s.
- **Ego cut-ins:**
  - moderate_success1, vehicle 1 at 26.4 s (video 13.2 s, frame 132), gap 11.4 m.
  - pen0_aggressive, vehicle 7 at 23.4 s, gap 8.1 m.
- **Crash:** seed-2 moderate_failure, frames 87–90. Both cars turn red and stay glued at dx = 5.00 m under the CRASH banner (`frames/s2_mod_failure_crash.png`).

## F. Apparent braking caused by the ego

- 251 visible other-car frames show relative deceleration below −3 m/s². In 159 of them the other car is not braking and the ego is accelerating; in 92 the other car really brakes.
- **Example:** moderate_success1, frames 75–84 (video 7.5–8.5 s).
  - Two FASTER actions take the ego from 20.0 to 28.9 m/s.
  - Vehicles 1 and 2 go from +0.8 / +1.7 to −9.0 / −8.1 px per frame, while their own acceleration stays 0.0.
  - The ego's speed controller is unclipped (±8.3–9.4 m/s²).

## G. Other cars overlapping

- `check_collisions=False` for other cars, yet there were 0 overlaps (|dx| < 5, |dy| < 2) in 13 videos and in 600 episodes.
- Position jumps occur only at ego crashes (the impact push); every other detected jump was a false positive from steering slip.

## Ruled out

- Recording-pipeline faults (A).
- Cars truly reversing (D).
- Other cars overlapping (G).
- Wrong episodes: metrics match the index files.

## Fix options (as listed at diagnosis)

Applied: option 1 (18 m dashes while recording), option 3 (real-time playback, 1 s hold), the "camera follows ego" caption from option 2 and the spawn-braking caption from option 4. See "After the fix".

1. **Longer stripes, render-only:** set `LaneGraphics.STRIPE_SPACING` ≥ 13 m during recording. Alternatives: sparse fixed world markers, or interpolated sub-frames. Do not raise `simulation_frequency`, because that changes the dynamics.
2. **Show relative motion:** per-car speed labels, colours or trails; zoom out; a "camera follows ego" caption.
3. **Playback rate:** write at fps = 5 (real time) or add a "2×" label, and make the hold int(HOLD_S × fps × 2) frames.
4. **Spawn braking:** caption it. A traffic warm-up would change the scenarios and the metrics.
5. **Ego context:** add an ego speed trace or relative-speed labels.

## After the fix

`hdqn/video.py` now draws lane dashes 6 m long every 18 m during the rollout (`DASH_PERIOD_M`, `DASH_LENGTH_M`, patched on `LaneGraphics` and restored afterwards), writes the MP4 at 5 fps (real time; the 5-frame end hold is now 1 s) and appends a 36 px caption strip below the 600 × 150 frame ("Camera follows the green ego car. Real time.", plus a traffic-settling note while t < 3 s). Rendering only: simulation, metrics and frame counts are unchanged.

- All 13 videos were re-recorded with `videos --split test --jobs 4 --force` and `tools.extra_videos`. `match` is True for all 13, and `index.csv` / `extra_index.csv` are byte-identical to before.
- Instrumented re-run of all 13 with the commands above:
  `OUT=<dir> STRIPE_P=18 DASH_ROWS=0.2,0.5 PLAYBACK_FPS=5`, then `cut -f1 $V/videos.tsv | xargs -P 4 -n 1 $V/run_one.sh`.
  - The re-run MP4s decode to the same pixels as `results/videos/` (max per-frame MAE 0.0000). Captioned raw frames vs the MP4: mean MAE 0.21–0.35, max 0.58 (compression). No frame's best match is another index.
  - Step, time, speed, action and crash labels: 0 mismatches.
- Stripe shift per frame, all 13 videos (measured from the Fourier phase at the 99 px dash period):

| ego speed | frame pairs | measured | true | before the fix |
|---|---|---|---|---|
| 20 m/s | 1021 | −21.96 px/frame | −21.96 | +1.86 |
| 25 m/s | 166 | −27.38 | −27.38 | −3.56 |
| 30 m/s | 77 | −32.89 | −32.90 | −9.09 |

  - Measured vs true shift, per video: MAE 0.20–0.51 px (before: 22.9–23.8 px).
  - moderate_success1: 73 pairs at 20 m/s, −21.94 vs −21.95 true; 43 at 25 m/s, −27.41 vs −27.43.
  - light_weaving: 119 pairs at 20 m/s, −21.67 vs −21.67; 25 at 25 m/s, −27.16 vs −27.17.
  - Stripes moving forward on screen: 0 of 1470 frame pairs (before: 1074 measured, 1087 predicted).
  - Visible other-car frames that move backward relative to the stripes: 0 of 6552 (before: 92%).
- Kymograph `frames/kymo_mod_success_0_75_after.png` (same video, frames 0–75 and row scale as `frames/kymo_mod_success_0_75.png`, `DASH_ROWS=0.2,0.5`): the dashes slant left going down at every frame, i.e. they move backward on screen at the ego's speed. The flip to forward around frame 6 is gone.
- Unchanged by design: 74% of visible other-car frames still move left on screen (cause 2, now captioned); the spawn braking (cause 3, captioned while t < 3 s) and real braking (cause 6) are simulator behaviour. Ego accelerations still read as other cars braking (cause 4), but at real time they look 4× gentler per second of video than before (cause 5 removed).
