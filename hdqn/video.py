"""Episode videos with every simulation frame and a text banner (proposal role C)."""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import envs

HOLD_S = 1.0


class FrameCapture:
    """Stands in for gymnasium's RecordVideo: the env calls `_capture_frame()` on every
    intermediate simulation step once registered via `set_record_video_wrapper`.
    Rendering only draws; it never touches simulation state."""

    def __init__(self, base):
        self.base = base
        self.frames = []     # (image, t_s, speed, crashed, action)
        self.action = None
        self.frames_per_sec = None

    def _capture_frame(self):
        img = self.base.render()
        v = self.base.vehicle
        self.frames.append((np.asarray(img).copy(), self.base.steps / self.base.config["simulation_frequency"],
                            float(v.speed), bool(v.crashed), self.action))


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _banner(img, title, t, action, speed, crashed):
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    font = _font(max(11, im.height // 22))
    parts = ([title] if title else []) + [f"t={t:4.1f}s", f"action: {action}", f"speed: {speed:4.1f} m/s"]
    text = "   ".join(parts)
    x1, y1, x2, y2 = d.textbbox((6, 4), text, font=font)
    d.rectangle((0, 0, x2 + 6, y2 + 4), fill=(0, 0, 0, 150))
    d.text((6, 4), text, fill=(255, 255, 255, 255), font=font)
    if crashed:
        cf = _font(max(16, im.height // 10))
        bx = d.textbbox((0, 0), "CRASH", font=cf)
        w, h = bx[2] - bx[0], bx[3] - bx[1]
        cx, cy = (im.width - w) // 2, im.height - h - 24
        d.rectangle((cx - 8, cy - 6, cx + w + 8, cy + h + 10), fill=(200, 0, 0, 200))
        d.text((cx, cy), "CRASH", fill=(255, 255, 255, 255), font=cf)
    return np.asarray(im)


def _crash_type(base, last_action, lane_before, lane_after):
    ego = base.vehicle
    if not ego.crashed:
        return ""
    others = [v for v in base.road.vehicles if v is not ego and v.crashed]
    if not others:
        return "unknown"
    o = min(others, key=lambda v: abs(v.position[0] - ego.position[0]) + abs(v.position[1] - ego.position[1]))
    dx, dy = o.position[0] - ego.position[0], abs(o.position[1] - ego.position[1])
    if last_action in (0, 2) and lane_before != lane_after or dy > envs.LANE_WIDTH * 0.4 and last_action in (0, 2):
        return "lane_change"
    if dy < envs.LANE_WIDTH * 0.4:
        return "rear_end" if dx > 0 else "struck_from_behind"
    return "side"


def record_episode(policy, density, scenario_seed, path, title=None):
    """Run `policy` greedily on one scenario and write an MP4; return the episode metrics row."""
    env = envs.make_env(density, render=True)
    base = env.unwrapped
    cap = FrameCapture(base)
    base.set_record_video_wrapper(cap)
    fps = float(base.config["simulation_frequency"])
    try:
        policy.reset(scenario_seed)
        obs, _ = env.reset(seed=scenario_seed)
        x0 = float(base.vehicle.position[0])
        base.render()  # opens the viewer so intermediate frames are captured
        # envs.py sets SDL_VIDEODRIVER=dummy, which makes the viewer skip drawing; the
        # offscreen surface draws fine without a display, so re-enable it.
        base.viewer.enabled = True
        cap.frames.append((np.asarray(base.render()).copy(), 0.0, float(base.vehicle.speed), False, None))
        total, steps, lane_changes, requests, speeds, crash_type = 0.0, 0, 0, 0, [], ""
        counts = np.zeros(envs.N_ACTIONS, dtype=int)
        done = False
        while not done:
            a = int(policy.act(obs))
            cap.action = envs.ACTIONS[a]
            lane0 = base.vehicle.lane_index[2]
            obs, r, term, trunc, _ = env.step(a)
            cap.frames.append((np.asarray(base.render()).copy(), base.steps / fps, float(base.vehicle.speed),
                               bool(base.vehicle.crashed), cap.action))
            lane1 = base.vehicle.lane_index[2]
            total += float(r)
            steps += 1
            counts[a] += 1
            requests += a in (0, 2)
            lane_changes += lane0 != lane1
            speeds.append(float(base.vehicle.speed))
            if term:
                crash_type = _crash_type(base, a, lane0, lane1)
            done = term or trunc
        crashed = bool(base.vehicle.crashed)
        dist = float(base.vehicle.position[0]) - x0
        dur = steps / base.config["policy_frequency"]
        row = {"scenario_seed": scenario_seed, "density": density, "collision": int(crashed),
               "completion": int(not crashed), "steps": steps, "duration_s": dur, "distance_m": dist,
               "avg_speed_mps": dist / dur, "mean_speed_mps": float(np.mean(speeds)),
               "lane_changes": int(lane_changes), "lane_changes_per_min": lane_changes / dur * 60.0,
               "lane_change_requests": int(requests), "return": total,
               **{f"a{i}": int(c) for i, c in enumerate(counts)}, "crash_type": crash_type}
    finally:
        env.close()

    out = []
    for img, t, sp, cr, act in cap.frames:
        out.append(_banner(img, title, t, act or "-", sp, cr))
    out.extend([out[-1]] * int(HOLD_S * fps))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps * 2, codec="libx264", macro_block_size=2,
                            pixelformat="yuv420p", quality=7) as w:
        for f in out:
            w.append_data(f)
    row["n_frames"] = len(out)
    return row
