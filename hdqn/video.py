"""Episode videos with every simulation frame and a text banner (proposal role C)."""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import envs, evaluate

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


class _Filming:
    """Policy wrapper for evaluate.run_episode: before each decision it captures the current
    frame, then labels the intermediate frames of the coming step with the chosen action.
    Rendering only draws, so the rollout and its metrics are evaluate's own."""

    def __init__(self, policy, base, cap):
        self.policy, self.base, self.cap = policy, base, cap
        self.name = getattr(policy, "name", "policy")

    def reset(self, seed=None):
        self.policy.reset(seed)

    def act(self, obs):
        if self.base.viewer is None:
            self.base.render()  # opens the viewer so intermediate frames are captured
            # envs.py sets SDL_VIDEODRIVER=dummy, which makes the viewer skip drawing; the
            # offscreen surface draws fine without a display, so re-enable it.
            self.base.viewer.enabled = True
        self.cap._capture_frame()
        a = int(self.policy.act(obs))
        self.cap.action = envs.ACTIONS[a]
        return a


def record_episode(policy, density, scenario_seed, path, title=None):
    """Roll `policy` on one scenario via evaluate.run_episode and write an MP4; return its
    metrics row (evaluate.ROW_COLUMNS, crash type included, plus density and n_frames)."""
    env = envs.make_env(density, render=True)
    base = env.unwrapped
    cap = FrameCapture(base)
    base.set_record_video_wrapper(cap)
    fps = float(base.config["simulation_frequency"])
    try:
        row, _ = evaluate.run_episode(env, _Filming(policy, base, cap), scenario_seed)
        cap._capture_frame()  # final state
        row["density"] = density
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
