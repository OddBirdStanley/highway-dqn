import imageio.v2 as imageio
import numpy as np
import pytest
from highway_env.road.graphics import LaneGraphics

from hdqn import envs, evaluate, video
from hdqn.policies import RandomPolicy


class Fixed:
    name = "fixed"

    def __init__(self, seq):
        self.seq, self.i = seq, 0

    def reset(self, seed=None):
        self.i = 0

    def act(self, obs):
        a = self.seq[self.i % len(self.seq)]
        self.i += 1
        return a


SEQ = [1, 3, 0, 3, 2, 3, 4, 1]


def _plain(seed):
    env = envs.make_env("dense")
    obs, _ = env.reset(seed=seed)
    traj, done, i = [], False, 0
    while not done:
        obs, r, term, trunc, _ = env.step(SEQ[i % len(SEQ)])
        i += 1
        v = env.unwrapped.vehicle
        traj.append((round(float(v.position[0]), 6), round(float(v.position[1]), 6), round(r, 9)))
        done = term or trunc
    return traj, bool(env.unwrapped.vehicle.crashed)


def test_record_episode(tmp_path):
    p = tmp_path / "ep.mp4"
    row = video.record_episode(Fixed(SEQ), "dense", 123, p, title="test")
    assert p.stat().st_size > 1000
    frames = imageio.mimread(str(p), memtest=False)
    assert len(frames) > row["steps"] * 3
    assert np.asarray(frames[3]).std() > 10  # road is drawn, not a black frame
    traj, crashed = _plain(123)
    assert row["steps"] == len(traj)
    assert row["collision"] == int(crashed)
    # trajectory-equivalent: end x identical with and without rendering
    env2 = envs.make_env("dense", render=True)
    base = env2.unwrapped
    cap = video.FrameCapture(base)
    base.set_record_video_wrapper(cap)
    env2.reset(seed=123)
    base.render()
    base.viewer.enabled = True
    traj2 = []
    for i in range(row["steps"]):
        _, r, _, _, _ = env2.step(SEQ[i % len(SEQ)])
        base.render()
        v = base.vehicle
        traj2.append((round(float(v.position[0]), 6), round(float(v.position[1]), 6), round(r, 9)))
    assert traj2 == traj
    assert len(cap.frames) == row["steps"] * 4


def test_video_row_is_evaluate_row(tmp_path):
    # Rear-end crash that the old end-of-step rule in video.py called "side".
    seed = envs.DEVELOPMENT_SEED0 + 26
    row = video.record_episode(RandomPolicy(0), "dense", seed, tmp_path / "c.mp4")
    env = envs.make_env("dense")
    ref, _ = evaluate.run_episode(env, RandomPolicy(0), seed)
    env.close()
    assert {k: row[k] for k in evaluate.ROW_COLUMNS} == ref
    assert row["collision"] == 1 and row["crash_type"] == "rear_end"
    # initial frame + 5 per decision (4 intermediate + final) + hold at the output fps
    fps = envs.BASE_CONFIG["simulation_frequency"]
    per_decision = fps // envs.BASE_CONFIG["policy_frequency"]
    assert row["n_frames"] == 1 + per_decision * row["steps"] + int(video.HOLD_S * fps)


def test_video_uses_policy_speed_grid(tmp_path):
    policy = Fixed([4])
    policy.target_speeds = (15., 20., 25., 30.)
    seed = envs.DEVELOPMENT_SEED0
    row = video.record_episode(policy, "dense", seed, tmp_path / "lower.mp4")
    ref = evaluate.run_episodes(policy, [seed], density="dense").iloc[0]
    assert {key: row[key] for key in evaluate.ROW_COLUMNS} == {
        key: ref[key] for key in evaluate.ROW_COLUMNS}


class Spy:
    """Random policy that records the lane-dash constants at each decision; optionally raises."""
    name = "spy"

    def __init__(self, fail_at=None):
        self.inner, self.fail_at, self.seen = RandomPolicy(0), fail_at, []

    def reset(self, seed=None):
        self.inner.reset(seed)

    def act(self, obs):
        self.seen.append((LaneGraphics.STRIPE_SPACING, LaneGraphics.STRIPE_LENGTH))
        if len(self.seen) == self.fail_at:
            raise RuntimeError("policy failed")
        return self.inner.act(obs)


def test_dashes_patched_only_while_recording(tmp_path):
    orig = (LaneGraphics.STRIPE_SPACING, LaneGraphics.STRIPE_LENGTH)
    assert orig != (video.DASH_PERIOD_M, video.DASH_LENGTH_M)
    spy = Spy()
    video.record_episode(spy, "dense", envs.DEVELOPMENT_SEED0 + 26, tmp_path / "a.mp4")
    assert spy.seen and set(spy.seen) == {(video.DASH_PERIOD_M, video.DASH_LENGTH_M)}
    assert (LaneGraphics.STRIPE_SPACING, LaneGraphics.STRIPE_LENGTH) == orig
    spy = Spy(fail_at=2)
    with pytest.raises(RuntimeError, match="policy failed"):
        video.record_episode(spy, "dense", envs.DEVELOPMENT_SEED0 + 26, tmp_path / "b.mp4")
    assert spy.seen[-1] == (video.DASH_PERIOD_M, video.DASH_LENGTH_M)
    assert (LaneGraphics.STRIPE_SPACING, LaneGraphics.STRIPE_LENGTH) == orig


def test_mp4_real_time_with_caption_strip(tmp_path):
    p = tmp_path / "c.mp4"
    row = video.record_episode(Fixed(SEQ), "dense", 123, p)  # 5 s: past SETTLING_S
    r = imageio.get_reader(str(p))
    assert r.get_meta_data()["fps"] == envs.BASE_CONFIG["simulation_frequency"]
    frames = [np.asarray(f) for f in r]
    r.close()
    assert len(frames) == row["n_frames"]
    h, w, _ = frames[0].shape
    assert (h, w) == (150 + video.CAPTION_H, 600) and h % 2 == 0
    font = video._font(11)
    assert max(font.getlength(s) for s in (video.CAPTION, video.SETTLING)) <= w - 12
    # the strip carries the settling note only while t < SETTLING_S
    strip = lambda f: f[150:].astype(int)
    first, last = strip(frames[0]), strip(frames[-1])
    assert (first[20:] > 128).any() and not (last[20:] > 128).any()
