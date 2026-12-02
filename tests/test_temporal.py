import cv2
import numpy as np
import pytest

from dcp.io import load_config
from dcpvid.diagnose import clip_state, flicker_by_transmission
from dcpvid.flow import motion_to_previous, to_gray_u8, warp
from dcpvid.temporal import TemporalDehazer
from eval.temporal_metrics import flicker, ground_truth_motion, roi_std

VIDEO_CONFIG = "configs/video.yaml"


def _textured_frame(seed=0, shape=(96, 128)):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random(shape + (3,)).astype(np.float32), (0, 0), 2)
    return np.clip((img - img.min()) / (img.max() - img.min()), 0, 1)


def _hazy(frame, airlight):
    return 0.6 * frame + 0.4 * np.asarray(airlight, np.float32)


def test_warp_with_integer_shift_is_exact():
    img = _textured_frame()[..., 0]
    flow = np.zeros(img.shape + (2,), np.float32)
    flow[..., 0] = 3  # sample 3 px to the right
    np.testing.assert_allclose(warp(img, flow)[:, :-3], img[:, 3:], atol=1e-6)


def test_motion_to_previous_recovers_translation():
    frame = _textured_frame()
    prev, cur = frame[:, 2:-2], frame[:, :-4]        # content moves 2 px to the right,
    flow, mask = motion_to_previous(to_gray_u8(prev), to_gray_u8(cur))
    inner = np.s_[10:-10, 10:-10]                    # so each pixel came from 2 px left
    assert abs(np.median(flow[inner][..., 0]) + 2.0) < 0.25
    assert mask[inner].mean() > 0.9


def test_flicker_is_zero_for_a_static_sequence():
    frames = [_textured_frame()] * 4
    assert flicker(frames, ground_truth_motion(frames)) < 1e-6
    assert roi_std(frames, (slice(0, 20), slice(0, 20))) == 0.0


def test_v3_on_static_video_equals_v2():
    cfg = load_config(VIDEO_CONFIG)
    frames = [_hazy(_textured_frame(), [0.9, 0.9, 0.95])] * 3
    v2 = TemporalDehazer(cfg, "V2", alpha=0.7, beta=0.7)
    v3 = TemporalDehazer(cfg, "V3", alpha=0.7, beta=0.7)
    for frame in frames:
        out2, out3 = v2.process(frame), v3.process(frame)
    assert out3["mask"].mean() > 0.99
    np.testing.assert_allclose(out3["J"], out2["J"], atol=1e-4)


def test_v3_with_zero_motion_equals_v2_on_a_changing_video():
    cfg = load_config(VIDEO_CONFIG)
    frames = [_hazy(_textured_frame(seed), [0.9, 0.9, 0.95]) for seed in range(3)]
    no_motion = (np.zeros(frames[0].shape[:2] + (2,), np.float32),
                 np.ones(frames[0].shape[:2], np.float32))
    v2 = TemporalDehazer(cfg, "V2", alpha=0.7, beta=0.7)
    v3 = TemporalDehazer(cfg, "V3", alpha=0.7, beta=0.7)
    for frame in frames:
        out2, out3 = v2.process(frame), v3.process(frame, motion=no_motion)
    np.testing.assert_allclose(out3["J"], out2["J"], atol=1e-5)


def test_flicker_by_transmission_matches_pure_amplification():
    # Static camera, constant A and T, so J_k - J_{k-1} = (I_k - I_{k-1}) / T exactly
    # and the measured flicker must equal the 1/t prediction in every bin.
    rng = np.random.default_rng(0)
    A = np.array([0.9, 0.9, 0.9], np.float32)
    T = np.where(np.arange(64)[None, :] < 32, 0.3, 0.8).astype(np.float32).repeat(48, axis=0)
    clean = [rng.uniform(0.2, 0.6, (48, 64, 3)).astype(np.float32) for _ in range(4)]
    hazy = [J * T[..., None] + A * (1 - T[..., None]) for J in clean]
    outputs = [{"J": (I - A) / T[..., None] + A, "T": T} for I in hazy]
    no_motion = [(np.zeros((48, 64, 2), np.float32), np.ones((48, 64), np.float32))] * 3

    rows = flicker_by_transmission(hazy, clean, outputs, no_motion, t0=0.1, bins=2, stride=1)
    assert [round(r["mean_t"], 3) for r in rows] == [0.3, 0.8]
    for r in rows:
        assert r["dehazed_vs_clean"] == pytest.approx(1.0, rel=1e-4)
        assert r["predicted_vs_clean"] == pytest.approx(1.0, rel=1e-4)
        assert r["input_vs_clean"] == pytest.approx(r["mean_t"], rel=1e-4)


def test_v1_reduces_atmospheric_light_jitter():
    cfg = load_config(VIDEO_CONFIG)
    base = _textured_frame()
    frames = [_hazy(base, [0.85, 0.85, 0.9] if k % 2 else [0.95, 0.95, 1.0]) for k in range(8)]

    def a_jitter(variant):
        dehazer = TemporalDehazer(cfg, variant, alpha=0.8, beta=0.8)
        A = np.array([dehazer.process(f)["A"] for f in frames])
        return np.abs(np.diff(A, axis=0))[2:].mean()

    assert a_jitter("V1") < 0.5 * a_jitter("V0")


@pytest.mark.parametrize("variant", ["V0", "V1", "V2", "V3"])
def test_fixed_A_is_used_as_given(variant):
    cfg = load_config(VIDEO_CONFIG)
    A = np.array([0.8, 0.82, 0.84], np.float32)
    dehazer = TemporalDehazer(cfg, variant, fixed_A=A)
    for _ in range(2):
        out = dehazer.process(_hazy(_textured_frame(), [0.9, 0.9, 0.95]))
    np.testing.assert_allclose(out["A"], A, atol=1e-6)


def test_clip_state_flags_low_transmission_and_saturation():
    frame = np.full((2, 2, 3), 0.5, np.float32)
    A = np.array([0.9, 0.9, 0.9], np.float32)
    T = np.array([[0.05, 0.9], [0.9, 0.9]], np.float32)
    frame[1, 1] = 0.0                                  # J = (0 - 0.9) / 0.9 + 0.9 < 0
    np.testing.assert_array_equal(clip_state(frame, A, T, t0=0.1), [[1, 0], [0, 1]])
