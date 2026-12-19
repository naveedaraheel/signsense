import numpy as np

from src.landmark_spec import N_FRAMES, N_SEQ_FEATURES
from src.make_avatar_clips import clip_from_features, clip_from_raw, pick_best, smooth


def raw(t: int = 40, hand_frames: slice = slice(5, 35)):
    rng = np.random.default_rng(0)
    hands = np.full((t, 2, 21, 3), np.nan)
    hands[hand_frames, 1] = rng.normal(0, 0.05, (len(range(t)[hand_frames]), 21, 3)) + [0.6, 0.5, 0.0]
    pose = np.tile(np.array([[0.5, 0.2, 0], [0.4, 0.4, 0], [0.6, 0.4, 0], [0.35, 0.6, 0], [0.65, 0.6, 0], [0.4, 0.8, 0], [0.6, 0.8, 0]]), (t, 1, 1))
    return hands, pose, np.zeros((t, 25, 3))


def test_clip_has_the_agreed_shape_and_hides_the_absent_hand() -> None:
    c = clip_from_raw(*raw())
    assert len(c["hands"]) == N_FRAMES * 2 * 21 * 2 and len(c["pose"]) == N_FRAMES * 7 * 2
    present = np.array(c["present"]).reshape(N_FRAMES, 2)
    assert present[:, 0].sum() == 0 and present[:, 1].sum() > 20  # slot 0 never seen, slot 1 seen
    assert 700 <= c["ms"] <= 2500
    h = np.array(c["hands"]).reshape(N_FRAMES, 2, 21, 2)
    assert np.abs(h[present[:, 0] == 0][:, 0]).max() == 0  # nothing drawn for a missing hand
    assert abs(h[present[:, 1] == 1][:, 1].mean() - 50) < 3  # hand sits half a shoulder width right of and below centre (stored x100)


def test_user_recording_becomes_a_clip() -> None:
    seq = np.zeros((N_FRAMES, N_SEQ_FEATURES), np.float32)
    seq[:, 126 + 3 * 1] = -0.5
    seq[:, 63:126] = 0.3
    seq[:, -1] = 1.0  # flag for hand slot 1
    c = clip_from_features(seq)
    assert sum(c["present"]) == N_FRAMES and c["ms"] > 0


def test_picks_the_best_tracked_video_and_rejects_bad_ones() -> None:
    rows = [{"video_id": "a", "hand_ratio": "0.9", "gap_rate": "0.30", "pose_ratio": "1"},
            {"video_id": "b", "hand_ratio": "0.8", "gap_rate": "0.00", "pose_ratio": "1"},
            {"video_id": "c", "hand_ratio": "0.2", "gap_rate": "nan", "pose_ratio": "1"}]
    assert pick_best(rows)["video_id"] == "b"
    assert pick_best(rows[2:]) is None


def test_smoothing_ignores_missing_frames() -> None:
    x = np.array([0.0, 10.0, 0.0, 99.0, 0.0])[:, None]
    out = smooth(x, np.array([True, True, True, False, False]))
    assert out[3, 0] == 0 and out[4, 0] == 0 and 0 < out[1, 0] < 10
