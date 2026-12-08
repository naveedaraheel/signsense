import sys

import numpy as np
import pytest

from src.extract_landmarks import (
    FakeBackend,
    FrameResult,
    assign_hands,
    extract_video,
    pack_frame,
    sample_indices,
)
from src.landmark_spec import FACE_IDX, N_FEATURES, POSE_IDX


def test_feature_count_matches_prd_range() -> None:
    assert N_FEATURES == 222
    assert 150 <= N_FEATURES <= 260
    assert len(set(FACE_IDX)) == len(FACE_IDX) and len(set(POSE_IDX)) == len(POSE_IDX)


def test_sample_indices_keeps_short_videos_and_thins_long_ones() -> None:
    assert sample_indices(10, 96).tolist() == list(range(10))
    idx = sample_indices(300, 96)
    assert len(idx) <= 96 and idx[0] == 0 and idx[-1] == 299 and np.all(np.diff(idx) > 0)


def test_assign_hands_uses_slots_and_handles_duplicates() -> None:
    a, b = np.ones((21, 3)), np.full((21, 3), 2.0)
    out = assign_hands([("Right", b)])
    assert np.isnan(out[0]).all() and (out[1] == 2).all()  # Right -> slot 1
    out = assign_hands([("Left", a), ("Left", b)])  # same label twice
    assert (out[0] == 1).all() and (out[1] == 2).all()
    assert np.isnan(assign_hands([])).all()


def test_pack_frame_shapes_and_missing_are_nan() -> None:
    hands, pose, face = pack_frame(FrameResult([], None, None))
    assert hands.shape == (2, 21, 3) and pose.shape == (7, 3) and face.shape == (25, 3)
    assert np.isnan(hands).all() and np.isnan(pose).all() and np.isnan(face).all()
    full = pack_frame(FrameResult([], np.random.rand(33, 3), np.random.rand(478, 3)))
    assert not np.isnan(full[1]).any() and not np.isnan(full[2]).any()


def test_extract_video_end_to_end_with_fake_backend(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(20):
        w.write(np.random.randint(0, 255, (48, 64, 3), dtype=np.uint8))
    w.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("this OpenCV build cannot write mp4")
    out = extract_video(path, FakeBackend(), max_frames=96)
    t = len(out["frame_idx"])
    assert t >= 15 and out["hands"].shape == (t, 2, 21, 3)
    assert out["pose"].shape == (t, 7, 3) and out["face"].shape == (t, 25, 3)
    assert 0.0 <= float(out["hand_ratio"]) <= 1.0
    assert out["size"].tolist() == [64, 48]



def _write_video(path, frames: int = 10) -> None:
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(frames):
        w.write(np.random.randint(0, 255, (48, 64, 3), dtype=np.uint8))
    w.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("this OpenCV build cannot write mp4")


def test_reusing_one_backend_for_two_videos_is_rejected(tmp_path) -> None:
    """The bug that made 19 of 20 real videos fail: timestamps restart at 0 for each video."""
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _write_video(a)
    _write_video(b)
    shared = FakeBackend()
    extract_video(a, shared)
    with pytest.raises(ValueError, match="timestamp"):
        extract_video(b, shared)
    extract_video(b, FakeBackend())  # a fresh backend per video works


def test_ctrl_c_keeps_finished_videos_and_writes_the_index(tmp_path, monkeypatch, capsys) -> None:
    from src import extract_landmarks as mod

    vids = tmp_path / "vids"
    (vids / "data").mkdir(parents=True)
    rows = ["our_gloss,wlasl_gloss,filepath,tags"]
    for i in range(3):
        (vids / "data" / f"{i}.mp4").write_bytes(b"x")
        rows.append(f"ME,me,data/{i}.mp4,")
    (vids / "manifest.csv").write_text("\n".join(rows))

    calls = {"n": 0}

    def fake_extract(path, backend, max_frames=96):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return {
            "hands": np.full((2, 2, 21, 3), np.nan, dtype=np.float32),
            "pose": np.zeros((2, 7, 3), dtype=np.float32), "face": np.zeros((2, 25, 3), dtype=np.float32),
            "frame_idx": np.arange(2, dtype=np.int32), "fps": np.float32(25),
            "size": np.array([64, 48], dtype=np.int32), "hand_ratio": np.float32(0.0),
        }

    monkeypatch.setattr(mod, "extract_video", fake_extract)
    out = tmp_path / "out" / "landmarks"
    monkeypatch.setattr(sys, "argv", ["x", "--backend", "fake", "--videos", str(vids), "--out", str(out)])
    mod.main()
    assert (out / "0.npz").exists() and not (out / "1.npz").exists()
    assert (tmp_path / "out" / "landmarks_index.csv").exists()
    assert "Stopped by you" in capsys.readouterr().out
