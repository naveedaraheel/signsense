"""Create parity fixtures: raw landmarks plus the exact model input Python computes from them.

  python -m src.make_fixtures --synthetic        # made-up cases incl. edge cases (committed to git)
  python -m src.make_fixtures --real 6           # real test videos (needs your data; written to web/src/tests/fixtures)

The web tests (web/src/tests/features.test.ts) must reproduce these outputs, so the browser prepares
its model input exactly like training did.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .extract_landmarks import FrameResult, pack_frame
from .features import build_sequence
from .landmark_spec import FACE_IDX, POSE_IDX

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "web" / "src" / "tests" / "fixtures"


def _r(a: np.ndarray) -> list:
    return np.round(np.asarray(a, dtype=np.float64), 6).tolist()


def sequence_case(name: str, hands: np.ndarray, pose: np.ndarray, face: np.ndarray) -> dict:
    """hands (T,2,21,3), pose (T,7,3), face (T,25,3); NaN = not detected (whole entity at a time)."""
    frames = []
    for t in range(len(hands)):
        frames.append({
            "hands": [None if np.isnan(hands[t, s, 0, 0]) else _r(hands[t, s].reshape(-1)) for s in range(2)],
            "pose": None if np.isnan(pose[t, 0, 0]) else _r(pose[t].reshape(-1)),
            "face": None if np.isnan(face[t, 0, 0]) else _r(face[t].reshape(-1)),
        })
    # Python reads back the rounded values the browser will see, so both sides start from identical input.
    expected = build_sequence(*_from_frames(frames))
    return {"name": name, "frames": frames, "expected": _r(expected)}


def _from_frames(frames: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = len(frames)
    hands = np.full((t, 2, 21, 3), np.nan, dtype=np.float32)
    pose = np.full((t, 7, 3), np.nan, dtype=np.float32)
    face = np.full((t, 25, 3), np.nan, dtype=np.float32)
    for i, f in enumerate(frames):
        for s in range(2):
            if f["hands"][s] is not None:
                hands[i, s] = np.array(f["hands"][s], dtype=np.float32).reshape(21, 3)
        if f["pose"] is not None:
            pose[i] = np.array(f["pose"], dtype=np.float32).reshape(7, 3)
        if f["face"] is not None:
            face[i] = np.array(f["face"], dtype=np.float32).reshape(25, 3)
    return hands, pose, face


def _body(rng: np.random.Generator, t: int, centre=(0.5, 0.5), width=0.2):
    pose = np.zeros((t, 7, 3), dtype=np.float32)
    base = np.array([[0, -0.6], [-0.5, 0], [0.5, 0], [-0.7, 0.8], [0.7, 0.8], [-0.6, 1.4], [0.6, 1.4]]) * width
    pose[:, :, :2] = base + np.array(centre) + rng.normal(0, 0.003, (t, 7, 2))
    pose[:, :, 2] = rng.normal(0, 0.02, (t, 7))
    return pose


def synthetic_cases() -> list[dict]:
    rng = np.random.default_rng(123)
    cases = []

    def hands_motion(t, slots=(0, 1)):
        h = np.full((t, 2, 21, 3), np.nan, dtype=np.float32)
        for s in slots:
            drift = np.cumsum(rng.normal(0, 0.01, (t, 1, 3)), axis=0)
            h[:, s] = (0.5 + 0.3 * rng.random((1, 21, 3)) + drift).astype(np.float32)
        return h

    # 1. two hands, rest frames at both ends, a 4-frame gap (filled) and a 7-frame gap (left empty)
    t = 40
    h = hands_motion(t)
    h[:6] = np.nan
    h[-5:] = np.nan
    h[15:19, 0] = np.nan
    h[25:32, 1] = np.nan
    cases.append(sequence_case("two_hands_with_gaps", h, _body(rng, t), rng.random((t, 25, 3)).astype(np.float32)))
    # 2. one hand (slot 1 only), signer standing off-centre and further away
    t = 33
    h = hands_motion(t, slots=(1,))
    h[:4] = np.nan
    cases.append(sequence_case("one_hand_off_centre", h, _body(rng, t, centre=(0.3, 0.6), width=0.12),
                               rng.random((t, 25, 3)).astype(np.float32)))
    # 3. no hands at all: the whole video is used
    t = 20
    cases.append(sequence_case("no_hands", np.full((t, 2, 21, 3), np.nan, dtype=np.float32), _body(rng, t),
                               rng.random((t, 25, 3)).astype(np.float32)))
    # 4. body and face missing in some frames
    t = 30
    h = hands_motion(t)
    pose, face = _body(rng, t), rng.random((t, 25, 3)).astype(np.float32)
    pose[8:12] = np.nan
    face[::4] = np.nan
    cases.append(sequence_case("missing_body_and_face_frames", h, pose, face))
    # 5. a single frame
    cases.append(sequence_case("single_frame", hands_motion(1), _body(rng, 1), rng.random((1, 25, 3)).astype(np.float32)))
    # 6. a long video (more frames than the model input)
    t = 96
    h = hands_motion(t)
    h[:10] = np.nan
    cases.append(sequence_case("long_video", h, _body(rng, t), rng.random((t, 25, 3)).astype(np.float32)))
    return cases


def pack_cases() -> list[dict]:
    """Full MediaPipe-shaped frames (33 body points, 478 face points) -> the packed subset."""
    rng = np.random.default_rng(7)
    out = []
    for name, labels, with_pose, with_face in [("both_hands", ["Left", "Right"], True, True),
                                               ("right_label_only", ["Right"], True, False),
                                               ("duplicate_label", ["Left", "Left"], False, True),
                                               ("nothing", [], False, False)]:
        hands = [rng.random((21, 3)) for _ in labels]
        pose = rng.random((33, 3)) if with_pose else None
        face = rng.random((478, 3)) if with_face else None
        hands_r = [np.round(h, 6) for h in hands]
        pose_r = None if pose is None else np.round(pose, 6)
        face_r = None if face is None else np.round(face, 6)
        packed = pack_frame(FrameResult(list(zip(labels, hands_r, strict=True)), pose_r, face_r))
        out.append({
            "name": name,
            "hands": [{"label": lab, "points": _r(h)} for lab, h in zip(labels, hands_r, strict=True)],
            "pose": None if pose_r is None else _r(pose_r),
            "face": None if face_r is None else _r(face_r),
            "expected": {
                "hands": [None if np.isnan(packed[0][s, 0, 0]) else _r(packed[0][s].reshape(-1)) for s in range(2)],
                "pose": None if np.isnan(packed[1][0, 0]) else _r(packed[1].reshape(-1)),
                "face": None if np.isnan(packed[2][0, 0]) else _r(packed[2].reshape(-1)),
            },
        })
    return out


def real_cases(n: int) -> list[dict]:
    import csv

    split_csv = ROOT / "data" / "processed" / "splits_stratified.csv"
    land = ROOT / "data" / "processed" / "landmarks"
    with open(split_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    seen, picked = set(), []
    for r in rows:
        if r["gloss"] not in seen:
            seen.add(r["gloss"])
            picked.append(r)
        if len(picked) == n:
            break
    cases = []
    for r in picked:
        with np.load(land / f"{r['video_id']}.npz") as z:
            cases.append(sequence_case(f"real_{r['video_id']}_{r['gloss']}", z["hands"], z["pose"], z["face"]))
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real", type=int, default=0)
    args = ap.parse_args()
    FIXTURES.mkdir(parents=True, exist_ok=True)
    meta = {"pose_idx": POSE_IDX, "face_idx": FACE_IDX}
    if args.synthetic:
        data = {**meta, "sequences": synthetic_cases(), "packs": pack_cases()}
        (FIXTURES / "synthetic_parity.json").write_text(json.dumps(data, separators=(",", ":")))
        print("wrote synthetic_parity.json")
    if args.real:
        data = {**meta, "sequences": real_cases(args.real), "packs": []}
        (FIXTURES / "real_parity.json").write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote real_parity.json with {args.real} real videos")


if __name__ == "__main__":
    main()
