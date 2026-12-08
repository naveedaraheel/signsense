"""Turn WLASL videos into raw landmark arrays (one .npz per video).

Run from the ml folder:
  python -m src.extract_landmarks --download-models
  python -m src.extract_landmarks --limit 20          # quick test and timing
  python -m src.extract_landmarks                     # everything (safe to stop and restart)

Saved arrays use NaN where a landmark was not detected. Nothing is normalised here.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .landmark_spec import FACE_IDX, HAND_SLOT, MODEL_URLS, N_FEATURES, POSE_IDX

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIDEOS = Path(r"D:\datasets\wlasl_hf")
DEFAULT_MODELS = Path(r"D:\datasets\mediapipe_models")
DEFAULT_OUT = ROOT / "data" / "processed" / "landmarks"


@dataclass
class FrameResult:
    """Detections for one frame. Hands are (label, 21x3 array); pose is 33x3; face is 478x3."""
    hands: list
    pose: np.ndarray | None
    face: np.ndarray | None


def sample_indices(n_frames: int, max_frames: int) -> np.ndarray:
    """All frame numbers, or max_frames evenly spaced ones for long videos."""
    if n_frames <= max_frames:
        return np.arange(n_frames)
    return np.unique(np.round(np.linspace(0, n_frames - 1, max_frames)).astype(int))


def assign_hands(hands: list) -> np.ndarray:
    """Place detected hands into the 2 fixed slots (see landmark_spec.HAND_SLOT). NaN = absent."""
    out = np.full((2, 21, 3), np.nan, dtype=np.float32)
    free = {0, 1}
    leftover = []
    for label, pts in hands:
        slot = HAND_SLOT.get(label)
        if slot in free:
            out[slot] = pts
            free.discard(slot)
        else:
            leftover.append(pts)
    for pts in leftover:  # the model gave the same label twice: use the other slot
        if free:
            out[free.pop()] = pts
    return out


def pack_frame(r: FrameResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nan = np.nan
    hands = assign_hands(r.hands)
    pose = np.full((len(POSE_IDX), 3), nan, dtype=np.float32)
    face = np.full((len(FACE_IDX), 3), nan, dtype=np.float32)
    if r.pose is not None:
        pose = r.pose[POSE_IDX].astype(np.float32)
    if r.face is not None:
        face = r.face[FACE_IDX].astype(np.float32)
    return hands, pose, face


class FakeBackend:
    """Random but repeatable landmarks. Used only by the tests.

    Like MediaPipe's video mode, it rejects timestamps that do not increase, which is why a
    fresh backend is created for every video.
    """

    def __init__(self) -> None:
        self.last_ts = -1

    def detect(self, rgb: np.ndarray, ts_ms: int) -> FrameResult:
        if ts_ms <= self.last_ts:
            raise ValueError(f"timestamp {ts_ms} is not greater than the previous {self.last_ts}")
        self.last_ts = ts_ms
        rng = np.random.default_rng(ts_ms)
        hands = [("Left", rng.random((21, 3)))] if ts_ms % 3 else []
        return FrameResult(hands, rng.random((33, 3)), rng.random((478, 3)))

    def close(self) -> None:
        pass


class MediaPipeBackend:
    """The same three models the browser uses (hand, pose lite, face), run on the CPU."""

    def __init__(self, model_dir: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        def base(name: str):
            return mp_python.BaseOptions(model_asset_path=str(model_dir / name))

        video = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=base("hand_landmarker.task"), running_mode=video, num_hands=2))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=base("pose_landmarker_lite.task"), running_mode=video, num_poses=1))
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=base("face_landmarker.task"), running_mode=video, num_faces=1))

    @staticmethod
    def _xyz(landmarks) -> np.ndarray:
        return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)

    def detect(self, rgb: np.ndarray, ts_ms: int) -> FrameResult:
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        h = self.hands.detect_for_video(img, ts_ms)
        p = self.pose.detect_for_video(img, ts_ms)
        f = self.face.detect_for_video(img, ts_ms)
        hands = [(cats[0].category_name, self._xyz(lm)) for lm, cats in zip(h.hand_landmarks, h.handedness)]
        return FrameResult(
            hands,
            self._xyz(p.pose_landmarks[0]) if p.pose_landmarks else None,
            self._xyz(f.face_landmarks[0]) if f.face_landmarks else None,
        )

    def close(self) -> None:
        for m in (self.hands, self.pose, self.face):
            m.close()


def extract_video(path: Path, backend, max_frames: int = 96) -> dict:
    """Read one video and return the arrays to save. Raises ValueError if it cannot be read."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    if not frames:
        raise ValueError("no frames could be read")

    idx = sample_indices(len(frames), max_frames)
    hands, pose, face = [], [], []
    for i in idx:
        h, p, f = pack_frame(backend.detect(frames[i], round(i / fps * 1000)))
        hands.append(h), pose.append(p), face.append(f)
    hands_a = np.stack(hands)
    return {
        "hands": hands_a, "pose": np.stack(pose), "face": np.stack(face),
        "frame_idx": idx.astype(np.int32), "fps": np.float32(fps),
        "size": np.array([frames[0].shape[1], frames[0].shape[0]], dtype=np.int32),
        "hand_ratio": np.float32((~np.isnan(hands_a[:, :, 0, 0])).any(axis=1).mean()),
    }


def download_models(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        dest = model_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"have {name}")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
    print("models ready in", model_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-models", action="store_true")
    ap.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS, help="folder holding data/ and manifest.csv")
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0, help="only process this many videos (for a test)")
    ap.add_argument("--max-frames", type=int, default=96)
    ap.add_argument("--backend", choices=["mediapipe", "fake"], default="mediapipe")
    args = ap.parse_args()

    if args.download_models:
        download_models(args.models)
        return

    with open(args.videos / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if (args.videos / r["filepath"]).is_file()]
    if args.limit:
        rows = rows[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (args.out / f"{Path(r['filepath']).stem}.npz").exists()]
    print(f"{len(rows)} videos, {len(rows) - len(todo)} already done, {len(todo)} to do")
    if not todo:
        print("nothing to do")

    def make_backend():
        # One backend per video: MediaPipe video mode needs increasing timestamps and keeps
        # tracking state between frames, so reusing it across videos would mix them up.
        return FakeBackend() if args.backend == "fake" else MediaPipeBackend(args.models)

    failed, t0 = [], time.time()
    total = len(todo)
    try:
        for n, r in enumerate(todo, 1):
            vid, gloss = Path(r["filepath"]).stem, r["our_gloss"]
            backend, started = None, time.time()
            try:
                backend = make_backend()
                arrays = extract_video(args.videos / r["filepath"], backend, args.max_frames)
                np.savez_compressed(args.out / f"{vid}.npz", gloss=gloss, **arrays)
                print(
                    f"[{n}/{total}] {vid} {gloss}: {len(arrays['frame_idx'])} frames, hands seen in "
                    f"{float(arrays['hand_ratio']):.0%}, {time.time() - started:.1f} s",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001  keep going; report every failure
                failed.append((vid, f"{type(e).__name__}: {e}"))
                print(f"[{n}/{total}] {vid} {gloss}: FAILED {type(e).__name__}: {e}", flush=True)
            finally:
                if backend is not None:
                    backend.close()
            if n % 10 == 0 or n == total:
                per = (time.time() - t0) / n
                print(f"--- {n}/{total} done, {per:.1f} s/video, about {per * (total - n) / 60:.0f} min left", flush=True)
    except KeyboardInterrupt:
        print("\nStopped by you. Finished videos are saved: run the same command to continue.", flush=True)

    index = args.out.parent / "landmarks_index.csv"
    with open(index, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "our_gloss", "frames", "hand_ratio", "path"])
        for r in rows:
            p = args.out / f"{Path(r['filepath']).stem}.npz"
            if p.exists():
                with np.load(p) as z:
                    w.writerow([p.stem, r["our_gloss"], len(z["frame_idx"]), f"{float(z['hand_ratio']):.2f}", p.name])
    if failed:
        (args.out.parent / "landmarks_failed.txt").write_text("\n".join(f"{v}\t{e}" for v, e in failed))
        print("first failures:")
        for v, e in failed[:3]:
            print(f"  {v}: {e}")
    print(f"finished. failed: {len(failed)}. index: {index}. features per frame: {N_FEATURES}")


if __name__ == "__main__":
    main()
