"""Build the avatar clip library (FR-17): one short skeleton clip per sign, as web/public/clips/clips.json.

For each sign the best-tracked WLASL video is used (hands seen often, few gaps, body visible).
Signs the dataset has too little video of can be filled from your own recordings (the file that the
page's "Download my recordings" button writes): --user-clips file.json.

A clip is 32 frames of the upper body and both hands, centred on the shoulders and measured in
shoulder widths (the same normalisation the model uses), stored as whole numbers (1/100 of a shoulder
width) to keep the file small. Face points are left out: the avatar draws a simple head.

  python -m src.make_avatar_clips [--user-clips my.json ...]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .features import active_span, fill_short_gaps, normalise, resample
from .landmark_spec import N_FRAMES
from .user_clips import load_user_clips

ROOT = Path(__file__).resolve().parents[2]
SCALE = 100  # stored value = round(shoulder widths x 100)
MIN_HAND_RATIO, MIN_POSE_RATIO = 0.5, 0.8
SOURCE_FPS = 25  # WLASL videos
MS_RANGE = (700, 2500)  # keep every clip long enough to follow and short enough not to drag
USER_MS = 1400


def quality_score(row: dict) -> float:
    """Higher is better. NaN gap rate (no hand seen) counts as worst."""
    gap = float(row["gap_rate"]) if row["gap_rate"] not in ("", "nan") else 1.0
    return float(row["hand_ratio"]) - 2 * gap + float(row["pose_ratio"])


def pick_best(rows: list[dict]) -> dict | None:
    ok = [r for r in rows if float(r["hand_ratio"]) >= MIN_HAND_RATIO and float(r["pose_ratio"]) >= MIN_POSE_RATIO]
    return max(ok, key=quality_score) if ok else None


def smooth(x: np.ndarray, present: np.ndarray) -> np.ndarray:
    """[1 2 1]/4 smoothing over time using only frames where the hand is present (x: (T, ...), present: (T,))."""
    flat, w = x.reshape(len(x), -1), present.astype(np.float32)
    k = np.array([0.25, 0.5, 0.25], np.float32)
    num = np.stack([np.convolve(flat[:, j] * w, k, "same") for j in range(flat.shape[1])], 1)
    den = np.convolve(w, k, "same")[:, None]
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).reshape(x.shape)
    return out * present.reshape((-1,) + (1,) * (x.ndim - 1))


def _pack(hands: np.ndarray, pose: np.ndarray, present: np.ndarray, ms: int) -> dict:
    """hands (32,2,21,2), pose (32,7,2), present (32,2) -> JSON-ready clip."""
    q = lambda a: np.rint(a * SCALE).astype(int).clip(-32000, 32000).ravel().tolist()
    return {"ms": int(ms), "hands": q(hands), "pose": q(pose), "present": (present > 0.5).astype(int).ravel().tolist()}


def clip_from_raw(hands: np.ndarray, pose: np.ndarray, face: np.ndarray) -> dict:
    """hands (T,2,21,3), pose (T,7,3), face (T,25,3), NaN where not detected."""
    h = hands.copy()
    present = ~np.isnan(h[:, :, 0, 0])
    for s in range(2):
        h[:, s], present[:, s] = fill_short_gaps(h[:, s], present[:, s])
    h, p, _ = normalise(h, pose, face)
    lo, hi = active_span(present.any(axis=1))
    h, p, pr = h[lo : hi + 1, :, :, :2], p[lo : hi + 1, :, :2], present[lo : hi + 1]
    p = np.where(np.isnan(p), np.nanmean(p, axis=0, keepdims=True), p)  # a missed body frame reuses the average pose
    p = np.nan_to_num(p, nan=0.0)
    h = np.nan_to_num(h, nan=0.0)
    flags = resample(pr.astype(np.float32), N_FRAMES)
    # resample only over frames where the hand was seen, so an absent hand does not drag points towards zero
    wt = pr.astype(np.float32)[:, :, None, None]
    num = resample((h * wt).reshape(len(h), -1), N_FRAMES).reshape(N_FRAMES, 2, 21, 2)
    h32 = num / np.maximum(flags, 1e-6)[:, :, None, None]
    p32 = resample(p.reshape(len(p), -1), N_FRAMES).reshape(N_FRAMES, 7, 2)
    for s in range(2):
        h32[:, s] = smooth(h32[:, s], flags[:, s] > 0.5)
    ms = int(np.clip((hi - lo + 1) * 1000 / SOURCE_FPS, *MS_RANGE))
    return _pack(h32, p32, flags, ms)


def clip_from_features(seq: np.ndarray) -> dict:
    """One taught example, (32, 224) model-input layout: 126 hand + 21 body + 75 face numbers, then 2 flags."""
    h = seq[:, :126].reshape(N_FRAMES, 2, 21, 3)[..., :2].copy()
    p = seq[:, 126:147].reshape(N_FRAMES, 7, 3)[..., :2]
    flags = seq[:, -2:]
    for s in range(2):
        h[:, s] = smooth(h[:, s], flags[:, s] > 0.5)
    return _pack(h, p, flags, USER_MS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", type=Path, default=ROOT / "data" / "processed" / "landmarks")
    ap.add_argument("--quality", type=Path, default=ROOT / "data" / "processed" / "quality.csv")
    ap.add_argument("--vocab", type=Path, default=ROOT / "data" / "vocab" / "vocab.json")
    ap.add_argument("--user-clips", type=Path, nargs="*", default=[], help="files from 'Download my recordings'")
    ap.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "clips" / "clips.json")
    args = ap.parse_args()

    with args.quality.open(encoding="utf-8") as f:
        by_gloss: dict[str, list[dict]] = {}
        for r in csv.DictReader(f):
            by_gloss.setdefault(r["gloss"], []).append(r)
    vocab = [s["gloss"] for s in json.loads(args.vocab.read_text(encoding="utf-8"))["signs"]]

    clips: dict[str, dict] = {}
    for g in vocab:
        best = pick_best(by_gloss.get(g, []))
        if best is None:
            continue
        with np.load(args.landmarks / f"{best['video_id']}.npz") as z:
            clips[g] = {**clip_from_raw(z["hands"], z["pose"], z["face"]), "src": best["video_id"]}
    from_data = len(clips)

    from_user = 0
    if args.user_clips:
        x, glosses = load_user_clips([str(p) for p in args.user_clips])
        for seq, g in zip(x, glosses):  # the first recording of each word the dataset could not cover
            if g in vocab and g not in clips:
                clips[g] = {**clip_from_features(seq), "src": "user"}
                from_user += 1

    out = {"version": 1, "frames": N_FRAMES, "scale": SCALE, "clips": clips}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    missing = [g for g in vocab if g not in clips]
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB): {from_data} signs from the dataset, {from_user} from your recordings")
    print(f"no clip for {len(missing)} of {len(vocab)} signs: {', '.join(missing[:40])}{' ...' if len(missing) > 40 else ''}")


if __name__ == "__main__":
    main()
