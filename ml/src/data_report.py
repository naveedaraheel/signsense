"""Quality report for the extracted landmarks.

  python -m src.data_report [--landmarks data/processed/landmarks]

Writes data/processed/quality.csv (one row per video) and prints a summary.
"gap rate" = share of frames with NO hand detected between the first and last frame where a hand
was seen. High values mean the hand tracker lost the hands in the middle of a sign.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def quality_stats(hands: np.ndarray, pose: np.ndarray, face: np.ndarray) -> dict:
    """hands (T,2,21,3), pose (T,7,3), face (T,25,3); NaN = not detected."""
    slot = ~np.isnan(hands[:, :, 0, 0])  # (T, 2) which hand slots were found
    any_hand = slot.any(axis=1)
    gap = float("nan")
    if any_hand.any():
        first, last = np.flatnonzero(any_hand)[[0, -1]]
        gap = float(1.0 - any_hand[first : last + 1].mean())
    return {
        "frames": int(hands.shape[0]),
        "hand_ratio": float(any_hand.mean()),
        "two_hands_ratio": float(slot.all(axis=1).sum() / any_hand.sum()) if any_hand.any() else 0.0,
        "gap_rate": gap,
        "pose_ratio": float((~np.isnan(pose[:, 0, 0])).mean()),
        "face_ratio": float((~np.isnan(face[:, 0, 0])).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", type=Path, default=ROOT / "data" / "processed" / "landmarks")
    d = ap.parse_args().landmarks
    rows = []
    for p in sorted(d.glob("*.npz")):
        with np.load(p) as z:
            q = quality_stats(z["hands"], z["pose"], z["face"])
            rows.append({"video_id": p.stem, "gloss": str(z["gloss"]), **q})
    if not rows:
        raise SystemExit(f"no .npz files in {d}")
    out = d.parent / "quality.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    pct = lambda a, q: float(np.nanpercentile(a, q))
    print(f"videos: {len(rows)}   frames per video: median {np.median(col('frames')):.0f}, "
          f"min {col('frames').min():.0f}, max {col('frames').max():.0f}")
    hr, gap = col("hand_ratio"), col("gap_rate")
    print(f"hand_ratio: 10th pct {pct(hr, 10):.2f}, median {pct(hr, 50):.2f}, 90th pct {pct(hr, 90):.2f}")
    print(f"videos with NO hand found at all: {int((hr == 0).sum())}; under 0.3: {int((hr < 0.3).sum())}")
    print(f"gap rate (hands lost mid-sign): median {pct(gap, 50):.2f}, 90th pct {pct(gap, 90):.2f}; "
          f"videos above 0.30: {int(np.nansum(gap > 0.3))}")
    print(f"body found in {col('pose_ratio').mean():.0%} of frames; face found in {col('face_ratio').mean():.0%}")
    print(f"both hands visible (when any hand is): {col('two_hands_ratio').mean():.0%} of frames")
    by = {}
    for r in rows:
        by.setdefault(r["gloss"], []).append(r["gap_rate"])
    worst = sorted(((np.nanmedian(v), g) for g, v in by.items() if not np.all(np.isnan(v))), reverse=True)[:12]
    print("signs with the highest median gap rate:", ", ".join(f"{g} {v:.2f}" for v, g in worst))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
