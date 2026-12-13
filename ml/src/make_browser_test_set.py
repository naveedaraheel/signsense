"""Copy a random sample of TEST-split videos into one folder, named SIGN__videoid.mp4.

  python -m src.make_browser_test_set [--count 60] [--seed 1] [--out D:\\datasets\\browser_test]

The browser test page reads the right answer from the file name, so nobody has to type labels.
Only videos from the held-out test split are used (the model never trained on them).
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pick_videos(rows: list[dict], paths: dict[str, str], count: int, seed: int) -> list[tuple[str, str, str]]:
    """(gloss, video_id, repo path) for a seeded random sample of test videos that exist on disk."""
    pool = sorted((r["gloss"], r["video_id"], paths[r["video_id"]])
                  for r in rows if r["split"] == "test" and r["video_id"] in paths)
    random.Random(seed).shuffle(pool)
    return pool[:count]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--videos", type=Path, default=Path(r"D:\datasets\wlasl_hf"))
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits_stratified.csv")
    ap.add_argument("--out", type=Path, default=Path(r"D:\datasets\browser_test"))
    args = ap.parse_args()

    with open(args.splits, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(args.videos / "manifest.csv", newline="", encoding="utf-8") as f:
        paths = {Path(r["filepath"]).stem: r["filepath"] for r in csv.DictReader(f)}

    chosen = pick_videos(rows, paths, args.count, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for gloss, vid, rel in chosen:
        shutil.copyfile(args.videos / rel, args.out / f"{gloss}__{vid}.mp4")
    print(f"copied {len(chosen)} test videos ({len({g for g, _, _ in chosen})} different signs) to {args.out}")


if __name__ == "__main__":
    main()
