"""Download the Voxel51/WLASL copy of WLASL from Hugging Face (no FiftyOne needed).

  python scripts/hf_download.py --small     # labels only (a few MB): do this first
  python scripts/hf_download.py --vocab-videos [--dry-run]   # only videos of OUR signs (about 1 GB)
  python scripts/hf_download.py --videos    # every video in data/ (about 5.5 GB; usually not needed)

--vocab-videos reads manifest.csv, which hf_inspect.py writes next to the labels.

Everything goes to D:\\datasets\\wlasl_hf (override with --out). The Hugging Face cache is also put
on D so nothing large lands on C. Terms: academic and computational use only (C-UDA); never commit.
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\hf_cache")  # must be set before importing huggingface_hub

from huggingface_hub import snapshot_download  # noqa: E402

REPO = "Voxel51/WLASL"
SMALL = ["samples.json", "metadata.json", "fiftyone.yml", "README.md"]
VIDEOS = ["data/*", "data/**/*"]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--small", action="store_true")
    g.add_argument("--videos", action="store_true")
    g.add_argument("--vocab-videos", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only count files, download nothing")
    ap.add_argument("--out", default=r"D:\datasets\wlasl_hf")
    args = ap.parse_args()
    if args.small:
        patterns, what = SMALL, "labels only"
    elif args.videos:
        patterns, what = VIDEOS, "ALL videos"
    else:
        manifest = Path(args.out) / "manifest.csv"
        if not manifest.exists():
            raise SystemExit(f"{manifest} not found. Run scripts/hf_inspect.py first.")
        with open(manifest, newline="", encoding="utf-8") as f:
            patterns = sorted({row["filepath"] for row in csv.DictReader(f) if row["filepath"]})
        what = f"{len(patterns)} videos of our signs"
    if args.dry_run:
        print(f"Dry run: would download {what} to {args.out}. Nothing downloaded.")
        return
    print(f"Downloading {what} to {args.out} ...")
    path = snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=args.out, allow_patterns=patterns)
    print("Done:", path)


if __name__ == "__main__":
    main()
