"""Check that every video listed in manifest.csv exists on disk, and recount videos per sign.

  python scripts/check_videos.py [--dir D:\\datasets\\wlasl_hf]

Writes missing.txt (one repo path per line) so a re-download can be targeted.
"""
import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\datasets\wlasl_hf")
    d = Path(ap.parse_args().dir)
    with open(d / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = {r["filepath"] for r in rows}
    ok, missing = set(), []
    for p in sorted(paths):
        f = d / p
        (ok.add(p) if f.is_file() and f.stat().st_size > 0 else missing.append(p))
    print(f"listed {len(paths)} | on disk {len(ok)} | missing or empty {len(missing)}")
    (d / "missing.txt").write_text("\n".join(missing), encoding="utf-8")
    if missing:
        by_sign = Counter(r["our_gloss"] for r in rows if r["filepath"] in set(missing))
        print("missing by sign:", dict(by_sign))
        print("first missing paths:", missing[:5])

    per = Counter(r["our_gloss"] for r in rows if r["filepath"] in ok)
    nums = list(per.values())
    print(f"\nsigns with at least 1 usable video: {len(per)}")
    print(f"videos per sign: min {min(nums)}, median {statistics.median(nums)}, max {max(nums)}")
    print(f"usable videos in total: {sum(nums)}")
    low = sorted((n, g) for g, n in per.items() if n < 5)
    print(f"signs with under 5 usable videos ({len(low)}):", " ".join(f"{g}({n})" for n, g in low))


if __name__ == "__main__":
    main()
