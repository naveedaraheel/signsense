"""Inspect samples.json from the Hugging Face WLASL copy and compare with our vocabulary.

  python scripts/hf_inspect.py [--dir D:\\datasets\\wlasl_hf]

Prints the file's structure, how many videos each of our signs has, and writes manifest.csv.
"""
import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def label_of(v):  # a FiftyOne Classification looks like {"_cls": "Classification", "label": "book"}
    return v["label"] if isinstance(v, dict) and isinstance(v.get("label"), str) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\datasets\wlasl_hf")
    args = ap.parse_args()
    d = Path(args.dir)
    raw = json.loads((d / "samples.json").read_text(encoding="utf-8"))
    samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
    print(f"samples: {len(samples)}")
    first = samples[0]
    print("fields in first sample:", list(first.keys()))
    print("first filepaths:", [s.get("filepath") for s in samples[:3]])

    field = next((k for k, v in first.items() if label_of(v) is not None), None)
    if field is None:
        print("\nCould not find a label field. Copy the 'fields in first sample' line above and send it to me.")
        return
    print(f"label field: {field!r}; example label: {label_of(first[field])!r}")
    tags = Counter(t for s in samples for t in s.get("tags", []))
    print("tags (may hold train/val/test):", dict(tags) or "none")

    by_label = Counter(label_of(s[field]).lower() for s in samples if label_of(s.get(field)))
    print(f"distinct labels: {len(by_label)}")

    vocab = json.loads((ROOT / "data/vocab/vocab.json").read_text(encoding="utf-8"))["signs"]
    rows = [(s["gloss"], s.get("wlasl_gloss", s["gloss"].lower().replace("_", " ")), s.get("wlasl_instances", 0)) for s in vocab]
    have = [(g, w, by_label.get(w, 0), listed) for g, w, listed in rows]
    present = [h for h in have if h[2] > 0]
    nums = [h[2] for h in present]
    print(f"\nOur signs with at least 1 video in this copy: {len(present)} of {len(have)}")
    if nums:
        print(f"videos per sign: min {min(nums)}, median {statistics.median(nums)}, max {max(nums)}")
        print(f"fewer than 5 videos: {sum(n < 5 for n in nums)}; 5-9: {sum(5 <= n < 10 for n in nums)}; 10+: {sum(n >= 10 for n in nums)}")
    lost = [h[0] for h in have if h[3] > 0 and h[2] == 0]
    print(f"In the WLASL list but NOT in this copy ({len(lost)}): {' '.join(lost)}")
    low = [f"{h[0]}({h[2]})" for h in present if h[2] < 5]
    print(f"Present but under 5 videos ({len(low)}): {' '.join(low)}")

    wanted = {w: g for g, w, _ in rows}
    with open(d / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["our_gloss", "wlasl_gloss", "filepath", "tags"])
        for s in samples:
            lab = (label_of(s.get(field)) or "").lower()
            if lab in wanted:
                w.writerow([wanted[lab], lab, s.get("filepath", ""), "|".join(s.get("tags", []))])
    print(f"\nWrote {d / 'manifest.csv'}")


if __name__ == "__main__":
    main()
