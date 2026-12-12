"""Build train/val/test splits for the extracted videos.

  python -m src.make_splits --mode official      # WLASL's own split
  python -m src.make_splits --mode stratified    # per-sign split we control (seeded)

Writes data/processed/splits_<mode>.csv and prints coverage. Neither mode separates signers
(WLASL has 119 signers and the same signer appears in several splits), so accuracy here is for
KNOWN signers; the usability study with new people is the test for unseen signers.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WLASL = Path(r"D:\datasets\WLASL\start_kit\WLASL_v0.3.json")


def load_wlasl(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {i["video_id"]: {"split": i["split"], "signer": i["signer_id"], "source": i["source"]}
            for g in data for i in g["instances"]}


def stratified_counts(n: int) -> tuple[int, int]:
    """(val, test) videos for a sign with n videos: about 15% each, at least 3 stay for training."""
    if n < 4:
        return 0, 0
    test = max(1, round(0.15 * n))
    val = max(1, round(0.15 * n)) if n >= 5 else 0
    return val, test


def assign_splits(rows: list[dict], meta: dict[str, dict], mode: str, seed: int = 42) -> list[dict]:
    out = []
    if mode == "official":
        for r in rows:
            m = meta.get(r["video_id"])
            if m is None:
                raise KeyError(f"video {r['video_id']} is not in the WLASL json")
            out.append({**r, "split": m["split"]})
        return out
    by_sign = defaultdict(list)
    for r in rows:
        by_sign[r["gloss"]].append(r)
    rng = random.Random(seed)
    for gloss in sorted(by_sign):
        items = sorted(by_sign[gloss], key=lambda r: r["video_id"])
        rng.shuffle(items)
        val, test = stratified_counts(len(items))
        for k, r in enumerate(items):
            out.append({**r, "split": "test" if k < test else "val" if k < test + val else "train"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["official", "stratified"], required=True)
    ap.add_argument("--index", type=Path, default=ROOT / "data" / "processed" / "landmarks_index.csv")
    ap.add_argument("--wlasl", type=Path, default=DEFAULT_WLASL)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.index, newline="", encoding="utf-8") as f:
        rows = [{"video_id": r["video_id"], "gloss": r["our_gloss"]} for r in csv.DictReader(f)]
    meta = load_wlasl(args.wlasl)
    out = assign_splits(rows, meta, args.mode, args.seed)
    for r in out:
        m = meta.get(r["video_id"], {})
        r["signer_id"], r["source"] = m.get("signer", ""), m.get("source", "")

    dest = args.index.parent / f"splits_{args.mode}.csv"
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "gloss", "split", "signer_id", "source"])
        w.writeheader()
        w.writerows(out)

    n = Counter(r["split"] for r in out)
    print(f"mode {args.mode}: {len(out)} videos -> train {n['train']}, val {n['val']}, test {n['test']}")
    per = defaultdict(Counter)
    for r in out:
        per[r["gloss"]][r["split"]] += 1
    signs = len(per)
    for s in ("train", "val", "test"):
        print(f"signs with no {s} video: {sum(1 for g in per if per[g][s] == 0)} of {signs}")
    tr = sorted(per[g]["train"] for g in per)
    print(f"training videos per sign: min {tr[0]}, median {tr[len(tr) // 2]}, max {tr[-1]}")
    signer_train = {r["signer_id"] for r in out if r["split"] == "train" and r["signer_id"] != ""}
    test = [r for r in out if r["split"] == "test" and r["signer_id"] != ""]
    if test:
        seen = sum(r["signer_id"] in signer_train for r in test) / len(test)
        print(f"test videos whose signer also appears in training: {seen:.0%}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
