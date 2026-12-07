"""Build data/vocab/vocab.json and en_to_gloss.json from scripts/vocab_source.py.

Usage:
  python scripts/make_vocab.py                      # draft build, NOT verified against WLASL
  python scripts/make_vocab.py --wlasl WLASL_v0.3.json [--drop-missing]

With --wlasl each sign gets `wlasl_instances` (video count) and `needs_recording`
(True when WLASL has no/few videos). Nothing is invented: counts come from the file.
"""
import argparse
import json
import re
from pathlib import Path

from vocab_source import ALL, DROPPED_WORDS, GROUPS, SYNONYMS, WLASL_ALIASES

ROOT = Path(__file__).resolve().parents[1]
MIN_INSTANCES = 8  # first guess; WLASL lists 7+ per gloss, real downloadable counts come later


def build_signs() -> list[dict]:
    signs: dict[str, dict] = {}
    for category, scenarios, words in GROUPS:
        for gloss in words.split():
            if gloss in signs:
                merged = set(signs[gloss]["scenarios"]) | set(scenarios)
                signs[gloss]["scenarios"] = [s for s in ALL if s in merged]
            else:
                signs[gloss] = {"gloss": gloss, "category": category, "scenarios": list(scenarios)}
    out = list(signs.values())
    for i, s in enumerate(out):
        s["id"] = i
    return out


def load_wlasl(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {e["gloss"].lower().strip(): len(e.get("instances", [])) for e in data}


def build_en_to_gloss(signs: list[dict]) -> dict:
    mapping: dict[str, list[str]] = {s["gloss"].lower().replace("_", " "): [s["gloss"]] for s in signs}
    known = {s["gloss"] for s in signs}
    for phrase, glosses in SYNONYMS.items():
        assert all(g in known for g in glosses), f"synonym {phrase!r} uses unknown gloss"
        mapping[phrase] = glosses
    return {"dropped_words": sorted(DROPPED_WORDS), "map": dict(sorted(mapping.items()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wlasl", type=Path)
    ap.add_argument("--drop-missing", action="store_true")
    args = ap.parse_args()

    signs = build_signs()
    verified = False
    if args.wlasl:
        counts = load_wlasl(args.wlasl)
        verified = True
        for s in signs:
            s["wlasl_gloss"] = WLASL_ALIASES.get(s["gloss"], s["gloss"].lower().replace("_", " "))
            n = counts.get(s["wlasl_gloss"], 0)
            s["wlasl_instances"] = n
            s["needs_recording"] = n < MIN_INSTANCES
        missing = [s["gloss"] for s in signs if s["wlasl_instances"] == 0]
        low = [s["gloss"] for s in signs if 0 < s["wlasl_instances"] < MIN_INSTANCES]
        print(f"Not in WLASL ({len(missing)}): {' '.join(missing)}")
        print(f"Few videos ({len(low)}): {' '.join(low)}")
        if args.drop_missing:
            signs = [s for s in signs if s["wlasl_instances"] > 0]
            for i, s in enumerate(signs):
                s["id"] = i

    vocab = {"version": 1, "wlasl_verified": verified, "count": len(signs),
             "note": "Draft word list; see data/README.md" if not verified else "Checked against WLASL",
             "signs": signs}
    (ROOT / "data/vocab/vocab.json").write_text(json.dumps(vocab, indent=1), encoding="utf-8")
    (ROOT / "data/vocab/en_to_gloss.json").write_text(
        json.dumps(build_en_to_gloss(signs), indent=1), encoding="utf-8")
    by_sc = {sc: sum(sc in s["scenarios"] for s in signs) for sc in ALL}
    print(f"Wrote {len(signs)} signs. Per scenario: {by_sc}")
    assert all(re.fullmatch(r"[A-Z0-9_]+", s["gloss"]) for s in signs)


if __name__ == "__main__":
    main()
