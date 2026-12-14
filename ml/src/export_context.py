"""Export the context model for the web app: word counts for the sentence model, the words of each
scenario, the phrase library (for English translation), and the strengths chosen on validation.

  python -m src.export_context            # reads ml/checkpoints/context_params.json if it exists

Writes web/public/models/context.json. The final model uses ALL phrases (the leave-one-out was only
for the honest measurement).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .context import ROOT, SCENARIOS, BigramLM, load_phrases, scenario_vocab

DEFAULT_W, DEFAULT_PENALTY = 1.0, 1.0  # what context_eval chose on validation (12 Dec 2026 run)


def build_context(data_dir: Path, vocab_json: Path, w: float, penalty: float) -> dict:
    out = {"w": w, "penalty": penalty, "scenarios": {}}
    for sc in SCENARIOS:
        phrases_raw = json.loads((data_dir / "phrases" / f"{sc}.json").read_text(encoding="utf-8"))["phrases"]
        vocab = scenario_vocab(vocab_json, sc)
        lm = BigramLM(load_phrases(data_dir, sc), vocab)
        out["scenarios"][sc] = {
            "vocab": sorted(vocab),
            "alpha": lm.alpha, "lam": lm.lam, "size": lm.size,
            "uni": dict(sorted(lm.uni.items())),
            "bi": {prev: dict(sorted(c.items())) for prev, c in sorted(lm.bi.items())},
            "phrases": [{"gloss": p["gloss"], "english": p["english"], "question": bool(p["is_question"])} for p in phrases_raw],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "models" / "context.json")
    ap.add_argument("--params", type=Path, default=ROOT / "ml" / "checkpoints" / "context_params.json")
    args = ap.parse_args()
    w, penalty = DEFAULT_W, DEFAULT_PENALTY
    if args.params.exists():
        p = json.loads(args.params.read_text(encoding="utf-8"))
        w, penalty = float(p["w"]), float(p["penalty"])
    ctx = build_context(ROOT / "data", ROOT / "data" / "vocab" / "vocab.json", w, penalty)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ctx, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} (w {w}, penalty {penalty}, {args.out.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()
