"""Parity fixture for the web port of the context model: Python's own re-ranked top five for sample inputs.

  python -m src.make_context_fixture
"""
from __future__ import annotations

import json

import numpy as np

from .context import ROOT, SCENARIOS, BigramLM, rerank, softmax
from .export_context import build_context

FIXTURE = ROOT / "web" / "src" / "tests" / "fixtures" / "context_parity.json"


def build_fixture(seed: int = 3) -> dict:
    ctx = build_context(ROOT / "data", ROOT / "data" / "vocab" / "vocab.json", 1.0, 1.0)
    signs = json.loads((ROOT / "data" / "vocab" / "vocab.json").read_text(encoding="utf-8"))["signs"]
    classes = sorted(s["gloss"] for s in signs)
    rng = np.random.default_rng(seed)
    cases = []
    for sc in SCENARIOS:
        c = ctx["scenarios"][sc]
        lm = BigramLM([p["gloss"] for p in c["phrases"]], set(c["vocab"]))
        in_sc = np.array([g in set(c["vocab"]) for g in classes])
        words = [g for g in c["vocab"] if g in lm.uni]
        for prev in (None, words[0], words[len(words) // 2], "NOT_A_WORD"):
            probs = rng.dirichlet(np.full(len(classes), 0.3))
            for w, pen in ((1.0, 1.0), (0.0, 0.0), (0.5, 2.0)):
                s = rerank(probs, lm.log_probs(classes, prev), in_sc, w, pen)
                p = softmax(s)
                top = np.argsort(-s)[:5]
                cases.append({"scenario": sc, "prev": prev, "w": w, "penalty": pen,
                              "probs": np.round(probs, 8).tolist(),
                              "top": [[classes[i], round(float(p[i]), 6)] for i in top]})
    return {"context": ctx, "classes": classes, "cases": cases}


def main() -> None:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(build_fixture(), separators=(",", ":")))
    print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()
