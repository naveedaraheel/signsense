"""Measure what the scenario filter and the sentence model gain, on phrases built from held-out clips.

  python -m src.context_eval --name cnn_live

Phrases come from data/phrases/*.json. For each phrase we draw one clip per word from the split, 30 times
with different clips. The sentence model for a phrase is built WITHOUT that phrase (leave-one-out), so it cannot
memorise the answer. The two strengths are chosen on the VALIDATION split, then measured once on TEST.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .context import (
    ROOT,
    SCENARIOS,
    BigramLM,
    load_phrases,
    scenario_vocab,
    score_phrase,
)

W_GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
PENALTY_GRID = (0.0, 1.0, 2.0, 4.0)
DRAWS = 30


def build_items(probs_by_gloss: dict[str, np.ndarray], phrases: list[list[str]], classes: list[str]):
    """Phrases that can be tested: every word is a model class and has at least one clip in this split."""
    return [(i, p) for i, p in enumerate(phrases)
            if all(g in classes and len(probs_by_gloss.get(g, ())) > 0 for g in p)]


def evaluate(probs_by_gloss, classes, scenario, phrases, vocab, w, penalty, draws=DRAWS, seed=0) -> dict:
    """Mean word and phrase accuracy for one scenario and one setting."""
    in_scenario = np.array([g in vocab for g in classes])
    items = build_items(probs_by_gloss, phrases, classes)
    rng = np.random.default_rng(seed)
    word1 = word5 = words = ph1 = ph5 = 0
    for idx, phrase in items:
        lm = BigramLM([p for j, p in enumerate(phrases) if j != idx], vocab)  # leave this phrase out
        for _ in range(draws):
            clips = [probs_by_gloss[g][rng.integers(len(probs_by_gloss[g]))] for g in phrase]
            ranks = score_phrase(clips, phrase, classes, lm, in_scenario, w, penalty)
            word1 += sum(r == 1 for r in ranks)
            word5 += sum(1 <= r <= 5 for r in ranks)
            words += len(ranks)
            ph1 += all(r == 1 for r in ranks)
            ph5 += all(1 <= r <= 5 for r in ranks)
    n = len(items) * draws
    return {"phrases": len(items), "words": words // max(1, draws), "word_top1": word1 / max(1, words),
            "word_top5": word5 / max(1, words), "phrase_top1": ph1 / max(1, n), "phrase_top5": ph5 / max(1, n)}


def pooled(results: list[dict]) -> dict:
    tot = sum(r["phrases"] for r in results) or 1
    keys = ("word_top1", "word_top5", "phrase_top1", "phrase_top5")
    out = {k: sum(r[k] * r["phrases"] for r in results) / tot for k in keys}
    out["phrases"] = sum(r["phrases"] for r in results)
    return out


def run_all(probs_by_gloss, classes, data_dir, vocab_json, w, penalty, seed=0):
    out = {}
    for sc in SCENARIOS:
        out[sc] = evaluate(probs_by_gloss, classes, sc, load_phrases(data_dir, sc), scenario_vocab(vocab_json, sc), w, penalty, seed=seed)
    return out


def grouped(probs: np.ndarray, glosses: np.ndarray) -> dict[str, np.ndarray]:
    d = defaultdict(list)
    for p, g in zip(probs, glosses, strict=True):
        d[str(g)].append(p)
    return {g: np.stack(v) for g, v in d.items()}


def model_probs(name: str, ckpt_dir: Path, x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    import torch

    from .model import SignCNN

    ckpt = torch.load(ckpt_dir / f"{name}.pt", map_location="cpu", weights_only=False)
    model = SignCNN(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(x[i : i + 256])) for i in range(0, len(x), 256)])
    return torch.softmax(logits, dim=1).numpy(), ckpt["classes"]


def main() -> None:
    from .dataset import load_splits_at

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cnn_live")
    ap.add_argument("--k", type=int, default=3, help="frame-rate step; 3 is about the live speed")
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits_stratified.csv")
    ap.add_argument("--landmarks", type=Path, default=ROOT / "data" / "processed" / "landmarks")
    args = ap.parse_args()
    data_dir, vocab_json, ckpt_dir = ROOT / "data", ROOT / "data" / "vocab" / "vocab.json", ROOT / "ml" / "checkpoints"

    at = load_splits_at(args.splits, args.landmarks, args.k)
    split_probs = {}
    for s in ("val", "test"):
        p, classes = model_probs(args.name, ckpt_dir, at[s][0])
        split_probs[s] = grouped(p, at[s][1])

    print("tuning on the validation clips ...", flush=True)
    grid = {}
    for w, pen in itertools.product(W_GRID, PENALTY_GRID):
        grid[(w, pen)] = pooled(list(run_all(split_probs["val"], classes, data_dir, vocab_json, w, pen).values()))["word_top1"]
    best_w = max(((w, p) for (w, p) in grid if p == 0.0), key=lambda k: grid[k])[0]
    best_p = max(((w, p) for (w, p) in grid if w == 0.0), key=lambda k: grid[k])[1]
    best_both = max(grid, key=lambda k: grid[k])
    settings = {"no context": (0.0, 0.0), f"scenario words only (penalty {best_p})": (0.0, best_p),
                f"sentence model only (w {best_w})": (best_w, 0.0),
                f"both (w {best_both[0]}, penalty {best_both[1]})": best_both}

    print(f"\nTEST clips, {len(classes)} signs, model {args.name}, frame step {args.k}")
    print(f"{'':<38}{'word top-1':>11}{'word top-5':>11}{'phrase top-1':>13}{'phrase top-5':>13}")
    rows = {}
    for label, (w, pen) in settings.items():
        res = run_all(split_probs["test"], classes, data_dir, vocab_json, w, pen)
        tot = pooled(list(res.values()))
        rows[label] = {"w": w, "penalty": pen, "overall": tot, "by_scenario": res}
        print(f"{label:<38}{tot['word_top1']:>11.1%}{tot['word_top5']:>11.1%}{tot['phrase_top1']:>13.1%}{tot['phrase_top5']:>13.1%}")
    n = rows["no context"]["overall"]["phrases"]
    print(f"({n} testable phrases of 83; phrase = every word right; context uses the true previous words)")
    out = ckpt_dir / "context_params.json"
    out.write_text(json.dumps({"model": args.name, "w": best_both[0], "penalty": best_both[1],
                               "results": {k: v["overall"] for k, v in rows.items()}}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
