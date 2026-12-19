"""Measure what "focus on phrase words" gains, on phrases built from held-out clips.

  python -m src.focus_eval --name cnn_live

Same set-up as context_eval (one clip per word drawn 30 times, previous words taken as confirmed, strengths
chosen on VALIDATION then measured once on TEST), with three ways of choosing the allowed words:

  baseline  the setting's broad vocabulary, penalty 1.0 (what the page did before the focus option)
  focus-loo only words found in the OTHER phrases of the setting. The phrase under test is left out, so a word that
            appears only in that phrase is penalised. This measures a NEW sentence made of known words.
  focus-all every word of all the setting's phrases, including the phrase under test. This is the demo situation
            (the user signs phrases from the library) and is optimistic for anything else.

Writes ml/checkpoints/focus_params.json; export_context.py copies its focus penalty into context.json.
"""
from __future__ import annotations

import argparse
import json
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
from .context_eval import DRAWS, build_items, grouped, model_probs, pooled

FOCUS_PENALTY_GRID = (1.0, 2.0, 4.0, 8.0)
W, BASE_PENALTY = 1.0, 1.0  # the context strengths chosen earlier on validation


def evaluate_focus(probs_by_gloss, classes, phrases, vocab, mode: str, focus_penalty: float,
                   w: float = W, penalty: float = BASE_PENALTY, draws: int = DRAWS, seed: int = 0) -> dict:
    """mode: 'baseline' | 'loo' | 'all'. Returns the same keys as context_eval.evaluate."""
    if mode not in ("baseline", "loo", "all"):
        raise ValueError(mode)
    items = build_items(probs_by_gloss, phrases, classes)
    rng = np.random.default_rng(seed)
    base_mask = np.array([g in vocab for g in classes])
    all_words = {g for p in phrases for g in p}
    word1 = word5 = words = ph1 = ph5 = 0
    for idx, phrase in items:
        others = [p for j, p in enumerate(phrases) if j != idx]
        lm = BigramLM(others, vocab)
        if mode == "baseline":
            mask, pen = base_mask, penalty
        else:
            allowed = all_words if mode == "all" else {g for p in others for g in p}
            mask, pen = np.array([g in allowed for g in classes]), focus_penalty
        for _ in range(draws):
            clips = [probs_by_gloss[g][rng.integers(len(probs_by_gloss[g]))] for g in phrase]
            ranks = score_phrase(clips, phrase, classes, lm, mask, w, pen)
            word1 += sum(r == 1 for r in ranks)
            word5 += sum(1 <= r <= 5 for r in ranks)
            words += len(ranks)
            ph1 += all(r == 1 for r in ranks)
            ph5 += all(1 <= r <= 5 for r in ranks)
    n = len(items) * draws
    return {"phrases": len(items), "word_top1": word1 / max(1, words), "word_top5": word5 / max(1, words),
            "phrase_top1": ph1 / max(1, n), "phrase_top5": ph5 / max(1, n)}


def run_all(probs_by_gloss, classes, data_dir, vocab_json, mode, focus_penalty, seed=0) -> dict:
    return {sc: evaluate_focus(probs_by_gloss, classes, load_phrases(data_dir, sc), scenario_vocab(vocab_json, sc),
                               mode, focus_penalty, seed=seed) for sc in SCENARIOS}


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

    print("choosing the focus strength on the validation clips (leave-one-out version) ...", flush=True)
    val = {fp: pooled(list(run_all(split_probs["val"], classes, data_dir, vocab_json, "loo", fp).values()))["word_top1"]
           for fp in FOCUS_PENALTY_GRID}
    best = max(val, key=lambda k: (val[k], -k))  # on a tie, the gentler setting

    phrases_total = sum(len(load_phrases(data_dir, sc)) for sc in SCENARIOS)
    print(f"\nTEST clips, {len(classes)} signs, model {args.name}, frame step {args.k}, focus penalty {best} (chosen on validation)")
    print(f"{'':<44}{'word top-1':>11}{'word top-5':>11}{'phrase top-1':>13}{'phrase top-5':>13}")
    rows = {}
    for label, mode in (("baseline (broad setting vocabulary)", "baseline"),
                        ("focus, new sentence (leave-one-out)", "loo"),
                        ("focus, library phrase (demo setting)", "all")):
        tot = pooled(list(run_all(split_probs["test"], classes, data_dir, vocab_json, mode, best).values()))
        rows[label] = tot
        print(f"{label:<44}{tot['word_top1']:>11.1%}{tot['word_top5']:>11.1%}{tot['phrase_top1']:>13.1%}{tot['phrase_top5']:>13.1%}")
    print(f"({rows['baseline (broad setting vocabulary)']['phrases']} testable phrases of {phrases_total}; phrase = every word right; "
          "previous words taken as confirmed)")
    out = ckpt_dir / "focus_params.json"
    out.write_text(json.dumps({"model": args.name, "focus_penalty": best, "validation_word_top1": val, "results": rows}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
