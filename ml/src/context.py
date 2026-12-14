"""Context awareness (PRD FR-9, FR-10): re-rank the model's candidates using the chosen scenario and
the words signed so far. Pure numpy, so the same maths can be ported to the browser.

score(candidate) = log p_model(candidate) + w * log P_phrases(candidate | previous word) - penalty * [not in scenario]
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

START = "<s>"
SCENARIOS = ("general", "clinic", "bank")
ROOT = Path(__file__).resolve().parents[2]


def load_phrases(data_dir: Path, scenario: str) -> list[list[str]]:
    d = json.loads((data_dir / "phrases" / f"{scenario}.json").read_text(encoding="utf-8"))
    return [p["gloss"] for p in d["phrases"]]


def scenario_vocab(vocab_json: Path, scenario: str) -> set[str]:
    signs = json.loads(vocab_json.read_text(encoding="utf-8"))["signs"]
    return {s["gloss"] for s in signs if scenario in s["scenarios"]}


class BigramLM:
    """P(word | previous word) from example phrases, smoothed and mixed with a plain word frequency."""

    def __init__(self, phrases: list[list[str]], vocab: set[str], alpha: float = 0.1, lam: float = 0.7):
        self.alpha, self.lam, self.size = alpha, lam, max(1, len(vocab))
        self.uni: Counter = Counter()
        self.bi: dict[str, Counter] = defaultdict(Counter)
        for phrase in phrases:
            prev = START
            for g in phrase:
                if g in vocab:
                    self.uni[g] += 1
                    self.bi[prev][g] += 1
                    prev = g
        self.total = sum(self.uni.values())
        self.ctx_total = {p: sum(c.values()) for p, c in self.bi.items()}

    def prob(self, gloss: str, prev: str | None) -> float:
        a, v = self.alpha, self.size
        p_uni = (self.uni[gloss] + a) / (self.total + a * v)
        ctx = START if prev is None else prev
        p_bi = (self.bi[ctx][gloss] + a) / (self.ctx_total.get(ctx, 0) + a * v) if ctx in self.bi else p_uni
        return self.lam * p_bi + (1 - self.lam) * p_uni

    def log_probs(self, classes: list[str], prev: str | None) -> np.ndarray:
        return np.log(np.array([self.prob(g, prev) for g in classes]))


def rerank(model_probs: np.ndarray, lm_logp: np.ndarray, in_scenario: np.ndarray, w: float, penalty: float) -> np.ndarray:
    """Context-adjusted scores (higher = better). model_probs are the classifier's probabilities."""
    return np.log(np.clip(model_probs, 1e-9, None)) + w * lm_logp - penalty * (~in_scenario)


def softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max())
    return e / e.sum()


def rank_of(scores: np.ndarray, classes: list[str], truth: str) -> int:
    """1 = best. 0 if the true sign is not a model class."""
    if truth not in classes:
        return 0
    order = np.argsort(-scores)
    return int(np.flatnonzero(order == classes.index(truth))[0]) + 1


def score_phrase(clip_probs: list[np.ndarray], phrase: list[str], classes: list[str], lm: BigramLM,
                 in_scenario: np.ndarray, w: float, penalty: float) -> list[int]:
    """Rank of the right sign at every word. The words before it are taken as confirmed (the user
    confirms each word in the app), so the previous word is the true one."""
    ranks, prev = [], None
    for probs, truth in zip(clip_probs, phrase, strict=True):
        s = rerank(probs, lm.log_probs(classes, prev), in_scenario, w, penalty)
        ranks.append(rank_of(s, classes, truth))
        prev = truth
    return ranks
