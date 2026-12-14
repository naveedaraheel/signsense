import numpy as np
import pytest

from src.context import BigramLM, rank_of, rerank, score_phrase, softmax
from src.context_eval import evaluate, pooled

CLASSES = ["ME", "NEED", "DOCTOR", "WATER", "BANK"]


def test_language_model_prefers_seen_followers_and_is_a_distribution() -> None:
    vocab = set(CLASSES)
    lm = BigramLM([["ME", "NEED", "DOCTOR"], ["ME", "NEED", "WATER"]], vocab)
    assert lm.prob("NEED", "ME") > lm.prob("BANK", "ME")
    assert lm.prob("ME", None) > lm.prob("DOCTOR", None)  # phrases start with ME
    for prev in (None, "ME", "NEED", "WATER"):
        assert sum(lm.prob(g, prev) for g in CLASSES) == pytest.approx(1.0, abs=0.05)


def test_rerank_uses_scenario_and_previous_word() -> None:
    vocab = {"ME", "NEED", "DOCTOR", "WATER"}  # BANK is outside the scenario
    lm = BigramLM([["ME", "NEED", "DOCTOR"]] * 3, vocab)
    in_sc = np.array([g in vocab for g in CLASSES])
    probs = np.array([0.05, 0.05, 0.2, 0.2, 0.5])  # the classifier wrongly prefers BANK
    plain = rerank(probs, lm.log_probs(CLASSES, "NEED"), in_sc, 0.0, 0.0)
    assert rank_of(plain, CLASSES, "DOCTOR") == 3
    ctx = rerank(probs, lm.log_probs(CLASSES, "NEED"), in_sc, 1.0, 3.0)
    assert rank_of(ctx, CLASSES, "DOCTOR") == 1 and rank_of(ctx, CLASSES, "BANK") == 5
    assert softmax(ctx).sum() == pytest.approx(1.0)
    assert rank_of(ctx, CLASSES, "NOT_A_CLASS") == 0


def test_context_improves_ranks_on_synthetic_phrases() -> None:
    rng = np.random.default_rng(0)
    vocab = set(CLASSES)
    phrases = [["ME", "NEED", "DOCTOR"], ["ME", "NEED", "WATER"], ["ME", "NEED", "DOCTOR"], ["ME", "NEED", "WATER"]]
    # noisy classifier: right sign gets 0.3, a random wrong one gets 0.35
    def noisy(true: str) -> np.ndarray:
        p = np.full(len(CLASSES), 0.05)
        p[CLASSES.index(true)] = 0.3
        p[rng.choice([i for i, g in enumerate(CLASSES) if g != true])] = 0.35
        return p / p.sum()
    probs = {g: np.stack([noisy(g) for _ in range(6)]) for g in CLASSES}
    base = evaluate(probs, CLASSES, "x", phrases, vocab, 0.0, 0.0, draws=20)
    ctx = evaluate(probs, CLASSES, "x", phrases, vocab, 1.0, 0.0, draws=20)
    assert ctx["word_top1"] > base["word_top1"]
    assert 0 <= base["phrase_top1"] <= 1 and ctx["phrases"] == 4


def test_phrases_with_untestable_words_are_skipped_and_pooling_weights_by_phrases() -> None:
    probs = {"ME": np.full((2, len(CLASSES)), 0.2)}
    r = evaluate(probs, CLASSES, "x", [["ME", "NEED"], ["ME"]], set(CLASSES), 0.0, 0.0, draws=3)
    assert r["phrases"] == 1  # NEED has no clips
    a = {"phrases": 1, "word_top1": 1.0, "word_top5": 1.0, "phrase_top1": 1.0, "phrase_top5": 1.0}
    b = {"phrases": 3, "word_top1": 0.0, "word_top5": 0.0, "phrase_top1": 0.0, "phrase_top5": 0.0}
    assert pooled([a, b])["word_top1"] == pytest.approx(0.25)


def test_score_phrase_teacher_forces_the_true_previous_word() -> None:
    lm = BigramLM([["ME", "NEED"]] * 3, set(CLASSES))
    in_sc = np.ones(len(CLASSES), dtype=bool)
    clip = np.full(len(CLASSES), 0.2)
    ranks = score_phrase([clip, clip], ["ME", "NEED"], CLASSES, lm, in_sc, 1.0, 0.0)
    assert ranks == [1, 1]  # equal classifier scores, so the sentence model decides
