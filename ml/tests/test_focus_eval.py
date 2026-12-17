import numpy as np
import pytest

from src.context_eval import evaluate
from src.focus_eval import evaluate_focus

CLASSES = ["A", "B", "C", "D", "Z"]
# D appears in ONE phrase only; Z is a distractor that no phrase uses
PHRASES = [["A", "B"], ["A", "C"], ["D", "B"]]
VOCAB = set(CLASSES)


def clips(right_p: float = 0.4, z_p: float = 0.5) -> dict[str, np.ndarray]:
    out = {}
    for g in "ABCD":
        p = np.full(len(CLASSES), 0.01)
        p[CLASSES.index(g)] = right_p
        p[CLASSES.index("Z")] = z_p  # the distractor beats the right word on its own
        out[g] = np.stack([p / p.sum()] * 3)
    return out


def run(mode: str, **kw) -> dict:
    return evaluate_focus(clips(**kw), CLASSES, PHRASES, VOCAB, mode, focus_penalty=4.0, draws=5)


def test_baseline_mode_is_the_same_measurement_as_context_eval() -> None:
    ref = evaluate(clips(), CLASSES, "general", PHRASES, VOCAB, 1.0, 1.0, draws=5, seed=0)
    got = run("baseline")
    for k in ("word_top1", "word_top5", "phrase_top1", "phrase_top5", "phrases"):
        assert got[k] == pytest.approx(ref[k])


def test_library_phrase_mode_allows_the_words_of_the_phrase_under_test() -> None:
    # D occurs only in ["D","B"]. Leaving that phrase out, D is unknown and stays wrong; with the phrase in, it is right.
    assert run("all")["word_top1"] == pytest.approx(1.0)
    assert run("loo")["word_top1"] == pytest.approx(4 / 6, abs=0.02)
    assert run("all")["word_top1"] >= run("loo")["word_top1"]


def test_distractor_outside_every_phrase_is_pushed_down_in_library_mode() -> None:
    assert run("all")["word_top1"] > run("baseline")["word_top1"]


def test_results_are_proportions() -> None:
    for mode in ("baseline", "loo", "all"):
        r = run(mode)
        assert all(0.0 <= r[k] <= 1.0 for k in ("word_top1", "word_top5", "phrase_top1", "phrase_top5"))
        assert r["word_top5"] >= r["word_top1"] and r["phrase_top5"] >= r["phrase_top1"]


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        run("everything")
