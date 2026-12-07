"""Consistency checks for the vocabulary and phrase lists (PRD Sections 5, 10.3, 10.4)."""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
SCENARIOS = ["general", "clinic", "bank"]


def _vocab() -> dict:
    return json.loads((DATA / "vocab" / "vocab.json").read_text(encoding="utf-8"))


def test_vocab_size_is_about_300() -> None:
    v = _vocab()
    assert 270 <= len(v["signs"]) <= 330
    assert v["count"] == len(v["signs"])


def test_vocab_entries_are_valid_and_unique() -> None:
    signs = _vocab()["signs"]
    glosses = [s["gloss"] for s in signs]
    assert len(set(glosses)) == len(glosses)
    assert [s["id"] for s in signs] == list(range(len(signs)))
    for s in signs:
        assert re.fullmatch(r"[A-Z0-9_]+", s["gloss"])
        assert s["scenarios"] and set(s["scenarios"]) <= set(SCENARIOS)


def test_phrases_only_use_vocab_available_in_their_scenario() -> None:
    signs = {s["gloss"]: set(s["scenarios"]) for s in _vocab()["signs"]}
    for sc in SCENARIOS:
        phrases = json.loads((DATA / "phrases" / f"{sc}.json").read_text(encoding="utf-8"))["phrases"]
        assert len(phrases) >= 20
        for p in phrases:
            for g in p["gloss"]:
                assert g in signs, f"{g!r} (phrase {p['english']!r}) missing from vocab"
                assert sc in signs[g], f"{g!r} not available in scenario {sc}"
            assert p["english"].strip()


def test_en_to_gloss_targets_exist() -> None:
    known = {s["gloss"] for s in _vocab()["signs"]}
    m = json.loads((DATA / "vocab" / "en_to_gloss.json").read_text(encoding="utf-8"))
    for word, glosses in m["map"].items():
        assert set(glosses) <= known, word
