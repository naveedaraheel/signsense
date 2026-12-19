from src.context import ROOT
from src.export_context import build_context
from src.make_context_fixture import build_fixture


def test_export_has_every_scenario_with_counts_and_phrases() -> None:
    ctx = build_context(ROOT / "data", ROOT / "data" / "vocab" / "vocab.json", 1.0, 1.0)
    assert set(ctx["scenarios"]) == {"general", "clinic", "bank"}
    for sc in ctx["scenarios"].values():
        assert sc["vocab"] and sc["uni"] and "<s>" in sc["bi"] and len(sc["phrases"]) >= 20
        assert sum(sc["uni"].values()) == sum(sum(v.values()) for v in sc["bi"].values())
        assert all(g in set(sc["vocab"]) for g in sc["uni"])


def test_fixture_cases_are_well_formed() -> None:
    f = build_fixture()
    assert len(f["cases"]) == 3 * 4 * 3
    for c in f["cases"]:
        assert len(c["probs"]) == len(f["classes"]) and len(c["top"]) == 5
        assert c["top"][0][1] >= c["top"][4][1]


def test_to_signs_export_has_dictionary_and_clip_list() -> None:
    from src.export_context import build_to_signs

    d = build_to_signs(ROOT / "data")
    assert "pain" in d["map"] or "ache" in d["map"]
    assert d["dropped"] and set(d["has_clip"]) <= set(d["glosses"])
