import numpy as np
import pytest

from src.data_report import quality_stats
from src.make_splits import assign_splits, stratified_counts


def _hands(present: list[bool]) -> np.ndarray:
    h = np.full((len(present), 2, 21, 3), np.nan, dtype=np.float32)
    for t, p in enumerate(present):
        if p:
            h[t, 0] = 0.5
    return h


def test_quality_gap_rate_only_counts_frames_inside_the_signing_span() -> None:
    present = [False, False, True, False, True, True, False]  # hands seen at frames 2, 4, 5
    q = quality_stats(_hands(present), np.zeros((7, 7, 3)), np.full((7, 25, 3), np.nan))
    assert q["frames"] == 7
    assert q["hand_ratio"] == pytest.approx(3 / 7)
    assert q["gap_rate"] == pytest.approx(1 / 4)  # span is frames 2..5, one of four missing
    assert q["pose_ratio"] == 1.0 and q["face_ratio"] == 0.0


def test_quality_with_no_hands_has_nan_gap() -> None:
    q = quality_stats(_hands([False] * 4), np.zeros((4, 7, 3)), np.zeros((4, 25, 3)))
    assert q["hand_ratio"] == 0.0 and np.isnan(q["gap_rate"])


def test_stratified_counts_keep_training_data() -> None:
    assert stratified_counts(3) == (0, 0)
    assert stratified_counts(4) == (0, 1)
    assert stratified_counts(7) == (1, 1)
    assert stratified_counts(16) == (2, 2)
    for n in range(3, 40):
        val, test = stratified_counts(n)
        assert n - val - test >= 3


def test_assign_splits_official_and_stratified() -> None:
    rows = [{"video_id": str(i), "gloss": "ME"} for i in range(7)]
    meta = {str(i): {"split": "test" if i == 0 else "train", "signer": 1, "source": "x"} for i in range(7)}
    off = assign_splits(rows, meta, "official")
    assert [r["split"] for r in off].count("test") == 1
    with pytest.raises(KeyError):
        assign_splits(rows + [{"video_id": "99", "gloss": "ME"}], meta, "official")
    st = assign_splits(rows, meta, "stratified", seed=1)
    counts = {s: [r["split"] for r in st].count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 5, "val": 1, "test": 1}
    assert assign_splits(rows, meta, "stratified", seed=1) == st  # repeatable
