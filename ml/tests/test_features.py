import numpy as np
import pytest

from src.baseline import fit_and_eval
from src.features import (
    active_span,
    build_sequence,
    fill_short_gaps,
    normalise,
    resample,
)
from src.landmark_spec import N_FRAMES, N_SEQ_FEATURES


def test_fill_short_gaps_interpolates_only_short_bounded_gaps() -> None:
    arr = np.zeros((10, 1))
    arr[[0, 4, 9]] = [[0.0], [4.0], [9.0]]
    present = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    out, pres = fill_short_gaps(arr, present, max_gap=3)
    assert out[2, 0] == pytest.approx(2.0) and pres[1:4].all()  # 3-frame gap filled
    assert not pres[5:9].any()  # 4-frame gap left alone
    _, pres2 = fill_short_gaps(np.ones((4, 1)), np.array([0, 1, 1, 1], dtype=bool))
    assert not pres2[0]  # no neighbour on the left, so it cannot be filled


def test_normalise_ignores_where_the_person_stands_and_how_big_they_are() -> None:
    rng = np.random.default_rng(0)
    pose = rng.random((6, 7, 3))
    hands, face = rng.random((6, 2, 21, 3)), rng.random((6, 25, 3))
    a = normalise(hands, pose, face)
    shift, k = np.array([0.2, -0.1, 0.05]), 1.7
    b = normalise(hands * k + shift, pose * k + shift, face * k + shift)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-9)


def test_active_span_and_resample() -> None:
    assert active_span(np.array([0, 0, 1, 1, 0, 0, 0, 0], dtype=bool), pad=1) == (1, 4)
    assert active_span(np.zeros(5, dtype=bool)) == (0, 4)
    assert resample(np.arange(5, dtype=float)[:, None], 9).ravel().tolist() == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]
    assert resample(np.ones((1, 3)), 4).shape == (4, 3)


def test_build_sequence_shape_and_missing_hands() -> None:
    t = 40
    rng = np.random.default_rng(1)
    hands = np.full((t, 2, 21, 3), np.nan, dtype=np.float32)
    hands[10:30, 0] = rng.random((20, 21, 3))
    seq = build_sequence(hands, rng.random((t, 7, 3)), rng.random((t, 25, 3)))
    assert seq.shape == (N_FRAMES, N_SEQ_FEATURES) and not np.isnan(seq).any()
    # hands seen in 20 of the 26 kept frames (the sign plus 3 padding frames each side)
    assert 0.7 < seq[:, -2].mean() < 0.85 and seq[:, -1].max() == 0  # slot 0 seen, slot 1 never
    empty = build_sequence(np.full((5, 2, 21, 3), np.nan), np.zeros((5, 7, 3)), np.zeros((5, 25, 3)))
    assert empty.shape == (N_FRAMES, N_SEQ_FEATURES)  # a video with no hands must not crash


def test_baseline_learns_an_easy_synthetic_problem() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(2)
    centres = rng.normal(size=(5, 60)) * 3
    y = np.repeat(np.arange(5), 12)
    x = centres[y] + rng.normal(size=(60, 60)) * 0.3
    res = fit_and_eval(x[::2], y[::2], {"val": (x[1::2], y[1::2])}, n_components=20)
    assert res["val"]["top1"] > 0.9 and res["val"]["top5"] == 1.0
