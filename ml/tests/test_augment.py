import numpy as np

from src.augment import (
    augment,
    drop_frames,
    geometric,
    join,
    mirror,
    noise,
    split,
    time_warp,
)
from src.landmark_spec import (
    FACE_IDX,
    FACE_MIRROR,
    N_FRAMES,
    N_SEQ_FEATURES,
    POSE_MIRROR,
)


def _sample(seed: int = 0, hand1_absent: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hands = rng.normal(size=(N_FRAMES, 2, 21, 3))
    flags = np.ones((N_FRAMES, 2))
    if hand1_absent:
        hands[:, 1] = 0.0
        flags[:, 1] = 0.0
    return join(hands, rng.normal(size=(N_FRAMES, 7, 3)), rng.normal(size=(N_FRAMES, 25, 3)), flags)


def test_mirror_tables_are_valid_involutions() -> None:
    assert sorted(POSE_MIRROR) == list(range(7)) and sorted(FACE_MIRROR) == list(range(len(FACE_IDX)))
    assert [POSE_MIRROR[i] for i in POSE_MIRROR] == list(range(7))
    assert [FACE_MIRROR[i] for i in FACE_MIRROR] == list(range(len(FACE_IDX)))


def test_mirror_twice_is_identity_and_swaps_hands() -> None:
    x = _sample()
    np.testing.assert_allclose(mirror(mirror(x)), x, atol=1e-6)
    hands, _, _, flags = split(mirror(x))
    assert flags[:, 0].max() == 0 and flags[:, 1].min() == 1  # the present hand moved to slot 1
    assert np.all(hands[:, 0] == 0)


def test_augmentations_keep_shape_and_keep_absent_hands_at_zero() -> None:
    rng = np.random.default_rng(3)
    x = _sample()
    for fn in (geometric, noise, time_warp, drop_frames):
        y = fn(x, rng)
        assert y.shape == (N_FRAMES, N_SEQ_FEATURES) and not np.isnan(y).any()
        assert np.all(split(y)[0][:, 1] == 0), fn.__name__  # slot 1 was absent and stays absent
    for seed in range(20):
        y = augment(x, np.random.default_rng(seed))
        assert y.shape == x.shape and np.all(np.isfinite(y))


def test_time_warp_keeps_the_first_and_last_frame() -> None:
    x = _sample(hand1_absent=False)
    y = time_warp(x, np.random.default_rng(1))
    np.testing.assert_allclose(y[0], x[0], atol=1e-6)
    np.testing.assert_allclose(y[-1], x[-1], atol=1e-6)
    assert set(np.unique(split(y)[3])) <= {0.0, 1.0}


def test_drop_frames_zeros_hands_and_flags_together() -> None:
    x = _sample(hand1_absent=False)
    for seed in range(10):
        hands, _, _, flags = split(drop_frames(x, np.random.default_rng(seed), max_rate=0.5))
        lost = flags[:, 0] == 0
        assert np.all(hands[lost] == 0) and np.all(hands[~lost] != 0)


def test_augmentation_is_repeatable_with_the_same_seed() -> None:
    x = _sample()
    a = augment(x, np.random.default_rng(7))
    b = augment(x, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
