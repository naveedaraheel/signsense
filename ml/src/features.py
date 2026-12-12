"""Turn raw landmarks (one video) into a fixed-size model input.

Steps: fill short gaps -> centre on the shoulders and scale by shoulder width -> cut away the
resting frames before and after the sign -> resample to N_FRAMES -> flatten per frame.
Pure numpy so the same maths can be ported to the browser later (web/src/core).
"""
from __future__ import annotations

import warnings

import numpy as np

from .landmark_spec import N_FRAMES, N_SEQ_FEATURES

L_SHOULDER, R_SHOULDER = 1, 2  # positions inside the 7 saved pose points (see POSE_IDX)


def fill_short_gaps(arr: np.ndarray, present: np.ndarray, max_gap: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill runs of missing frames that are at most max_gap long and have a detection on both sides."""
    out, pres = arr.copy(), present.copy()
    t, n = 0, len(present)
    while t < n:
        if present[t]:
            t += 1
            continue
        start = t
        while t < n and not present[t]:
            t += 1
        left, right = start - 1, t
        if left >= 0 and right < n and (t - start) <= max_gap:
            for k in range(start, t):
                a = (k - left) / (right - left)
                out[k] = (1 - a) * arr[left] + a * arr[right]
                pres[k] = True
    return out, pres


def normalise(hands: np.ndarray, pose: np.ndarray, face: np.ndarray):
    """Centre on the mid-shoulder point of each frame; divide by the video's median shoulder width."""
    sh = pose[:, [L_SHOULDER, R_SHOULDER], :]  # (T, 2, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames with no body give NaN, handled below
        centre = np.nanmean(sh, axis=1)  # (T, 3)
    width = np.linalg.norm(sh[:, 0, :] - sh[:, 1, :], axis=1)
    scale = np.nanmedian(width) if np.any(~np.isnan(width)) else np.nan
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 0.25  # typical shoulder width as a fraction of frame width; only used if the body is missing
    centre = np.where(np.isnan(centre), 0.5, centre)
    c = centre[:, None, :]
    return (hands - c[:, None]) / scale, (pose - c) / scale, (face - c) / scale


def active_span(any_hand: np.ndarray, pad: int = 3) -> tuple[int, int]:
    """First and last frame (inclusive) with a hand, widened by pad; the whole video if no hand was seen."""
    idx = np.flatnonzero(any_hand)
    if len(idx) == 0:
        return 0, len(any_hand) - 1
    return max(0, idx[0] - pad), min(len(any_hand) - 1, idx[-1] + pad)


def resample(seq: np.ndarray, n: int) -> np.ndarray:
    """Linear resampling of (T, F) to (n, F)."""
    t = len(seq)
    if t == 1:
        return np.repeat(seq, n, axis=0)
    pos = np.linspace(0, t - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    a = (pos - lo)[:, None]
    return (1 - a) * seq[lo] + a * seq[hi]


def build_sequence(hands: np.ndarray, pose: np.ndarray, face: np.ndarray, n_frames: int = N_FRAMES) -> np.ndarray:
    """(T,2,21,3), (T,7,3), (T,25,3) with NaN for missing -> (n_frames, 224) float32."""
    t = len(hands)
    h = hands.copy()
    present = ~np.isnan(h[:, :, 0, 0])  # (T, 2)
    for s in range(2):
        h[:, s], present[:, s] = fill_short_gaps(h[:, s], present[:, s])
    h, p, f = normalise(h, pose, face)
    lo, hi = active_span(present.any(axis=1))
    parts = [h.reshape(t, -1), p.reshape(t, -1), f.reshape(t, -1)]
    seq = np.concatenate(parts, axis=1)[lo : hi + 1]
    seq = np.nan_to_num(seq, nan=0.0)  # absent hand / face / body -> zeros
    seq = resample(seq, n_frames)
    flags = resample(present[lo : hi + 1].astype(np.float32), n_frames)
    out = np.concatenate([seq, flags], axis=1).astype(np.float32)
    assert out.shape == (n_frames, N_SEQ_FEATURES)
    return out
