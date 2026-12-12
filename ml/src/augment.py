"""Training-time augmentation on (N_FRAMES, 224+2) sequences (see features.build_sequence).

Layout of one frame: hands 2x21x3, pose 7x3, face 25x3, then 2 hand-present flags.
An absent hand/face/body is stored as all zeros; every augmentation keeps absent things at zero.
Pure numpy, driven by a numpy Generator so runs are repeatable.
"""
from __future__ import annotations

import numpy as np

from .landmark_spec import FACE_MIRROR, POSE_MIRROR

H, P, F = 2 * 21 * 3, 7 * 3, 25 * 3  # sizes of the hand, pose and face blocks


def split(x: np.ndarray):
    t = len(x)
    return (x[:, :H].reshape(t, 2, 21, 3), x[:, H : H + P].reshape(t, 7, 3),
            x[:, H + P : H + P + F].reshape(t, 25, 3), x[:, H + P + F :])


def join(hands, pose, face, flags) -> np.ndarray:
    t = len(hands)
    return np.concatenate([hands.reshape(t, -1), pose.reshape(t, -1), face.reshape(t, -1), flags], axis=1).astype(np.float32)


def _present(a: np.ndarray) -> np.ndarray:
    return ~(a == 0).all(axis=-1, keepdims=True)  # a point row that is all zeros is "absent"


def _on_present(a: np.ndarray, fn) -> np.ndarray:
    return np.where(_present(a), fn(a), 0.0)


def mirror(x: np.ndarray) -> np.ndarray:
    """Left-right flip: negate x, swap the two hand slots and the left/right body and face points."""
    hands, pose, face, flags = split(x)
    flip = lambda a: a * np.array([-1.0, 1.0, 1.0])
    return join(flip(hands)[:, ::-1], flip(pose)[:, POSE_MIRROR], flip(face)[:, FACE_MIRROR], flags[:, ::-1])


def geometric(x: np.ndarray, rng: np.random.Generator, scale=0.1, rot_deg=10.0, shift=0.05) -> np.ndarray:
    """Random scale, in-plane rotation and shift, the same for every point of the video."""
    s = rng.uniform(1 - scale, 1 + scale)
    a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    off = np.array([rng.normal(0, shift), rng.normal(0, shift), 0.0])
    hands, pose, face, flags = split(x)
    fn = lambda arr: (arr @ rot.T) * s + off
    return join(_on_present(hands, fn), _on_present(pose, fn), _on_present(face, fn), flags)


def noise(x: np.ndarray, rng: np.random.Generator, sigma_max=0.02) -> np.ndarray:
    sigma = rng.uniform(0, sigma_max)
    hands, pose, face, flags = split(x)
    fn = lambda arr: arr + rng.normal(0, sigma, arr.shape)
    return join(_on_present(hands, fn), _on_present(pose, fn), _on_present(face, fn), flags)


def time_warp(x: np.ndarray, rng: np.random.Generator, strength=0.3, knots=4) -> np.ndarray:
    """Speed the sign up and slow it down in different places, keeping the same number of frames."""
    t = len(x)
    seg = rng.uniform(1 - strength, 1 + strength, knots)  # speed of each fifth of the sign
    steps = np.repeat(seg, int(np.ceil((t - 1) / knots)))[: t - 1]
    pos = np.concatenate([[0.0], np.cumsum(steps)])
    pos = pos / pos[-1] * (t - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    a = (pos - lo)[:, None]
    out = (1 - a) * x[lo] + a * x[hi]
    hands, pose, face, flags = split(out)
    flags = (flags > 0.5).astype(np.float32)
    hands = hands * flags[:, :, None, None]  # blends towards zero between present/absent frames: re-zero
    return join(hands, pose, face, flags)


def drop_frames(x: np.ndarray, rng: np.random.Generator, max_rate=0.15) -> np.ndarray:
    """Pretend the hand tracker lost both hands in some frames (as it does in the browser)."""
    keep = rng.random(len(x)) >= rng.uniform(0, max_rate)
    hands, pose, face, flags = split(x)
    return join(hands * keep[:, None, None, None], pose, face, flags * keep[:, None])


def augment(x: np.ndarray, rng: np.random.Generator, use_mirror: bool = True) -> np.ndarray:
    if use_mirror and rng.random() < 0.25:
        x = mirror(x)
    x = geometric(x, rng)
    if rng.random() < 0.7:
        x = time_warp(x, rng)
    if rng.random() < 0.5:
        x = drop_frames(x, rng)
    return noise(x, rng)
