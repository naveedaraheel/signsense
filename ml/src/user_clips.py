"""Recordings made in the web page ("Teach it my signs" > "Download my recordings") as training data.

The page exports landmark numbers only (never video): for each example, the same 32 x 224 table the model sees.

  python -m src.train --name cnn_user --user-clips session1.json --user-test session2.json --compare cnn_live

Numpy only (no PyTorch), so it can be tested anywhere.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .landmark_spec import N_FRAMES, N_SEQ_FEATURES

FORMAT = 1


def decode_export(obj: dict) -> tuple[np.ndarray, list[str]]:
    """One export file (already parsed) -> (x of shape (n, N_FRAMES, N_SEQ_FEATURES) float32, glosses)."""
    if obj.get("app") != "signsense" or obj.get("format") != FORMAT:
        raise ValueError("not a SignSense recordings file (wrong app or format version)")
    if obj.get("n_frames") != N_FRAMES or obj.get("n_features") != N_SEQ_FEATURES:
        raise ValueError(f"recordings are {obj.get('n_frames')} x {obj.get('n_features')}, "
                         f"this code expects {N_FRAMES} x {N_SEQ_FEATURES}")
    xs, glosses = [], []
    for s in obj.get("samples", []):
        a = np.frombuffer(base64.b64decode(s["seq"]), dtype="<f4")
        if a.size != N_FRAMES * N_SEQ_FEATURES:
            raise ValueError(f"a recording of {s.get('gloss')!r} has {a.size} numbers, expected {N_FRAMES * N_SEQ_FEATURES}")
        if not np.isfinite(a).all():
            raise ValueError(f"a recording of {s.get('gloss')!r} contains NaN or infinite values")
        xs.append(a.reshape(N_FRAMES, N_SEQ_FEATURES))
        glosses.append(str(s["gloss"]))
    x = np.stack(xs).astype(np.float32) if xs else np.zeros((0, N_FRAMES, N_SEQ_FEATURES), np.float32)
    return x, glosses


def load_user_clips(paths: list[Path]) -> tuple[np.ndarray, list[str]]:
    """Several export files joined into one set."""
    xs, gs = [], []
    for p in paths:
        x, g = decode_export(json.loads(Path(p).read_text(encoding="utf-8")))
        xs.append(x)
        gs += g
    if not xs:
        return np.zeros((0, N_FRAMES, N_SEQ_FEATURES), np.float32), []
    return np.concatenate(xs), gs


def add_user_clips(x_tr: np.ndarray, y_tr: np.ndarray, classes: list[str], x_user: np.ndarray, g_user: list[str],
                   repeat: int = 3) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Append the user's clips to the training set, `repeat` copies each (augmentation makes each copy differ).

    x_tr is (N, frames, features) or (N, V, frames, features), where V are frame-rate variants; a live recording is
    already at the live rate, so the same table fills every variant. Words that are not model classes are skipped
    and returned.
    """
    index = {g: i for i, g in enumerate(classes)}
    keep = [i for i, g in enumerate(g_user) if g in index]
    skipped = sorted({g for g in g_user if g not in index})
    if not keep:
        return x_tr, y_tr, skipped
    xu = np.repeat(x_user[keep], repeat, axis=0)
    yu = np.repeat(np.array([index[g_user[i]] for i in keep], dtype=y_tr.dtype), repeat)
    if x_tr.ndim == 4:
        xu = np.repeat(xu[:, None], x_tr.shape[1], axis=1)
    return np.concatenate([x_tr, xu.astype(x_tr.dtype)]), np.concatenate([y_tr, yu]), skipped
