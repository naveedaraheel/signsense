"""Load the extracted landmarks as model-ready sequences (numpy only, no PyTorch needed).

  load_splits(splits_csv, landmarks_dir) -> {"train": (X, glosses), "val": ..., "test": ...}

Building 1,900 sequences takes about a minute, so the result is cached in sequences_32.npz.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .features import build_sequence
from .landmark_spec import N_FRAMES, N_SEQ_FEATURES

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def load_sequences(landmarks: Path, video_ids: list[str], cache: Path | None = None) -> np.ndarray:
    """(len(video_ids), N_FRAMES, N_SEQ_FEATURES) float32, in the order requested."""
    known: dict[str, np.ndarray] = {}
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            if int(z["n_frames"]) == N_FRAMES and z["x"].shape[2] == N_SEQ_FEATURES:
                known = dict(zip(z["ids"].tolist(), z["x"], strict=True))
    missing = [v for v in video_ids if v not in known]
    for v in missing:
        with np.load(landmarks / f"{v}.npz") as z:
            known[v] = build_sequence(z["hands"], z["pose"], z["face"])
    if missing and cache is not None:
        ids = sorted(known)
        np.savez_compressed(cache, ids=np.array(ids), x=np.stack([known[i] for i in ids]), n_frames=N_FRAMES)
    return np.stack([known[v] for v in video_ids]).astype(np.float32)


def load_splits(splits_csv: Path, landmarks: Path, use_cache: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with open(splits_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cache = landmarks.parent / "sequences_32.npz" if use_cache else None
    x_all = load_sequences(landmarks, [r["video_id"] for r in rows], cache)
    out = {}
    for s in SPLITS:
        keep = [i for i, r in enumerate(rows) if r["split"] == s]
        out[s] = (x_all[keep], np.array([rows[i]["gloss"] for i in keep]))
    return out


def encode_labels(train_glosses: np.ndarray, *others: np.ndarray):
    """Class list (sorted signs seen in training) and integer labels. Unknown signs in `others` get -1."""
    classes = sorted(set(train_glosses.tolist()))
    index = {g: i for i, g in enumerate(classes)}
    encode = lambda g: np.array([index.get(x, -1) for x in g], dtype=np.int64)
    return classes, encode(train_glosses), *[encode(o) for o in others]
