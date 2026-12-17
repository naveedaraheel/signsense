import base64

import numpy as np
import pytest

from src.landmark_spec import N_FRAMES, N_SEQ_FEATURES
from src.user_clips import add_user_clips, decode_export


def export(glosses: list[str]) -> dict:
    seq = base64.b64encode(np.full(N_FRAMES * N_SEQ_FEATURES, 0.5, "<f4").tobytes()).decode()
    return {"app": "signsense", "format": 1, "n_frames": N_FRAMES, "n_features": N_SEQ_FEATURES,
            "samples": [{"gloss": g, "seq": seq} for g in glosses]}


def test_decodes_and_adds_to_every_frame_rate_variant() -> None:
    x, g = decode_export(export(["ME", "NOPE"]))
    x_tr = np.zeros((2, 3, N_FRAMES, N_SEQ_FEATURES), np.float32)
    x2, y2, skipped = add_user_clips(x_tr, np.array([0, 1]), ["ME", "YOU"], x, g, repeat=3)
    assert x2.shape == (5, 3, N_FRAMES, N_SEQ_FEATURES)
    assert y2.tolist() == [0, 1, 0, 0, 0]
    assert skipped == ["NOPE"]
    assert x2[-1].min() == x2[-1].max() == 0.5


def test_rejects_other_files() -> None:
    with pytest.raises(ValueError):
        decode_export({"app": "other"})
