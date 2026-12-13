import csv

import numpy as np
import pytest

from src import dataset
from src.dataset import encode_labels, load_splits
from src.landmark_spec import N_FRAMES, N_SEQ_FEATURES


def _make_dataset(tmp_path, per_sign: int = 4):
    land = tmp_path / "landmarks"
    land.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for g in ("AA", "BB"):
        for k in range(per_sign):
            vid = f"{g}{k}"
            hands = rng.random((30, 2, 21, 3)).astype(np.float32)
            np.savez_compressed(land / f"{vid}.npz", hands=hands, pose=rng.random((30, 7, 3)).astype(np.float32),
                                face=rng.random((30, 25, 3)).astype(np.float32), gloss=g)
            rows.append((vid, g, "train" if k < per_sign - 2 else "val" if k == per_sign - 2 else "test"))
    csv_path = tmp_path / "splits.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "gloss", "split"])
        w.writerows(rows)
    return csv_path, land


def test_load_splits_shapes_and_cache_is_reused(tmp_path, monkeypatch) -> None:
    csv_path, land = _make_dataset(tmp_path)
    data = dataset.load_splits(csv_path, land)
    assert data["train"][0].shape == (4, N_FRAMES, N_SEQ_FEATURES)
    assert data["val"][0].shape[0] == 2 and data["test"][0].shape[0] == 2
    assert (tmp_path / "sequences_32.npz").exists()

    def boom(*a, **k):
        raise AssertionError("sequences should come from the cache")

    monkeypatch.setattr(dataset, "build_sequence", boom)
    again = load_splits(csv_path, land)
    np.testing.assert_array_equal(again["train"][0], data["train"][0])


def test_encode_labels_sorted_and_unknown_is_minus_one() -> None:
    classes, y_tr, y_va = encode_labels(np.array(["B", "A", "B"]), np.array(["A", "Z"]))
    assert classes == ["A", "B"] and y_tr.tolist() == [1, 0, 1] and y_va.tolist() == [0, -1]


def test_model_and_training_loop_on_easy_data() -> None:
    torch = pytest.importorskip("torch")
    from src.model import SignCNN, count_parameters
    from src.train import evaluate, train

    model = SignCNN(7)
    out = model(torch.zeros(3, N_FRAMES, N_SEQ_FEATURES))
    assert out.shape == (3, 7)
    assert count_parameters(SignCNN(300)) * 4 / 1e6 < 10  # PRD NFR-7: under 10 MB as float32

    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, N_FRAMES, N_SEQ_FEATURES)).astype(np.float32)
    y = np.repeat(np.arange(4), 16)
    x = (centres[y] + rng.normal(size=(64, N_FRAMES, N_SEQ_FEATURES)) * 0.2).astype(np.float32)
    tr = np.arange(64) % 4 != 0
    trained, hist = train(x[tr], y[tr], x[~tr], y[~tr], 4, epochs=8, batch=16, aug=True, log=lambda *_: None)
    assert evaluate(trained, x[~tr], y[~tr])["top1"] > 0.8 and len(hist) == 8


def test_onnx_export_matches_pytorch(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from src.export_onnx import check_parity, export
    from src.model import SignCNN

    model = SignCNN(9).eval()
    path = tmp_path / "m.onnx"
    export(model, path)
    x = np.random.default_rng(0).normal(size=(5, N_FRAMES, N_SEQ_FEATURES)).astype(np.float32)
    worst, agree = check_parity(model, path, x)
    assert worst < 1e-3 and agree == 1.0
    assert torch is not None


def test_lower_frame_rate_variants_have_the_same_shape_but_different_values(tmp_path) -> None:
    from src.dataset import load_sequences, load_splits_at, load_train_variants

    csv_path, land = _make_dataset(tmp_path)
    ids = ["AA0", "AA1", "BB0"]
    full = load_sequences(land, ids, None, 1)
    slow = load_sequences(land, ids, None, 3)
    assert full.shape == slow.shape == (3, N_FRAMES, N_SEQ_FEATURES)
    assert not np.allclose(full, slow)
    np.testing.assert_array_equal(slow, load_sequences(land, ids, None, 3))  # repeatable

    var = load_train_variants(csv_path, land, ks=(1, 2, 3))
    assert var.shape == (4, 3, N_FRAMES, N_SEQ_FEATURES)
    np.testing.assert_array_equal(var[:, 0], load_splits_at(csv_path, land, 1)["train"][0])
    assert (tmp_path / "sequences_32_k3.npz").exists() and (tmp_path / "sequences_32.npz").exists()


def test_training_with_several_frame_rates_and_validation_sets() -> None:
    pytest.importorskip("torch")
    from src.train import evaluate, train

    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, N_FRAMES, N_SEQ_FEATURES)).astype(np.float32)
    y = np.repeat(np.arange(4), 16)
    base = centres[y] + rng.normal(size=(64, N_FRAMES, N_SEQ_FEATURES)).astype(np.float32) * 0.2
    variants = np.stack([base, base + 0.05, base - 0.05], axis=1).astype(np.float32)  # (64, 3, T, F)
    tr = np.arange(64) % 4 != 0
    model, hist = train(variants[tr], y[tr], [base[~tr], base[~tr] + 0.05], y[~tr], 4, epochs=8, batch=16, log=lambda *_: None)
    assert evaluate(model, base[~tr], y[~tr])["top1"] > 0.8 and len(hist) == 8
