"""First baseline: flatten the 32x224 sequence, reduce with PCA, classify with logistic regression.

  python -m src.baseline [--splits splits_stratified.csv]

Trains on the train split only, reports top-1 / top-5 on val and test. Nothing is tuned on test.
This is a yardstick for the neural network, not the final model.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .features import build_sequence

ROOT = Path(__file__).resolve().parents[2]


def topk_accuracy(proba: np.ndarray, classes: np.ndarray, y_true: np.ndarray, k: int) -> float:
    top = classes[np.argsort(-proba, axis=1)[:, :k]]
    return float(np.mean([y in row for y, row in zip(y_true, top, strict=True)]))


def make_classifier(c: float):
    """Logistic regression. Newer scikit-learn renamed C to alpha (alpha = 1/C); support both."""
    from sklearn.linear_model import LogisticRegression

    try:
        return LogisticRegression(alpha=1.0 / c, max_iter=2000)
    except TypeError:  # older scikit-learn
        return LogisticRegression(C=c, max_iter=2000)


def fit_and_eval(x_train, y_train, evals: dict, n_components: int = 128, c: float = 0.5) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n_components = min(n_components, x_train.shape[0] - 1, x_train.shape[1])
    model = make_pipeline(StandardScaler(), PCA(n_components, random_state=0), make_classifier(c))
    model.fit(x_train, y_train)
    classes = model.classes_
    out = {}
    for name, (x, y) in evals.items():
        proba = model.predict_proba(x)
        out[name] = {"top1": topk_accuracy(proba, classes, y, 1), "top5": topk_accuracy(proba, classes, y, 5), "n": len(y)}
    return out


def load_split(landmarks: Path, rows: list[dict]):
    x = [build_sequence(*(z[k] for k in ("hands", "pose", "face"))).reshape(-1) for z in (np.load(landmarks / f"{r['video_id']}.npz") for r in rows)]
    return np.stack(x), np.array([r["gloss"] for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits_stratified.csv")
    ap.add_argument("--landmarks", type=Path, default=ROOT / "data" / "processed" / "landmarks")
    args = ap.parse_args()
    with open(args.splits, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    print({s: len(v) for s, v in by.items()}, "building features ...", flush=True)
    data = {s: load_split(args.landmarks, v) for s, v in by.items()}
    n_classes = len(set(data["train"][1]))
    print(f"{n_classes} signs. Chance level (random guess): top-1 {1 / n_classes:.1%}, top-5 {min(1.0, 5 / n_classes):.1%}", flush=True)
    res = fit_and_eval(*data["train"], {"val": data["val"], "test": data["test"]})
    for name, r in res.items():
        print(f"{name:>4} ({r['n']} videos): top-1 {r['top1']:.1%}   top-5 {r['top5']:.1%}")


if __name__ == "__main__":
    main()
