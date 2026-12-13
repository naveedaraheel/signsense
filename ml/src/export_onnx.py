"""Export the trained sign model to ONNX for the browser, and check it matches PyTorch.

  python -m src.export_onnx [--name sign_cnn]

Writes web/public/models/sign_model.onnx and classes.json (output index -> sign name).
Needs: pip install onnx onnxscript onnxruntime
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from .dataset import ROOT, load_splits
from .landmark_spec import N_FRAMES, N_SEQ_FEATURES
from .model import SignCNN

MAX_MB = 10.0  # PRD NFR-7


def export(model: torch.nn.Module, path: Path) -> str:
    """Batch size 1 (the browser classifies one sign at a time). Tries the exporters in turn."""
    dummy = torch.zeros(1, N_FRAMES, N_SEQ_FEATURES)
    names = {"input_names": ["landmarks"], "output_names": ["logits"]}
    attempts = [
        ("legacy exporter", lambda: torch.onnx.export(model, dummy, str(path), dynamo=False, opset_version=17, **names)),
        ("dynamo exporter", lambda: torch.onnx.export(model, (dummy,), str(path), dynamo=True, **names)),
        ("default exporter", lambda: torch.onnx.export(model, dummy, str(path), **names)),
    ]
    errors = []
    for label, run in attempts:
        try:
            run()
            return label
        except Exception as e:  # noqa: BLE001  try the next exporter, report all if none works
            errors.append(f"{label}: {type(e).__name__}: {str(e)[:200]}")
    raise SystemExit("ONNX export failed with every exporter:\n" + "\n".join(errors))


def check_parity(model: torch.nn.Module, path: Path, x: np.ndarray) -> tuple[float, float]:
    """(largest output difference, share of sequences where both models pick the same top sign)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst, same = 0.0, 0
    with torch.no_grad():
        for seq in x:
            ref = model(torch.from_numpy(seq[None])).numpy()
            out = sess.run(None, {"landmarks": seq[None].astype(np.float32)})[0]
            worst = max(worst, float(np.abs(ref - out).max()))
            same += int(ref.argmax() == out.argmax())
    return worst, same / len(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sign_cnn")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "ml" / "checkpoints")
    ap.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "models")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoints / f"{args.name}.pt", map_location="cpu", weights_only=False)
    model = SignCNN(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "sign_model.onnx"
    how = export(model, path)
    mb = path.stat().st_size / 1e6
    print(f"exported with the {how}: {path} ({mb:.2f} MB) -> {'OK' if mb < MAX_MB else 'TOO BIG'} (limit {MAX_MB:.0f} MB)")

    (args.out / "classes.json").write_text(json.dumps({
        "name": args.name, "exported": date.today().isoformat(),
        "classes": ckpt["classes"], "n_frames": N_FRAMES, "n_features": N_SEQ_FEATURES,
        "input": "landmarks", "output": "logits"}, indent=1), encoding="utf-8")

    try:
        x = load_splits(ROOT / "data" / "processed" / "splits_stratified.csv",
                        ROOT / "data" / "processed" / "landmarks")["test"][0][:50]
        kind = "real test sequences"
    except (FileNotFoundError, OSError):
        x = np.random.default_rng(0).normal(size=(20, N_FRAMES, N_SEQ_FEATURES)).astype(np.float32)
        kind = "random sequences"
    worst, agree = check_parity(model, path, x)
    print(f"PyTorch vs ONNX on {len(x)} {kind}: largest difference {worst:.2e}, same top sign {agree:.0%}")
    print("PARITY OK" if worst < 1e-3 and agree == 1.0 else "PARITY PROBLEM: send me this output")


if __name__ == "__main__":
    main()
