"""Train the sign classifier on the extracted landmarks.

  python -m src.train --selftest        # about 30 seconds, made-up data: checks the code works
  python -m src.train                   # real training (a few minutes on a laptop CPU)
  python -m src.train --no-aug          # ablation: without augmentation
  python -m src.train --no-mirror       # ablation: augmentation without left-right mirroring

Model selection uses the validation split. The test split is evaluated once, at the end.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .augment import augment
from .dataset import ROOT, encode_labels, load_splits
from .landmark_spec import N_FRAMES, N_SEQ_FEATURES
from .model import SignCNN, count_parameters


@torch.no_grad()
def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray, batch: int = 256) -> dict:
    model.eval()
    k = min(5, model.head.out_features)
    hit1 = hit5 = 0
    for i in range(0, len(x), batch):
        logits = model(torch.from_numpy(x[i : i + batch]))
        top = logits.topk(k, dim=1).indices.numpy()
        yb = y[i : i + batch]
        hit1 += int((top[:, 0] == yb).sum())
        hit5 += int((top == yb[:, None]).any(axis=1).sum())
    return {"top1": hit1 / len(x), "top5": hit5 / len(x), "n": len(x)}


def train(x_tr, y_tr, x_va, y_va, n_classes, epochs=80, lr=2e-3, batch=64, label_smoothing=0.1,
          aug=True, mirror=True, seed=42, log=print):
    """Returns (model with the best validation weights, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SignCNN(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = int(np.ceil(len(x_tr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    best, best_state, history, t0 = (-1.0, -1.0), None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_tr))
        total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            xb = np.stack([augment(x_tr[j], rng, mirror) if aug else x_tr[j] for j in idx]).astype(np.float32)
            loss = loss_fn(model(torch.from_numpy(xb)), torch.from_numpy(y_tr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(idx)
        val = evaluate(model, x_va, y_va)
        history.append({"epoch": epoch, "loss": total / len(x_tr), **{f"val_{k}": v for k, v in val.items()}})
        if (val["top1"], val["top5"]) > best:
            best, best_state = (val["top1"], val["top5"]), copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            log(f"epoch {epoch:3d}  loss {history[-1]['loss']:.3f}  val top-1 {val['top1']:.1%}  "
                f"top-5 {val['top5']:.1%}  ({time.time() - t0:.0f} s)")
    model.load_state_dict(best_state)
    return model, history


def selftest() -> None:
    """Two made-up signs-worth of structure: if this fails, the code (not the data) is the problem."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(6, N_FRAMES, N_SEQ_FEATURES)).astype(np.float32)
    y = np.repeat(np.arange(6), 20)
    x = (centres[y] + rng.normal(size=(120, N_FRAMES, N_SEQ_FEATURES)) * 0.3).astype(np.float32)
    tr, te = np.arange(120) % 4 != 0, np.arange(120) % 4 == 0
    model, _ = train(x[tr], y[tr], x[te], y[te], 6, epochs=15, batch=16, aug=False)
    acc = evaluate(model, x[te], y[te])["top1"]
    print(f"self-test accuracy {acc:.0%}, parameters {count_parameters(model):,}")
    if acc < 0.8:
        raise SystemExit("SELF-TEST FAILED: send me this output")
    print("SELF-TEST PASSED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits_stratified.csv")
    ap.add_argument("--landmarks", type=Path, default=ROOT / "data" / "processed" / "landmarks")
    ap.add_argument("--out", type=Path, default=ROOT / "ml" / "checkpoints")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="sign_cnn")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    print("loading data (the first run builds a cache and takes about a minute) ...", flush=True)
    data = load_splits(args.splits, args.landmarks)
    classes, y_tr, y_va, y_te = encode_labels(data["train"][1], data["val"][1], data["test"][1])
    x_tr, (x_va, _), (x_te, _) = data["train"][0], data["val"], data["test"]
    keep_va, keep_te = y_va >= 0, y_te >= 0
    print(f"{len(classes)} signs | train {len(x_tr)}, val {int(keep_va.sum())}, test {int(keep_te.sum())}", flush=True)

    model, history = train(x_tr, y_tr, x_va[keep_va], y_va[keep_va], len(classes), epochs=args.epochs, lr=args.lr,
                           batch=args.batch, label_smoothing=args.label_smoothing, aug=not args.no_aug,
                           mirror=not args.no_mirror, seed=args.seed)
    val = evaluate(model, x_va[keep_va], y_va[keep_va])
    test = evaluate(model, x_te[keep_te], y_te[keep_te])
    n_params = count_parameters(model)
    print(f"\nBEST (chosen on validation)   val top-1 {val['top1']:.1%} top-5 {val['top5']:.1%}")
    print(f"TEST  ({test['n']} videos)          top-1 {test['top1']:.1%} top-5 {test['top5']:.1%}")
    print(f"parameters {n_params:,} (about {n_params * 4 / 1e6:.1f} MB as float32)")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "n_frames": N_FRAMES,
                "n_features": N_SEQ_FEATURES}, args.out / f"{args.name}.pt")
    (args.out / f"{args.name}_metrics.json").write_text(json.dumps({
        "date": str(date.today()), "val": val, "test": test, "parameters": n_params, "epochs": args.epochs,
        "augmentation": not args.no_aug, "mirror": not args.no_mirror, "seed": args.seed,
        "label_smoothing": args.label_smoothing, "lr": args.lr, "batch": args.batch,
        "train_videos": len(x_tr), "signs": len(classes), "history": history}, indent=1))
    print("saved to", args.out)


if __name__ == "__main__":
    main()
