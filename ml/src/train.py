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
from .dataset import ROOT, encode_labels, load_splits_at
from .landmark_spec import N_FRAMES, N_SEQ_FEATURES
from .model import SignCNN, count_parameters
from .user_clips import add_user_clips, load_user_clips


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
    """Returns (model with the best validation weights, history).

    x_tr: (N, frames, features) or (N, V, frames, features), where V are the same videos at different
    frame rates (one is picked at random each time). x_va: one array or a list of arrays (one per
    frame rate); the best epoch is the one with the best average over them.
    """
    x_val_sets = [x_va] if isinstance(x_va, np.ndarray) else list(x_va)
    n_variants = x_tr.shape[1] if x_tr.ndim == 4 else 0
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
            pick = (lambda j: x_tr[j, rng.integers(n_variants)]) if n_variants else (lambda j: x_tr[j])
            xb = np.stack([augment(pick(j), rng, mirror) if aug else pick(j) for j in idx]).astype(np.float32)
            loss = loss_fn(model(torch.from_numpy(xb)), torch.from_numpy(y_tr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        scores = [evaluate(model, xv, y_va) for xv in x_val_sets]
        val = {"top1": float(np.mean([r["top1"] for r in scores])), "top5": float(np.mean([r["top5"] for r in scores])),
               "n": scores[0]["n"]}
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


# Frame rates the model is trained and judged at. The live page processes about 8 to 12 frames per
# second, while the training videos have 25, so signs reach the model much more coarsely when live.
RATES = {1: "full speed (25 fps)", 2: "half (about 12 fps)", 3: "a third (about 8 fps)"}


def _user_eval(model: nn.Module, classes: list[str], x: np.ndarray, glosses: list[str]) -> dict:
    index = {g: i for i, g in enumerate(classes)}
    keep = [i for i, g in enumerate(glosses) if g in index]
    return evaluate(model, x[keep], np.array([index[glosses[i]] for i in keep], dtype=np.int64))


def _fmt(r: dict) -> str:
    return f"{r['top1']:>8.1%}{r['top5']:>8.1%}   (n={r['n']})"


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
    ap.add_argument("--no-live-aug", action="store_true", help="train on full-speed frames only (for comparison)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="sign_cnn")
    ap.add_argument("--user-clips", type=Path, nargs="*", default=[], help="recordings exported from the page, added to the training set")
    ap.add_argument("--user-repeat", type=int, default=3, help="copies of each recording in training (augmentation makes them differ)")
    ap.add_argument("--user-test", type=Path, nargs="*", default=[], help="recordings from ANOTHER session, used only to measure")
    ap.add_argument("--compare", default=None, help="name of an earlier checkpoint to measure on --user-test as well")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    print("loading data (the first run builds caches for three frame rates and takes a few minutes) ...", flush=True)
    at = {k: load_splits_at(args.splits, args.landmarks, k) for k in RATES}
    classes, y_tr, y_va, y_te = encode_labels(at[1]["train"][1], at[1]["val"][1], at[1]["test"][1])
    keep_va, keep_te = y_va >= 0, y_te >= 0
    x_user = g_user = None
    if args.user_clips:
        x_user, g_user = load_user_clips(args.user_clips)
    x_tr = at[1]["train"][0] if args.no_live_aug else np.stack([at[k]["train"][0] for k in RATES], axis=1)
    if x_user is not None:
        n0 = len(y_tr)
        x_tr, y_tr, skipped = add_user_clips(x_tr, y_tr, classes, x_user, g_user, args.user_repeat)
        print(f"added {len(y_tr) - n0} training rows from {len(g_user)} recordings x {args.user_repeat} copies"
              + (f" (skipped, not model signs: {', '.join(skipped)})" if skipped else ""), flush=True)
    print(f"{len(classes)} signs | train {len(y_tr)}, val {int(keep_va.sum())}, test {int(keep_te.sum())} | "
          f"training at {'full speed only' if args.no_live_aug else 'all three frame rates'}", flush=True)

    # choose the best epoch by how well it does at full speed AND at a third of the speed
    val_sets = [at[k]["val"][0][keep_va] for k in (1, 3)]
    model, history = train(x_tr, y_tr, val_sets, y_va[keep_va], len(classes), epochs=args.epochs, lr=args.lr,
                           batch=args.batch, label_smoothing=args.label_smoothing, aug=not args.no_aug,
                           mirror=not args.no_mirror, seed=args.seed)
    rates = {k: {"val": evaluate(model, at[k]["val"][0][keep_va], y_va[keep_va]),
                 "test": evaluate(model, at[k]["test"][0][keep_te], y_te[keep_te])} for k in RATES}
    n_params = count_parameters(model)
    print(f"\n{'frame rate':<24}{'val top-1':>10}{'val top-5':>10}{'TEST top-1':>12}{'TEST top-5':>12}")
    for k, label in RATES.items():
        v, t = rates[k]["val"], rates[k]["test"]
        print(f"{label:<24}{v['top1']:>10.1%}{v['top5']:>10.1%}{t['top1']:>12.1%}{t['top5']:>12.1%}")
    test = rates[1]["test"]
    print(f"({test['n']} test videos; the live page runs at roughly the last two rows)")
    print(f"parameters {n_params:,} (about {n_params * 4 / 1e6:.1f} MB as float32)")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "n_frames": N_FRAMES,
                "n_features": N_SEQ_FEATURES}, args.out / f"{args.name}.pt")
    (args.out / f"{args.name}_metrics.json").write_text(json.dumps({
        "date": str(date.today()), "rates": {RATES[k]: v for k, v in rates.items()}, "parameters": n_params, "epochs": args.epochs,
        "augmentation": not args.no_aug, "mirror": not args.no_mirror, "live_aug": not args.no_live_aug, "seed": args.seed,
        "label_smoothing": args.label_smoothing, "lr": args.lr, "batch": args.batch,
        "train_videos": len(y_tr), "signs": len(classes), "history": history}, indent=1))
    if args.user_test:
        xt, gt = load_user_clips(args.user_test)
        print(f"\nYOUR OTHER SESSION ({len(gt)} recordings of {len(set(gt))} words), never used for training:")
        print(f"{'model':<24}{'top-1':>8}{'top-5':>8}")
        print(f"{args.name + ' (retrained)':<24}" + _fmt(_user_eval(model, classes, xt, gt)))
        if args.compare:
            ck = torch.load(args.out / f"{args.compare}.pt", map_location="cpu", weights_only=False)
            old = SignCNN(len(ck["classes"]))
            old.load_state_dict(ck["state_dict"])
            print(f"{args.compare + ' (before)':<24}" + _fmt(_user_eval(old, ck["classes"], xt, gt)))
        print("(few recordings, so differences of 10 points or less are not reliable)")
    print("saved to", args.out)


if __name__ == "__main__":
    main()
