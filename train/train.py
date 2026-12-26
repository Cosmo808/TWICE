import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import argparse
import math
from collections import defaultdict

import numpy as np
import torch

from model.checkpoints import load_checkpoint, sha256
from model.confidence import confidence_features, fit_calibration
from model.data import CACHE, COUNTS, DEFAULT_MODEL, MODELS, ROOT, read, save
from model.metrics import length_metrics
from model.objectives import prediction_loss, training_statistics
from model.predictor import TWICE
from prepare.features import feature_rows

FIRST_PHASE_EPOCHS = 5
SECOND_PHASE_LR = 3e-6


def load_groups(target, split):
    if split not in ("train", "validation"):
        raise ValueError("Expected the training or validation split")
    records = defaultdict(dict)
    for (pid, draw), hidden, entropy, n, lengths in feature_rows(target, "Alpaca", split):
        records[pid][draw] = (hidden, entropy, n, lengths)
    draws = 3 if split == "train" else 1
    if len(records) != COUNTS["Alpaca"][split]:
        raise ValueError("Unexpected number of prompts")
    groups = []
    for pid in sorted(records):
        rows = records[pid]
        if set(rows) != set(range(draws)) or any(r[2:] != rows[0][2:] for r in rows.values()):
            raise ValueError(f"Inconsistent response features for {pid}")
        groups.append([rows[j] for j in range(draws)])
    return groups


def forward(model, rows):
    h, e, n, _ = zip(*rows, strict=True)
    return model(h, e, n)


@torch.no_grad()
def prefill_anchors(model, groups, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(groups), batch_size):
        rows = [group[0] for group in groups[start : start + batch_size]]
        predictions.append(forward(model, rows).length[:, 0])
    return torch.cat(predictions).cpu()


@torch.inference_mode()
def evaluate(model, groups, batch_size):
    model.eval()
    features, labels, observed, predictions, means, first = [], [], [], [], [], []
    eps = model.epsilon.item()
    for start in range(0, len(groups), batch_size):
        rows = [group[0] for group in groups[start : start + batch_size]]
        out = forward(model, rows)
        logits = out.logits[:, 0]
        entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
        values = torch.cat(
            (out.length, out.confidence_logit.sigmoid()[:, None], entropy[:, None]), 1
        )
        for row, (initial, second, c, h) in zip(rows, values.tolist(), strict=True):
            _, _, n, lengths = row
            mean = sum(lengths) / 3
            first.append(initial)
            means.append(mean)
            observed.append(lengths[0])
            predictions.append(second)
            features.append(confidence_features(c, initial, n, h))
            labels.append(abs(initial - mean) <= eps)
    mae, tau = length_metrics(observed, predictions)
    prefill, _ = length_metrics(means, first)
    metrics = {"mae": mae, "tau_b": tau, "prefill_mae": prefill}
    return metrics, (np.asarray(features), np.asarray(labels, dtype=np.float64))


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    name = args.model
    print(f"{name} | Loading Alpaca training and validation features", flush=True)
    features = CACHE / name / "Alpaca" / "features"
    manifest = features / "train" / "index.json"
    index = read(manifest) if manifest.is_file() else {}
    if "entropy_threshold" not in index:
        raise ValueError(
            f"Run python prepare/features.py --model {name} --dataset Alpaca --split train"
        )
    train_rows = load_groups(name, "train")
    valid_rows = load_groups(name, "validation")
    width = train_rows[0][0][0].shape[-1]
    stats = training_statistics(train_rows, index["entropy_threshold"])
    model = TWICE(width, stats).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    identity = {
        "target": name,
        "dataset": "Alpaca",
        "seed": args.seed,
        "steps": [0, model.second_step],
        "prefill": "mean-3",
        "supervision": "trajectory_total",
        "lr_schedule": [[0, args.lr], [FIRST_PHASE_EPOCHS, SECOND_PHASE_LR]],
        "batch_size": args.batch_size,
        "features": {
            split: sha256(features / split / "index.json")
            for split in ("train", "validation")
        },
    }
    run = f"seed-{args.seed}"
    folder = ROOT / "ckpt" / name
    work = CACHE / "train" / name / run
    resume = work / "resume.pt"
    best = work / "best.pt"
    start = 0
    lowest = math.inf
    anchors = None
    if args.resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity or not best.is_file():
            raise ValueError("Saved training state does not match this run")
        start, lowest = state["epoch"], state["lowest"]
        anchors = state.get("anchors")
        if start > FIRST_PHASE_EPOCHS and anchors is None:
            raise ValueError("Missing first-phase predictions in the training checkpoint")
        if anchors is not None and (start < FIRST_PHASE_EPOCHS or anchors.shape != (len(train_rows),)):
            raise ValueError("First-phase predictions do not match the training data")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state

    for epoch in range(start, args.epochs):
        if epoch == FIRST_PHASE_EPOCHS and anchors is None:
            anchors = prefill_anchors(model, train_rows, args.batch_size)
        lr = args.lr if epoch < FIRST_PHASE_EPOCHS else SECOND_PHASE_LR
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = np.random.default_rng([args.seed, epoch]).permutation(len(train_rows))
        model.train()
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            indices = order[i : i + args.batch_size]
            groups = [train_rows[j] for j in indices]
            anchor = anchors[indices].to(device) if anchors is not None else None
            actual = model.epsilon.new_tensor([group[0][3] for group in groups])
            optimizer.zero_grad(set_to_none=True)
            out = forward(model, [row for group in groups for row in group])
            loss = prediction_loss(model, out, actual, anchor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(groups)
        metrics, _ = evaluate(model, valid_rows, args.batch_size)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | lr {lr:g} | loss {total / len(order):.5f} | "
            f"validation MAE {metrics['mae']:.3f} | tau-b {metrics['tau_b']:.4f}",
            flush=True,
        )
        if metrics["mae"] < lowest:
            lowest = metrics["mae"]
            store(
                best,
                {
                    "model": model.state_dict(),
                    "input_dim": width,
                    "train_statistics": stats,
                    "identity": identity,
                    "epoch": epoch + 1,
                    "validation": metrics,
                },
            )
        store(
            resume,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "anchors": anchors,
                "identity": identity,
                "epoch": epoch + 1,
                "lowest": lowest,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
        )

    bundle = torch.load(best, map_location="cpu", weights_only=True)
    if bundle["identity"] != identity:
        raise ValueError("Best checkpoint and training data do not match")
    model.load_state_dict(bundle["model"])
    model.eval().requires_grad_(False)
    _, training = evaluate(model, train_rows, args.batch_size)
    val, validation = evaluate(model, valid_rows, args.batch_size)
    fit = fit_calibration(training, validation)
    path = folder / f"mae{val['mae']:.1f}_kendall{val['tau_b']:.1f}.pt"
    store(path, bundle)
    digest = sha256(path)
    fit.update(dataset="Alpaca", epsilon=int(model.epsilon.item()), checkpoint_sha256=digest)
    save(
        folder / "policy.json",
        {
            "target": name,
            "seed": args.seed,
            "checkpoint": path.name,
            "sha256": digest,
            "decode_step": model.second_step,
            "confidence": {"percent": 10, "calibration": fit},
        },
    )
    load_checkpoint(path)
    print(f"Saved epoch {bundle['epoch']} to {path}", flush=True)


def main():
    cli = argparse.ArgumentParser(description="Train TWICE on Alpaca.")
    cli.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--lr", type=float, default=2e-5)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.seed < 0:
        cli.error("Use positive training parameters and a nonnegative seed.")
    train(args)


if __name__ == "__main__":
    main()
