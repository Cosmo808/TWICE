import sys
from pathlib import Path

MODEL = "Llama-3.2-3B-Instruct"
DATASET = "Alpaca"
CHECKPOINTS = {
    "Llama-3.2-3B-Instruct": "ckpt/Llama-3.2-3B-Instruct/Alpaca/mae63.6_kendall0.8.pt",
    "Llama-3-8B-Instruct": "ckpt/Llama-3-8B-Instruct/Alpaca/mae59.1_kendall0.8.pt",
    "Qwen3-4B": "ckpt/Qwen3-4B/Alpaca/mae100.2_kendall0.8.pt",
}

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import argparse

import torch

from model.checkpoints import (
    add_checkpoint_options,
    check_target,
    checkpoint_path,
    load_predictor,
)
from model.data import CACHE, COUNTS, datasets
from model.metrics import length_metrics
from prepare.features import build, feature_rows


@torch.inference_mode()
def evaluate_prefill(model, target, dataset):
    split = "test"
    if not (CACHE / target / dataset / "features" / split / "index.json").is_file():
        print(f"{target} | {dataset} | Preparing test features", flush=True)
        build(target, dataset, split)
    actual, predicted = [], []
    batch = []

    def predict():
        h, e, sizes, lengths = zip(*batch, strict=True)
        predicted.extend(model(h, e, sizes).length[:, 0].tolist())
        actual.extend(sum(y) / 3 for y in lengths)
        batch.clear()

    for (_, draw), hidden, entropy, n, labels in feature_rows(target, dataset, split):
        if draw == 0:
            batch.append((hidden[:n], entropy[:n], n, labels))
        if len(batch) == 32:
            predict()
    if batch:
        predict()
    if len(actual) != COUNTS[dataset][split]:
        raise ValueError("Unexpected request count")
    mae, tau = length_metrics(actual, predicted)
    return len(actual), mae, tau


def main():
    cli = argparse.ArgumentParser(description="Evaluate TWICE output length predictions.")
    add_checkpoint_options(cli, MODEL, CHECKPOINTS)
    cli.add_argument("--dataset", choices=COUNTS, default=DATASET)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    path = checkpoint_path(args)
    model, identity = load_predictor(path, args.device)
    check_target(args, identity)
    print(f"TWICE length predictor: {path}", flush=True)
    print("Dataset | Requests | MAE | Kendall's tau-b", flush=True)
    for dataset in datasets(args.dataset):
        count, mae, tau = evaluate_prefill(model, identity["target"], dataset)
        print(f"{dataset} | {count} | {mae:.4f} | {tau:.4f}", flush=True)


if __name__ == "__main__":
    main()
