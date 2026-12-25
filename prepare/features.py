import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import hashlib
import io
import json

import numpy as np
import pyarrow.parquet as pq
import torch

from model.data import (
    CACHE,
    COUNTS,
    datasets,
    digest,
    parser,
    prompts,
    read,
    require_files,
    save,
)
from model.inference import FrozenLLM
from model.predictor import TWICE
from prepare.generate import check_database, read_responses, response_seed

SPLITS = ("train", "validation", "test")


def examples(model, dataset, split):
    if split not in COUNTS[dataset]:
        raise ValueError(f"Unsupported split for {dataset}: {split}")
    data = prompts(model, dataset)
    folder = CACHE / model / dataset
    require_files(model, dataset, "generate", folder / "generations.sqlite")
    require_files(model, dataset, "labels", folder / "labels.parquet")
    labels = pq.read_table(folder / "labels.parquet").to_pylist()
    rows = {}
    for prompt, label in zip(data["records"], labels, strict=True):
        pid = prompt["prompt_id"]
        group = prompt["split"]
        if (pid, group) != (label["prompt_id"], label["split"]):
            raise ValueError(f"Misaligned prompt or label: {pid}")
        lengths = tuple(label[f"label_length_{j}"] for j in range(3))
        if sum(lengths) / 3 != label["label_mean"]:
            raise ValueError(f"Invalid label mean: {pid}")
        if group == split:
            rows[pid] = (prompt["input_ids"], lengths)
    return data, rows


def inputs(model, dataset, split):
    data, rows = examples(model, dataset, split)
    path = CACHE / model / dataset / "generations.sqlite"
    copies = 3 if split == "train" else 1
    records = {}
    with read_responses(path) as db:
        check_database(db, data)
        query = """SELECT prompt_id,sample_index,seed,length,token_ids FROM responses
                   WHERE status='complete' AND sample_index < ?"""
        for pid, j, seed, n, text in db.execute(query, (copies,)):
            if pid not in rows:
                continue
            prompt, lengths = rows[pid]
            tokens = json.loads(text)
            if (
                not 0 <= j < copies
                or len(tokens) != n
                or lengths[j] != n
                or seed != response_seed(data["revision"], pid, j)
            ):
                raise ValueError(f"Inconsistent response: {pid}")
            if n < 1:
                raise ValueError(f"Empty response: {pid}")
            end = n - 1 if split == "train" and j == 0 else min(TWICE.second_step, n - 1)
            records[pid, j] = (prompt + tokens[:end], len(prompt), lengths)
    if len(records) != len(rows) * copies:
        raise ValueError("Missing reply prefixes")
    return {key: records[key] for key in sorted(records, key=lambda k: (len(records[k][0]), k))}


def load_shard(path, fingerprint):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise ValueError(f"Feature checksum mismatch: {path}")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def visible_size(record):
    ids, prompt_size, _ = record
    return min(len(ids), prompt_size + TWICE.second_step)


def build(model, dataset, split, engine=None):
    records = inputs(model, dataset, split)
    root = CACHE / model / dataset / "features" / split
    root.mkdir(parents=True, exist_ok=True)
    keys = list(records)
    files = []
    training_entropy = []
    prefix = "trajectory" if split == "train" else "part"
    for start in range(0, len(keys), 256):
        group = keys[start : start + 256]
        path = root / f"{prefix}-{start:05d}.pt"
        receipt = path.with_suffix(".json")
        source = digest([(key, records[key]) for key in group])
        if receipt.exists():
            meta = read(receipt)
            if meta["input"] != source or meta["file"] != path.name:
                raise ValueError(f"Stale features: {path}")
            block = load_shard(path, meta["sha256"])
        else:
            if engine is None:
                engine = FrozenLLM(CACHE / "models" / model)
            hidden, entropy, first_draw = [], [], []
            cursor = 0
            while cursor < len(group):
                end = cursor + 1
                while (
                    end < len(group)
                    and end - cursor < 64
                    and (end + 1 - cursor) * len(records[group[end]][0]) <= 4096
                ):
                    end += 1
                batch = group[cursor:end]
                sequences = [records[key][0] for key in batch]
                h, e = engine.extract(sequences)
                sizes = list(map(len, sequences))
                states = []
                for key, row, values in zip(batch, h.split(sizes), e.split(sizes), strict=True):
                    size = visible_size(records[key])
                    states.append(row[:size])
                    entropy.append(values[:size])
                    if split == "train" and key[1] == 0:
                        first_draw.append(values)
                hidden.append(torch.cat(states))
                cursor = end
            block = {
                "keys": group,
                "sizes": [visible_size(records[key]) for key in group],
                "hidden": torch.cat(hidden),
                "entropy": torch.cat(entropy),
            }
            if split == "train":
                block["training_entropy"] = torch.cat(first_draw) if first_draw else torch.empty(0)
            buffer = io.BytesIO()
            torch.save(block, buffer)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(buffer.getbuffer())
            tmp.replace(path)
            meta = {
                "input": source,
                "file": path.name,
                "sha256": hashlib.sha256(buffer.getbuffer()).hexdigest(),
            }
            save(receipt, meta)
        if split == "train":
            training_entropy.append(block["training_entropy"])
        files.append(meta)
    index = {"model": model, "dataset": dataset, "split": split, "files": files}
    if split == "train":
        values = torch.cat(training_entropy).float().numpy()
        if len(values) != sum(len(records[key][0]) for key in keys if key[1] == 0):
            raise ValueError("Missing training entropy values")
        index["entropy_threshold"] = float(np.quantile(values, 0.9))
    save(root / "index.json", index)
    return root


def feature_rows(model, dataset, split):
    root = CACHE / model / dataset / "features" / split
    require_files(model, dataset, "features", root / "index.json")
    meta = read(root / "index.json")
    if (meta["model"], meta["dataset"], meta["split"]) != (model, dataset, split):
        raise ValueError("Feature manifest does not match the requested split")
    records = inputs(model, dataset, split)
    seen = set()
    for item in meta["files"]:
        block = load_shard(root / item["file"], item["sha256"])
        keys = block["keys"]
        if digest([(key, records[key]) for key in keys]) != item["input"]:
            raise ValueError("Feature inputs have changed")
        hidden = block["hidden"].split(block["sizes"])
        entropy = block["entropy"].split(block["sizes"])
        for key, h, e in zip(keys, hidden, entropy, strict=True):
            _, size, lengths = records[key]
            if key in seen or len(h) != visible_size(records[key]):
                raise ValueError(f"Invalid feature row: {key}")
            seen.add(key)
            yield key, h, e, size, lengths
    if seen != set(records):
        raise ValueError("Missing feature rows")


if __name__ == "__main__":
    cli = parser(
        "Cache token states for predictor training and evaluation.",
        prog="python prepare/features.py",
    )
    cli.add_argument(
        "--split",
        choices=SPLITS,
        help="Alpaca supports train, validation and test. GSM8K supports test only.",
    )
    args = cli.parse_args()
    if args.dataset and args.split and args.split not in COUNTS[args.dataset]:
        cli.error(f"{args.dataset} only supports --split test")
    for dataset in datasets(args.dataset):
        for split in COUNTS[dataset]:
            if not args.split or args.split == split:
                print(build(args.model, dataset, split), flush=True)
