import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoConfig, AutoTokenizer

from model.data import (
    CACHE,
    COUNTS,
    MODELS,
    datasets,
    digest,
    parser,
    read,
    require_files,
    save,
)
from prepare.download import ALPACA_SHA, GSM_FILES, GSM_REV, sha256


def alpaca(source):
    path = source / "alpaca_data.json"
    if sha256(path) != ALPACA_SHA:
        raise ValueError(path)
    texts = [
        r["instruction"] + ("\n\n" + r["input"] if r["input"].strip() else "") for r in read(path)
    ]
    groups = defaultdict(list)
    for i, text in enumerate(texts):
        groups[text].append(i)
    duplicates = [g for g in groups.values() if len(g) > 1]
    singles = [g[0] for g in groups.values() if len(g) == 1]
    rng = np.random.default_rng(42)
    rng.shuffle(duplicates)
    rng.shuffle(singles)
    splits = [None] * len(texts)
    capacity = COUNTS["Alpaca"].copy()
    for group in duplicates:
        eligible = [s for s in capacity if capacity[s] >= len(group)]
        weights = np.array([capacity[s] for s in eligible], dtype=float)
        split = str(rng.choice(eligible, p=weights / weights.sum()))
        for i in group:
            splits[i] = split
        capacity[split] -= len(group)
    offset = 0
    for split, count in capacity.items():
        for i in singles[offset : offset + count]:
            splits[i] = split
        offset += count
    return [
        {"prompt_id": f"alpaca:{ALPACA_SHA[:16]}:{i}", "split": splits[i], "content": text}
        for i, text in enumerate(texts)
    ]


def gsm8k(source):
    rows = []
    for name, fingerprint in GSM_FILES.items():
        if sha256(source / name) != fingerprint:
            raise ValueError(name)
        source_split = name.split("-")[0]
        questions = pq.read_table(source / name, columns=["question"])["question"].to_pylist()
        for i, text in enumerate(questions):
            rows.append(
                {
                    "prompt_id": f"GSM8K:{GSM_REV}:main:{source_split}:{i}",
                    "split": "test",
                    "content": text,
                }
            )
    return rows


def prepare(model, dataset):
    spec = MODELS[model]
    path = CACHE / "models" / model
    sources = ["alpaca_data.json"] if dataset == "Alpaca" else GSM_FILES
    require_files(
        model,
        dataset,
        "download",
        path / "config.json",
        path / "tokenizer.json",
        *(CACHE / "sources" / name for name in sources),
    )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    rows = (alpaca if dataset == "Alpaca" else gsm8k)(CACHE / "sources")
    if Counter(r["split"] for r in rows) != COUNTS[dataset]:
        raise ValueError("Unexpected split sizes")
    for i in range(0, len(rows), 512):
        batch = rows[i : i + 512]
        chats = [[{"role": "user", "content": row["content"]}] for row in batch]
        tokens = tokenizer.apply_chat_template(
            chats, tokenize=True, add_generation_prompt=True, **spec["template"]
        )
        for row, ids in zip(batch, tokens, strict=True):
            row["input_ids"] = ids
    maximum = max(len(r["input_ids"]) for r in rows) + 4096
    if maximum > config.max_position_embeddings:
        raise ValueError("Prompt plus reply exceeds the model context window")
    token_hash = digest([(r["prompt_id"], r["input_ids"]) for r in rows])
    output = CACHE / model / dataset / "prompts.json"
    save(
        output,
        {
            "model": model,
            "dataset": dataset,
            "revision": spec["revision"],
            "token_hash": token_hash,
            "max_model_len": maximum,
            "records": rows,
        },
    )
    return output


if __name__ == "__main__":
    args = parser(
        "Reconstruct request IDs, data partitions and chat-template token IDs.",
        prog="python prepare/splits.py",
    ).parse_args()
    for dataset in datasets(args.dataset):
        print(prepare(args.model, dataset))
