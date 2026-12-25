import argparse
import hashlib
import json
from collections import Counter

from .runtime import ROOT

CACHE = ROOT / "cache"
MODELS = json.loads((ROOT / "prepare" / "models.json").read_text(encoding="utf-8"))
DEFAULT_MODEL = "Llama-3.2-3B-Instruct"
COUNTS = {
    "Alpaca": {"train": 10000, "validation": 10000, "test": 32002},
    "GSM8K": {"test": 8792},
}


def datasets(name):
    return (name,) if name else tuple(COUNTS)


def parser(description, *, prog=None, all_models=False):
    cli = argparse.ArgumentParser(prog=prog, description=description)
    cli.add_argument(
        "--model",
        choices=[*MODELS, "all"] if all_models else MODELS,
        default=DEFAULT_MODEL,
        help="Target language model",
    )
    cli.add_argument("--dataset", choices=COUNTS, help="Prompt dataset")
    return cli


def require_files(model, dataset, stage, *paths):
    for path in paths:
        if not path.is_file():
            raise SystemExit(
                f"Missing {path}. Run this command from the repository root first:\n"
                f"python prepare/{stage}.py --model {model} --dataset {dataset}"
            )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prompts(model, dataset):
    path = CACHE / model / dataset / "prompts.json"
    require_files(model, dataset, "splits", path)
    data = read(path)
    rows = data["records"]
    fingerprint = digest([(r["prompt_id"], r["input_ids"]) for r in rows])
    expected = (model, dataset, MODELS[model]["revision"], fingerprint)
    if (data["model"], data["dataset"], data["revision"], data["token_hash"]) != expected:
        raise ValueError("Unexpected model or prompt tokens")
    if len({r["prompt_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate prompt ID")
    if Counter(r["split"] for r in rows) != COUNTS[dataset]:
        raise ValueError("Unexpected split sizes")
    return data
