import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from importlib.metadata import version

from model.data import CACHE, MODELS, datasets, parser, prompts, require_files

SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.9,
    "top_k": -1,
    "repetition_penalty": 1.0,
    "max_tokens": 4096,
    "ignore_eos": False,
    "n": 1,
}
DRAWS = (0, 1, 2)


@contextmanager
def read_responses(path):
    if (
        hasattr(sqlite3.Connection, "deserialize")
        and path.stat().st_size < 512 * 1024**2
        and not any(path.with_name(path.name + ext).exists() for ext in ("-wal", "-journal"))
    ):
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(path.read_bytes())
            yield db
    else:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            yield db


def response_seed(revision, prompt_id, draw):
    key = f"static_pred_v1|42|{revision}|{prompt_id}|{draw}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**63 - 1)


def identity(data):
    return {
        "prompt_identity": data["token_hash"],
        "model_revision": data["revision"],
        "sampling": SAMPLING,
        "seed_algorithm": "sha256-first8-big-endian-mod-2^63minus1-v1",
    }


def check_database(db, data, engine=None):
    row = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    stored = json.loads(row[0]) if row else {}
    previous = stored.pop("engine", None)
    if not previous or stored != identity(data):
        raise ValueError("Generation cache does not match the prompts and sampling configuration")
    if engine is not None and previous != engine:
        raise ValueError(f"Cannot resume {previous} generations using {engine}")


def initialize(db, data):
    engine = "vllm-" + version("vllm").split("+")[0]
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        db.execute("""CREATE TABLE IF NOT EXISTS responses (
            prompt_id TEXT, sample_index INTEGER, seed INTEGER, length INTEGER,
            token_ids TEXT, finish_reason TEXT, stop_reason TEXT, capped INTEGER,
            status TEXT, PRIMARY KEY(prompt_id, sample_index))""")
        if not db.execute("SELECT 1 FROM responses LIMIT 1").fetchone():
            db.execute(
                "INSERT OR REPLACE INTO metadata VALUES ('identity', ?)",
                (json.dumps(dict(identity(data), engine=engine), sort_keys=True),),
            )
        check_database(db, data, engine)


def generate_batches(db, data, pending):
    from vllm import LLM, SamplingParams

    model = str(CACHE / "models" / data["model"])
    engine = LLM(
        model=model,
        tokenizer=model,
        dtype="bfloat16",
        seed=42,
        max_model_len=data["max_model_len"],
        max_num_seqs=64,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        generation_config="auto",
    )
    for start in range(0, len(pending), 256):
        batch = pending[start : start + 256]
        seeds = [response_seed(data["revision"], r["prompt_id"], j) for r, j in batch]
        results = engine.generate(
            [{"prompt_token_ids": r["input_ids"]} for r, _ in batch],
            [SamplingParams(seed=s, **SAMPLING) for s in seeds],
            use_tqdm=False,
        )
        with db:
            for (row, draw), seed, result in zip(batch, seeds, results, strict=True):
                if result.prompt_token_ids != row["input_ids"] or not result.finished:
                    raise RuntimeError(f"Unexpected generation for {row['prompt_id']}")
                (output,) = result.outputs
                tokens = list(output.token_ids)
                if not tokens or output.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"Invalid response for {row['prompt_id']}")
                db.execute(
                    "INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        row["prompt_id"],
                        draw,
                        seed,
                        len(tokens),
                        json.dumps(tokens),
                        output.finish_reason,
                        json.dumps(output.stop_reason),
                        int(output.finish_reason == "length"),
                        "complete",
                    ),
                )


def generate(model, dataset):
    data = prompts(model, dataset)
    path = CACHE / model / dataset / "generations.sqlite"
    expected = len(data["records"]) * len(DRAWS)
    if path.is_file() and path.stat().st_size:
        with read_responses(path) as previous:
            check_database(previous, data)
            keys = set(
                previous.execute(
                    "SELECT prompt_id, sample_index FROM responses WHERE status='complete'"
                )
            )
            wanted = {(r["prompt_id"], j) for r in data["records"] for j in DRAWS}
            if keys == wanted:
                return path
            if keys - wanted:
                raise ValueError("Unexpected responses in the generation cache")
    with closing(sqlite3.connect(path)) as db:
        initialize(db, data)
        done = set(
            db.execute("SELECT prompt_id, sample_index FROM responses WHERE status='complete'")
        )
        pending = [
            (r, j) for r in data["records"] for j in DRAWS if (r["prompt_id"], j) not in done
        ]
        if pending:
            require_files(
                model,
                dataset,
                "download",
                *(CACHE / "models" / model / name for name in MODELS[model]["files"]),
            )
            generate_batches(db, data, pending)
        if (
            db.execute("SELECT count(*) FROM responses WHERE status='complete'").fetchone()[0]
            != expected
        ):
            raise ValueError("Unexpected response count")
    return path


if __name__ == "__main__":
    args = parser(
        "Generate and checkpoint three token sequences per prompt with vLLM.",
        prog="python prepare/generate.py",
    ).parse_args()
    for dataset in datasets(args.dataset):
        print(generate(args.model, dataset))
