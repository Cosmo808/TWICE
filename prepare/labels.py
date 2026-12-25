import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import json

import pyarrow as pa
import pyarrow.parquet as pq

from model.data import CACHE, datasets, parser, prompts, read, require_files
from prepare.generate import (
    DRAWS,
    SAMPLING,
    check_database,
    read_responses,
    response_seed,
)


def materialize(model, dataset):
    data = prompts(model, dataset)
    folder = CACHE / model / dataset
    require_files(model, dataset, "generate", folder / "generations.sqlite")
    require_files(model, dataset, "download", CACHE / "models" / model / "config.json")
    index = {r["prompt_id"]: {} for r in data["records"]}
    vocab = read(CACHE / "models" / model / "config.json")["vocab_size"]
    with read_responses(folder / "generations.sqlite") as db:
        check_database(db, data)
        for pid, j, seed, n, raw, reason, capped, status in db.execute(
            "SELECT prompt_id,sample_index,seed,length,token_ids,finish_reason,capped,status FROM responses"
        ):
            if pid not in index or j not in DRAWS or j in index[pid]:
                raise ValueError(f"Unexpected response: {pid}, draw {j}")
            if seed != response_seed(data["revision"], pid, j) or status != "complete":
                raise ValueError(f"Incorrect seed or response status: {pid}, draw {j}")
            tokens = json.loads(raw)
            if (
                not 0 < n <= SAMPLING["max_tokens"]
                or len(tokens) != n
                or not 0 <= min(tokens) <= max(tokens) < vocab
                or reason not in ("length", "stop")
                or capped != (reason == "length")
            ):
                raise ValueError(f"Invalid token sequence: {pid}, draw {j}")
            index[pid][j] = n

    labels = []
    for row in data["records"]:
        pid = row["prompt_id"]
        lengths = index[pid]
        if set(lengths) != set(DRAWS):
            raise ValueError(f"Missing responses: {pid}")
        labels.append(
            dict(
                prompt_id=pid,
                split=row["split"],
                label_mean=sum(lengths.values()) / 3,
                **{f"label_length_{j}": lengths[j] for j in DRAWS},
            )
        )
    output = folder / "labels.parquet"
    tmp = output.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(labels), tmp)
    tmp.replace(output)
    return output


if __name__ == "__main__":
    args = parser(
        "Validate the saved token sequences and compute prompt-level training labels.",
        prog="python prepare/labels.py",
    ).parse_args()
    for dataset in datasets(args.dataset):
        print(materialize(args.model, dataset))
