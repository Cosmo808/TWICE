import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import hashlib
from shutil import copyfile, copyfileobj
from urllib.error import URLError
from urllib.request import Request, urlopen

from model.data import CACHE, MODELS, datasets, parser

ALPACA_REV = "761dc5bfbdeeffa89b8bff5d038781a4055f796a"
ALPACA_SHA = "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM_FILES = {
    "test-00000-of-00001.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "train-00000-of-00001.parquet": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_alpaca(path):
    repo = "tatsu-lab/stanford_alpaca"
    raw = f"https://raw.githubusercontent.com/{repo}/{ALPACA_REV}/alpaca_data.json"
    api = f"https://api.github.com/repos/{repo}/contents/alpaca_data.json?ref={ALPACA_REV}"
    try:
        response = urlopen(raw)
    except URLError:
        response = urlopen(Request(api, headers={"Accept": "application/vnd.github.raw+json"}))
    tmp = path.with_suffix(".part")
    with response, tmp.open("wb") as stream:
        copyfileobj(response, stream)
    if sha256(tmp) != ALPACA_SHA:
        raise ValueError("Unexpected Alpaca revision")
    tmp.replace(path)


def download_dataset(dataset):
    from huggingface_hub import hf_hub_download

    source = CACHE / "sources"
    source.mkdir(parents=True, exist_ok=True)
    if dataset == "Alpaca":
        path = source / "alpaca_data.json"
        if not path.is_file():
            fetch_alpaca(path)
        elif sha256(path) != ALPACA_SHA:
            raise ValueError(path)
    else:
        for name, fingerprint in GSM_FILES.items():
            path = source / name
            if not path.is_file():
                cached = hf_hub_download(
                    "openai/gsm8k", "main/" + name, repo_type="dataset", revision=GSM_REV
                )
                tmp = path.with_suffix(".part")
                copyfile(cached, tmp)
                if sha256(tmp) != fingerprint:
                    raise ValueError(f"Unexpected GSM8K revision for {name}")
                tmp.replace(path)
            elif sha256(path) != fingerprint:
                raise ValueError(path)


def download_model(model):
    from huggingface_hub import hf_hub_download

    spec = MODELS[model]
    folder = CACHE / "models" / model
    source = spec
    for name in spec["files"]:
        if (folder / name).is_file():
            continue
        try:
            hf_hub_download(source["repo"], name, revision=source["revision"], local_dir=folder)
        except Exception:
            if "fallback" not in source:
                raise
            source = spec["fallback"]
            hf_hub_download(source["repo"], name, revision=source["revision"], local_dir=folder)
    return folder


if __name__ == "__main__":
    args = parser(
        "Download the target model and dataset.",
        prog="python prepare/download.py",
        all_models=True,
    ).parse_args()
    for dataset in datasets(args.dataset):
        download_dataset(dataset)
    print(f"Dataset files in {CACHE / 'sources'}")
    for target in tuple(MODELS) if args.model == "all" else (args.model,):
        folder = download_model(target)
        print(f"Model and tokenizer in {folder}")
