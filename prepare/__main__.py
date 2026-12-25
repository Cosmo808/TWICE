import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import subprocess

from model.data import MODELS, ROOT, datasets, parser
from prepare.download import download_dataset, download_model


def main():
    cli = parser("Prepare prompts, responses, labels and TWICE features.", all_models=True)
    args = cli.parse_args()
    models = tuple(MODELS) if args.model == "all" else (args.model,)
    for dataset in datasets(args.dataset):
        download_dataset(dataset)
    for target in models:
        print(f"Preparing {target}", flush=True)
        download_model(target)
        for dataset in datasets(args.dataset):
            for stage in ("splits", "generate", "labels", "features"):
                print(f"{target} | {dataset} | {stage}", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        f"prepare/{stage}.py",
                        "--model",
                        target,
                        "--dataset",
                        dataset,
                    ],
                    cwd=ROOT,
                    check=True,
                )


if __name__ == "__main__":
    main()
