import hashlib
import subprocess
from pathlib import Path, PureWindowsPath

import torch

from .data import MODELS, ROOT, read
from .predictor import TWICE


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_policy(path):
    path = Path(path)
    manifest = path.with_name("policy.json")
    if not manifest.is_file():
        raise FileNotFoundError(f"Serving requires the matching policy.json next to {path}")
    policy = read(manifest)
    digest = sha256(path)
    if (
        digest != policy["sha256"]
        or digest != policy["confidence"]["calibration"]["checkpoint_sha256"]
    ):
        raise ValueError(f"Confidence calibration does not match the weights in {path}")
    if policy["decode_step"] != TWICE.second_step:
        raise ValueError("Incorrect prediction step in policy.json")
    confidence = policy["confidence"]
    percentile = confidence.setdefault("percent", 10)
    if str(percentile) not in confidence["calibration"]["cuts"]:
        raise ValueError(f"Missing calibrated confidence threshold for percentile {percentile}")
    return policy


def load_predictor(path, device="cpu"):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    identity = bundle["identity"]
    predictor = TWICE(bundle["input_dim"], bundle["train_statistics"])
    predictor.load_state_dict(bundle["model"], strict=True)
    return predictor.to(device).eval(), identity


def load_checkpoint(path, device="cpu"):
    policy = load_policy(path)
    predictor, identity = load_predictor(path, device)
    if any(identity[k] != policy[k] for k in ("target", "seed")):
        raise ValueError("Checkpoint and policy use different training settings")
    if "dataset" in policy and policy["dataset"] != identity["dataset"]:
        raise ValueError("Checkpoint and policy use different training datasets")
    calibration = policy["confidence"]["calibration"]
    if "epsilon" in calibration and calibration["epsilon"] != predictor.epsilon.item():
        raise ValueError("Confidence calibration uses a different error tolerance")
    if "steps" in identity and policy["decode_step"] not in identity["steps"]:
        raise ValueError("The predictor does not support the policy's decode step")
    return predictor, policy, identity


def add_checkpoint_options(cli, default_model, checkpoints):
    if default_model not in checkpoints:
        cli.error(f"Unknown model {default_model}. Choose one of {', '.join(checkpoints)}.")
    cli.set_defaults(default_model=default_model, checkpoints=checkpoints)
    cli.add_argument("--model", choices=checkpoints, help=f"Target LLM (default: {default_model})")
    cli.add_argument("--seed", type=int, help="Check the training seed of the selected checkpoint")
    cli.add_argument(
        "--checkpoint",
        type=Path,
        metavar="PATH",
        help="Path to a TWICE .pt file or its directory",
    )


def checkpoint_path(args):
    target = args.model or args.default_model
    path = Path(args.checkpoint if args.checkpoint is not None else args.checkpoints[target])
    windows_path = PureWindowsPath(path)
    if windows_path.is_absolute() and not path.is_absolute():
        path = Path(
            subprocess.check_output(
                ["wslpath", "-a", windows_path.as_posix()], text=True
            ).strip()
        )
    elif not path.is_absolute():
        path = ROOT / windows_path.as_posix()
    if path.is_dir():
        folder = path
        manifest = folder / "policy.json"
        if manifest.is_file():
            path = folder / read(manifest)["checkpoint"]
        else:
            files = list(folder.glob("*.pt"))
            if len(files) != 1:
                raise FileNotFoundError(
                    f"Found {len(files)} checkpoints in {folder}. Select a file with --checkpoint."
                )
            path = files[0]
    if not path.is_file():
        raise FileNotFoundError(f"Missing TWICE weights: {path}. Select a file with --checkpoint.")
    return path.resolve()


def check_target(args, identity):
    expected = args.model or (args.default_model if args.checkpoint is None else None)
    if identity["target"] not in MODELS or (expected and expected != identity["target"]):
        raise ValueError("Checkpoint and target LLM do not match")
    if args.seed is not None and identity["seed"] != args.seed:
        raise ValueError(f"No predictor for seed {args.seed}. Check the training directory.")


def resolve_checkpoint(args):
    path = checkpoint_path(args)
    policy = load_policy(path)
    check_target(args, policy)
    return path, policy
