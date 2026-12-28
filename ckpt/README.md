# TWICE checkpoints

## Files

| File | Purpose |
| --- | --- |
| `*.pt` | Store the learned weights, length bins, entropy threshold, and loss parameters. |
| `policy.json` | Store the confidence calibration and scheduling settings for the matching weights. |

## Checkpoint locations

The archive includes each `.pt` file and its matching `policy.json` in the directory shown below. Use the same files for both datasets.

| Target LLM | Directory |
| --- | --- |
| Llama-3.2-3B-Instruct | `ckpt/Llama-3.2-3B-Instruct/` |
| Llama-3-8B-Instruct | `ckpt/Llama-3-8B-Instruct/` |
| Qwen3-4B | `ckpt/Qwen3-4B/` |

The [training script](../train/README.md) trains on Alpaca-Train and names its output `mae<MAE>_kendall<tau>.pt` using the second prediction on Alpaca-Valid.

For the included checkpoints, the two MAEs in `alpaca_mae<value>_gsm8k_mae<value>.pt` refer to the initial prediction on Alpaca-Test and GSM8K.

## Loading a checkpoint

The [evaluation scripts](../evaluate/README.md) accept a directory or a `.pt` file through `--checkpoint`. When given a directory, they load the file named in `policy.json`. If no policy is present, length prediction can load the only `.pt` file in the directory. Online serving always requires a matching `policy.json`.
