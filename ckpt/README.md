# TWICE checkpoints

## Files

| File | Purpose |
| --- | --- |
| `mae<MAE>_kendall<tau>.pt` | Store the trained length predictor weights and training statistics. |
| `policy.json` | Store the scheduling policy for the matching weights. |

## Checkpoint locations

Place the `.pt` file and its matching `policy.json` in the directory for the target LLM. Both Alpaca-Test and GSM8K use the same checkpoint.

| Target LLM | Directory |
| --- | --- |
| Llama-3.2-3B-Instruct | `ckpt/Llama-3.2-3B-Instruct/` |
| Llama-3-8B-Instruct | `ckpt/Llama-3-8B-Instruct/` |
| Qwen3-4B | `ckpt/Qwen3-4B/` |

The [training script](../train/README.md) names the weights after the validation MAE and Kendall’s tau-b at the second prediction, rounded to one decimal place.

## Loading a checkpoint

The [evaluation scripts](../evaluate/README.md) accept either a directory or a `.pt` file through `--checkpoint`. Length prediction uses the weights alone. Online serving also loads `policy.json` from the same directory and checks that it matches the weights.

The length evaluation reports the accuracy of the initial prediction on the selected dataset.
