# TWICE checkpoints

## Files

| File | Purpose |
| --- | --- |
| `mae<MAE>_kendall<tau>.pt` | Store the trained length predictor weights and training statistics. |
| `policy.json` | Store the scheduling policy for the matching weights. |

## Checkpoint locations

For each target LLM, the default checkpoint for both Alpaca-Test and GSM8K is in `ckpt/$MODEL/Alpaca/`. Place the provided `.pt` file and its matching `policy.json` together in this directory.

| Target LLM | `Alpaca/` (default) | `GSM8K/` (fine-tuned on GSM8K) |
| --- | --- | --- |
| Llama-3.2-3B-Instruct | `mae63.6_kendall0.8.pt` | `mae28.0_kendall0.5.pt` |
| Llama-3-8B-Instruct | `mae59.1_kendall0.8.pt` | `mae29.5_kendall0.5.pt` |
| Qwen3-4B | `mae100.2_kendall0.8.pt` | `mae50.2_kendall0.6.pt` |

The [training script](../train/README.md) saves each new checkpoint and its policy together in a separate run directory. The filename records validation MAE and Kendall’s tau-b rounded to one decimal place.

## Loading a checkpoint

The [evaluation scripts](../evaluate/README.md) accept either a directory or a `.pt` file through `--checkpoint`. Length prediction uses the weights alone. Online serving also loads `policy.json` from the same directory and checks that it matches the weights.

To evaluate the GSM8K checkpoint, use `DATASET=GSM8K` and `CKPT="ckpt/$MODEL/GSM8K"`. The 8,792 prompts include examples used for fine-tuning. The filename reports validation scores at the second prediction, while `evaluate/length.py` reports initial predictions across the selected dataset.
