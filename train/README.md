# Training

## Files

| File | Purpose |
| --- | --- |
| [train.py](train.py) | Train the length predictor on Alpaca-Train and save the checkpoint with the lowest MAE on Alpaca-Valid. |

## Training settings

After [preparing Alpaca](../prepare/README.md), set `MODEL` to the target LLM you used to generate the responses. Run the commands below from the repository root.

```bash
MODEL=Llama-3.2-3B-Instruct
```

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `Llama-3.2-3B-Instruct` | Choose `Llama-3.2-3B-Instruct`, `Llama-3-8B-Instruct`, or `Qwen3-4B`. |

## Train the length predictor

Run the following command to train the length predictor on the 10,000 prompts in Alpaca-Train. The script reads the features and response lengths from `cache/$MODEL/Alpaca/` and keeps the target LLM weights fixed.

```bash
python train/train.py --model "$MODEL"
```

After each epoch, the script evaluates the length predictor on the 10,000 prompts in Alpaca-Valid. It prints the training loss, validation MAE, and Kendall’s tau-b.

If training stops before completion, add `--resume` to the command above to resume from the last completed epoch.

## Training outputs

The script selects the checkpoint with the lowest validation MAE and saves two files together in a subdirectory of `ckpt/$MODEL/Alpaca/`.

| File | Purpose |
| --- | --- |
| `mae<MAE>_kendall<tau>.pt` | Store the trained length predictor weights and training statistics. |
| `policy.json` | Store the scheduling policy for the selected checkpoint. |

When training finishes, the script prints the path to the `.pt` file. Use this path as `CKPT` in [Evaluation](../evaluate/README.md).
