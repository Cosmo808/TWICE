# Evaluation

## Files

| File | Purpose |
| --- | --- |
| [length.py](length.py) | Evaluate initial output length predictions using MAE and Kendall’s tau-b. |
| [serving.py](serving.py) | Measure end-to-end latency, time to first token, and throughput with vLLM. |

## Evaluation settings

After [preparing the dataset](../prepare/README.md), specify the target LLM, dataset, and checkpoint. Run the commands below from the repository root. This example uses the [provided checkpoint](../ckpt/README.md) for Llama-3.2-3B-Instruct on Alpaca-Test.

```bash
MODEL=Llama-3.2-3B-Instruct
DATASET=Alpaca
CKPT="ckpt/$MODEL/Alpaca"
```

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `Llama-3.2-3B-Instruct` | Choose `Llama-3.2-3B-Instruct`, `Llama-3-8B-Instruct`, or `Qwen3-4B`. |
| `--dataset` | `Alpaca` | Use `Alpaca` for Alpaca-Test or `GSM8K` for GSM8K. |
| `--checkpoint` | [Alpaca checkpoint](../ckpt/README.md) | Use the directory shown above or the `.pt` path printed by the [training script](../train/README.md). |

To evaluate the [GSM8K fine-tuned checkpoint](../ckpt/README.md#loading-a-checkpoint), set `DATASET=GSM8K` and `CKPT="ckpt/$MODEL/GSM8K"` before running either command below.

## Run the evaluation

### 1. Output length prediction

Run the following command to compare the initial prediction for each prompt with the mean length of its three responses. The script reports MAE in tokens and Kendall’s tau-b.

```bash
python evaluate/length.py --model "$MODEL" --dataset "$DATASET" --checkpoint "$CKPT"
```

### 2. Online LLM serving

Run the following command to measure mean end-to-end latency (s) and mean time to first token (ms) under low, medium, and high workloads. The script measures throughput (output tokens/s) separately at saturation.

```bash
python evaluate/serving.py --model "$MODEL" --dataset "$DATASET" --checkpoint "$CKPT"
```
