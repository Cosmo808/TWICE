# Preparation

## Files

| File | Purpose |
| --- | --- |
| [download.py](download.py) | Download the dataset, target LLM and tokenizer. |
| [splits.py](splits.py) | Assign prompts to dataset splits and tokenize them with the model's chat template. |
| [generate.py](generate.py) | Generate and save three responses per prompt. |
| [labels.py](labels.py) | Compute the individual response lengths and their mean. |
| [features.py](features.py) | Extract the hidden states and token entropy that TWICE uses to predict response length. |
| [`__main__.py`](__main__.py) | Run the five scripts above in order. |
| [models.json](models.json) | Specify model repositories, revisions, checksums and chat template settings. |

## Prepare a dataset for a target LLM

Run the commands below from the repository root. First, specify the target LLM and dataset. The example below prepares Alpaca for Llama-3.2-3B-Instruct.

```bash
MODEL=Llama-3.2-3B-Instruct
DATASET=Alpaca
```

| Variable | Accepted values |
| --- | --- |
| `MODEL` | `Llama-3.2-3B-Instruct`, `Llama-3-8B-Instruct`, `Qwen3-4B` |
| `DATASET` | `Alpaca`, `GSM8K` |

Run the following command to complete the five steps below in order. You can also run each step separately.

```bash
python prepare/__main__.py --model "$MODEL" --dataset "$DATASET"
```

Omit `--dataset` to prepare both datasets for the selected model. To prepare both datasets for all three models, run `python prepare/__main__.py --model all`.

## 1. Download the dataset and target model

Run the following command to download the dataset, model weights, and tokenizer. The script reuses files already in `cache/`.

```bash
python prepare/download.py --model "$MODEL" --dataset "$DATASET"
```

The script saves the dataset in `cache/sources/` and the model weights and tokenizer in `cache/models/$MODEL/`.

For Llama, the downloader tries Meta’s repository first. If the download fails, it uses [fanherodev](https://huggingface.co/fanherodev/Llama-3.2-3B-Instruct) for Llama 3.2 3B or [camenduru](https://huggingface.co/camenduru/Meta-Llama-3-8B-Instruct) for Llama 3 8B.

## 2. Prepare the prompts

After downloading the dataset and tokenizer, run the following command to prepare and tokenize the prompts.

```bash
python prepare/splits.py --model "$MODEL" --dataset "$DATASET"
```

For **Alpaca**, the script combines each instruction with its optional input to form a prompt. It randomly splits the prompts into training, validation, and test sets using a fixed seed. Identical prompts stay in the same split.

For **GSM8K**, the script combines the questions from both source files into one test set. Each question forms a single prompt.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Alpaca | 10,000 | 10,000 | 32,002 |
| GSM8K | — | — | 8,792 |

The script applies the target LLM’s chat template and saves the prompts and their token IDs in `cache/$MODEL/$DATASET/prompts.json`. For Qwen3-4B, thinking mode is disabled.

## 3. Generate three responses per prompt

Run the following command to generate three responses for each prompt in `prompts.json` with vLLM.

```bash
python prepare/generate.py --model "$MODEL" --dataset "$DATASET"
```

vLLM uses three different seeds per prompt, a temperature of 0.6, a top-p value of 0.9, and a limit of 4,096 tokens per response.

The script saves each response as token IDs in `cache/$MODEL/$DATASET/generations.sqlite`, together with its request ID, sample index, seed, length and stop reason. Rerun the command after an interruption to resume from the last saved batch.

## 4. Compute length labels

After generation, run the following command to count the output tokens in each response and compute the mean of the three lengths for each prompt.

```bash
python prepare/labels.py --model "$MODEL" --dataset "$DATASET"
```

The script saves the three lengths and their mean in `cache/$MODEL/$DATASET/labels.parquet`, with one row per prompt.

## 5. Extract features for TWICE

Run the following command to extract the hidden states and token entropy used for length prediction. On Alpaca-Train, the script also computes the entropy threshold for the spiking neurons.

```bash
python prepare/features.py --model "$MODEL" --dataset "$DATASET"
```

The script processes all available splits by default. To process a single split, add `--split train`, `--split validation`, or `--split test`. GSM8K has only a test split.

The script saves feature batches in `cache/$MODEL/$DATASET/features/<split>/`. Once extraction finishes, `index.json` lists the batches to load for training or evaluation.
