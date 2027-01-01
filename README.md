# TWICE is Enough: Scheduling LLM Inference with Only Two Output Length Predictions

Official implementation for the ACL ARR January 2027 submission.

## 📖 Introduction

**TWICE** is a length-aware scheduling framework for efficient LLM serving with only two output length predictions per request.

- **Twice-Prediction Strategy.** TWICE performs an initial prediction before decoding and a second prediction at a selected decoding step to balance prediction accuracy and computational overhead.
- **Spike-Based Temporal Modeling.** TWICE uses an entropy-aware spiking model to capture the joint temporal evolution of token features and entropy during decoding.
- **Confidence-Based Scheduling.** TWICE identifies potentially mispredicted requests and prioritizes their decoding for timely prediction correction.

![TWICE predicts output length at prefill and during decoding, then uses prediction confidence to schedule requests.](assets/twice-method.png)

## 📂 Repository Layout

| Directory | Contents |
| --- | --- |
| [prepare/](prepare/README.md) | Scripts for downloading models and datasets, generating responses, computing length labels, and extracting features. |
| [model/](model/README.md) | Python modules for output length prediction, entropy-aware temporal modeling, and confidence-based scheduling. |
| [train/](train/README.md) | Script for training the length predictor on Alpaca. |
| [evaluate/](evaluate/README.md) | Evaluation scripts for output length prediction and online LLM serving. |
| [ckpt/](ckpt/README.md) | One length predictor and its scheduling policy per target LLM. |
| `cache/` | Cached files and intermediate results from preparation and training. |

## 🛠️ Requirements

We run all experiments on Ubuntu 24.04 with a single NVIDIA RTX 5090 GPU (32 GB) and use BF16 precision for all target LLMs.

| Software | Version |
| --- | --- |
| Python | 3.11 |
| CUDA | 12.8 |
| PyTorch | 2.9.0 |
| vLLM | 0.11.1 |
| Transformers | 4.57.1 |
| SpikingJelly | 0.0.0.0.14 |

From the repository root, create a Python environment and install the dependencies listed in [requirements.txt](requirements.txt).

```bash
conda create -n twice python=3.11 -y
conda activate twice
python -m pip install -r requirements.txt
```

## 🌟 Source Code and Pretrained Checkpoints

We have uploaded the complete TWICE source code, pretrained length predictor weights, and scheduling policies to the **Software** field of our ARR submission on OpenReview. Simply download and extract the ZIP file.

## 🚀 Running Experiments

### 1. Preparation

First, specify the target LLM and dataset. The example below prepares Alpaca for Llama-3.2-3B-Instruct.

```bash
MODEL=Llama-3.2-3B-Instruct
DATASET=Alpaca
```

| Variable | Accepted values |
| --- | --- |
| `MODEL` | `Llama-3.2-3B-Instruct`, `Llama-3-8B-Instruct`, `Qwen3-4B` |
| `DATASET` | `Alpaca`, `GSM8K` |

Run the following command to download the model and dataset, prepare the prompts, and generate three responses per prompt with vLLM. The script computes the mean response length for each prompt, extracts token features, and caches the results in `cache/$MODEL/$DATASET/`.

```bash
python prepare/__main__.py --model "$MODEL" --dataset "$DATASET"
```

Omit `--dataset` to prepare both Alpaca and GSM8K for the selected LLM. See [Preparation](prepare/README.md) for dataset splits, generation settings, and the commands for individual steps.

### 2. Training

After preparing Alpaca, run the following command to train your own length predictor on the 10,000 prompts in Alpaca-Train. The target LLM weights remain fixed.

```bash
python train/train.py --model "$MODEL"
```

The script computes the length bins, entropy threshold, and confidence tolerance from Alpaca-Train before training starts. It selects the checkpoint with the lowest MAE at the second prediction on Alpaca-Valid. It saves the weights and the matching `policy.json` in `ckpt/$MODEL/`.

See [Training](train/README.md) for checkpoint filenames and instructions on resuming training.

### 3. Evaluation

Use either a pretrained checkpoint or the checkpoint you trained in Step 2. For each target LLM, use the same checkpoint for Alpaca-Test (32,002 prompts) and GSM8K (8,792 prompts).

Set `CKPT` to the directory containing the weights and their matching `policy.json`.

```bash
CKPT="ckpt/$MODEL"
```

Use `DATASET=Alpaca` for Alpaca-Test and `DATASET=GSM8K` for GSM8K. To select a specific checkpoint, set `CKPT` to the path of its `.pt` file.

#### Output Length Prediction

Run the following command to measure the accuracy of the initial length predictions. It reports mean absolute error (MAE) in tokens and Kendall’s tau-b.

```bash
python evaluate/length.py --model "$MODEL" --dataset "$DATASET" --checkpoint "$CKPT"
```

#### Online LLM Serving

Run the following command to measure mean end-to-end latency (s) and mean time to first token (ms) under low, medium, and high workloads. The script also measures throughput (output tokens/s) at saturation.

```bash
python evaluate/serving.py --model "$MODEL" --dataset "$DATASET" --checkpoint "$CKPT"
```

See [Evaluation](evaluate/README.md) for the available options and their default values.
