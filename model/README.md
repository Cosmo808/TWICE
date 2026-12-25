# Model

The scripts in `prepare/`, `train/`, and `evaluate/` import these modules.

## Length prediction

| File | Purpose |
| --- | --- |
| [inference.py](inference.py) | Extract hidden states and token entropy from the target LLM during preparation. |
| [predictor.py](predictor.py) | Combine token and temporal features to predict output length and confidence. |
| [temporal.py](temporal.py) | Update each spiking neuron and use token entropy to decide how to reset it. |
| [scan.py](scan.py) | Run the spiking neurons on the GPU and compute their gradients during training. |
| [objectives.py](objectives.py) | Compute training statistics and the length and confidence losses. |
| [confidence.py](confidence.py) | Calibrate the initial confidence score using logistic regression. |
| [checkpoints.py](checkpoints.py) | Load the length predictor and its matching scheduling policy for online serving. |
| [metrics.py](metrics.py) | Compute MAE and Kendall’s tau-b. |

## Online LLM serving

The [online serving script](../evaluate/serving.py) imports the modules in [serving/](serving/) to run TWICE in vLLM.

| File | Purpose |
| --- | --- |
| [`__init__.py`](serving/__init__.py) | Configure vLLM to use the TWICE worker and scheduler. |
| [worker.py](serving/worker.py) | Load the length predictor on the GPU and send its predictions to the scheduler. |
| [features.py](serving/features.py) | Collect token features for the initial prediction and the second prediction at decoding step 6. |
| [kernels.py](serving/kernels.py) | Compute token entropy, combine hidden states, and update spiking neurons on the GPU. |
| [scheduler.py](serving/scheduler.py) | Admit prompts in arrival order and prioritize requests with shorter predicted remaining lengths. Give low-confidence requests a chance to decode until their second prediction. |
| [measurements.py](serving/measurements.py) | Set the request rates, record when the first token arrives, detect saturation, and count output tokens to measure throughput. |

## Utilities

| File | Purpose |
| --- | --- |
| [data.py](data.py) | Locate cached data and check the model, prompt IDs, and split sizes. |
| [runtime.py](runtime.py) | Configure the Python environment when launching a script directly. |
