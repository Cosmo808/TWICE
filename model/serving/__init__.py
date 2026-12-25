from pathlib import Path


def engine_options(checkpoint):
    path = Path(checkpoint).resolve(strict=True)
    return {
        "worker_cls": "model.serving.worker.PredictorWorker",
        "scheduler_cls": "model.serving.scheduler.LengthScheduler",
        "additional_config": {"twice_checkpoint": str(path)},
        "scheduling_policy": "fcfs",
        "max_num_seqs": 64,
        "max_num_batched_tokens": 8192,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "dtype": "bfloat16",
    }
