import sys
from pathlib import Path

MODEL = "Llama-3.2-3B-Instruct"
DATASET = "Alpaca"
CHECKPOINTS = {
    "Llama-3.2-3B-Instruct": "ckpt/Llama-3.2-3B-Instruct/Alpaca/mae63.6_kendall0.8.pt",
    "Llama-3-8B-Instruct": "ckpt/Llama-3-8B-Instruct/Alpaca/mae59.1_kendall0.8.pt",
    "Qwen3-4B": "ckpt/Qwen3-4B/Alpaca/mae100.2_kendall0.8.pt",
}

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.runtime import launch

    launch(__file__)

import argparse
import asyncio
import time
from itertools import pairwise

import numpy as np

from model.checkpoints import add_checkpoint_options, resolve_checkpoint
from model.data import (
    CACHE,
    COUNTS,
    MODELS,
    datasets,
    prompts,
    require_files,
)
from model.serving import engine_options
from model.serving.measurements import (
    RATES,
    WINDOW,
    SaturatedTokenClock,
    excess_queue,
    install_frontend_token_clock,
    middle_load,
)
from prepare.generate import SAMPLING, response_seed


class Saturated(Exception):
    pass


def workload(data, seed):
    dataset = data["dataset"]
    inputs = {r["prompt_id"]: r["input_ids"] for r in data["records"] if r["split"] == "test"}
    ids = sorted(inputs)
    if len(ids) != COUNTS[dataset]["test"]:
        raise ValueError("Incomplete test set")
    order_seed, gap_seed = np.random.SeedSequence([seed, list(COUNTS).index(dataset)]).spawn(2)
    order = np.random.default_rng(order_seed).permutation(len(ids))
    gaps = np.random.default_rng(gap_seed).exponential(size=len(ids) - 1)
    arrivals = np.r_[0.0, gaps.cumsum()]
    trace = [
        {
            "ordinal": i,
            "prompt_id": ids[j],
            "unit_arrival_s": float(arrivals[i]),
            "seed": response_seed(data["revision"], ids[j], seed - 42),
        }
        for i, j in enumerate(order)
    ]
    return inputs, trace


async def monitor(trace, qps, origin, dispatches, completions, limit):
    arrivals = np.array([row["unit_arrival_s"] / qps for row in trace])
    left, right = (arrivals[int(f * len(trace))] for f in WINDOW)
    edges = np.linspace(left, right, 9)
    consecutive = 0
    for begin, end in pairwise(edges):
        await asyncio.sleep(max(0, origin + end - time.monotonic()))
        try:
            result = middle_load(arrivals, dispatches, completions, begin, end)
        except RuntimeError:
            consecutive = 0
            continue
        consecutive = consecutive + 1 if excess_queue(result, limit) else 0
        if consecutive >= 2:
            raise Saturated()
    result = middle_load(arrivals, dispatches, completions, left, right)
    if not result["sustainable"]:
        raise Saturated()


async def benchmark(engine, inputs, trace, qps, limit):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    clock = SaturatedTokenClock(len(trace), limit) if qps is None else None
    dispatches, completions = [], []
    completed = set()
    output_tokens = 0
    e2e = ttft = 0.0

    async def submit(request):
        nonlocal e2e, ttft, output_tokens
        key = request["prompt_id"]
        sample = SamplingParams(
            **SAMPLING, seed=request["seed"], output_kind=RequestOutputKind.FINAL_ONLY
        )
        prompt = {"prompt_token_ids": inputs[key]}
        dispatch = time.monotonic() - origin
        arrival = dispatch if qps is None else request["unit_arrival_s"] / qps
        if qps is not None:
            dispatches.append(dispatch)
        result = None
        async for item in engine.generate(prompt, sample, request_id=key):
            result = item
        end = time.monotonic() - origin
        if result is None or not result.finished or len(result.outputs) != 1:
            raise RuntimeError(f"Incomplete response for {key}")
        first = result.metrics.first_token_observed_at - origin
        answer = result.outputs[0]
        if (
            not arrival <= dispatch <= first <= end
            or not answer.token_ids
            or answer.finish_reason not in ("length", "stop")
        ):
            raise RuntimeError(f"Invalid generation or timestamps for {key}")
        completed.add(key)
        if qps is None:
            output_tokens += len(answer.token_ids)
        else:
            completions.append(end)
            e2e += end - arrival
            ttft += first - arrival

    async def feed(pending):
        for request in pending:
            await submit(request)

    if clock is not None:
        clock.attach(engine)
    try:
        warmup = SamplingParams(
            **{**SAMPLING, "max_tokens": 8}, seed=42, output_kind=RequestOutputKind.FINAL_ONLY
        )
        async for response in engine.generate(
            {"prompt_token_ids": inputs[trace[0]["prompt_id"]]}, warmup, request_id="warmup"
        ):
            if not response.finished or not getattr(
                response.metrics, "first_token_observed_at", None
            ):
                raise RuntimeError("Missing first-token timestamp")
        origin = time.monotonic()
        overloaded = False
        try:
            async with asyncio.TaskGroup() as group:
                if qps is None:
                    pending = iter(trace)
                    for _ in range(min(len(trace), 4 * limit)):
                        group.create_task(feed(pending))
                else:
                    group.create_task(monitor(trace, qps, origin, dispatches, completions, limit))
                    for request in trace:
                        due = origin + request["unit_arrival_s"] / qps
                        while (delay := due - time.monotonic()) > 0:
                            await asyncio.sleep(delay)
                        group.create_task(submit(request))
        except* Saturated:
            overloaded = True
        if overloaded:
            return None
    finally:
        if clock is not None:
            clock.close()
    if len(completed) != len(trace):
        raise ValueError("Missing or duplicate response")
    if clock is not None:
        return {"saturated_output_tokens_per_second": clock.throughput(output_tokens)}
    return {"mean_e2e_s": e2e / len(trace), "mean_ttft_ms": 1000 * ttft / len(trace)}


async def run_dataset(checkpoint, policy, dataset, metric):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine import async_llm

    target = policy["target"]
    seed = policy["seed"]
    data = prompts(target, dataset)
    inputs, trace = workload(data, seed)
    directory = CACHE / "models" / target
    require_files(
        target, dataset, "download", *(directory / name for name in MODELS[target]["files"])
    )
    options = engine_options(checkpoint)
    args = AsyncEngineArgs(
        model=str(directory),
        tokenizer=str(directory),
        seed=42,
        gpu_memory_utilization=0.85,
        max_model_len=data["max_model_len"],
        disable_log_stats=False,
        **options,
    )
    rates = [] if metric == "throughput" else list(RATES[target][dataset])
    if metric != "latency":
        rates.append(None)
    original = install_frontend_token_clock(async_llm)
    engine = None
    try:
        for nominal in rates:
            qps = nominal
            while True:
                if engine is None:
                    engine = async_llm.AsyncLLM.from_engine_args(args)
                result = await benchmark(engine, inputs, trace, qps, options["max_num_seqs"])
                if result is not None:
                    if qps is None:
                        print(
                            f"{target} | {dataset} | Throughput {result['saturated_output_tokens_per_second']:.2f} tokens/s",
                            flush=True,
                        )
                    else:
                        print(
                            f"{target} | {dataset} | {qps} QPS | E2E {result['mean_e2e_s']:.3f} s | TTFT {result['mean_ttft_ms']:.1f} ms",
                            flush=True,
                        )
                    break
                engine.shutdown()
                engine = None
                if qps <= 1:
                    raise RuntimeError("No sustainable positive integer request rate")
                print(f"Saturated at {qps} QPS, retrying at {qps - 1} QPS", flush=True)
                qps -= 1
    finally:
        if engine is not None:
            engine.shutdown()
        async_llm.IterationStats = original


def main():
    cli = argparse.ArgumentParser(description="Benchmark TWICE with vLLM.")
    add_checkpoint_options(cli, MODEL, CHECKPOINTS)
    cli.add_argument("--dataset", choices=COUNTS, default=DATASET)
    cli.add_argument("--metric", choices=("latency", "throughput", "both"), default="both")
    args = cli.parse_args()
    path, policy = resolve_checkpoint(args)
    for dataset in datasets(args.dataset):
        asyncio.run(run_dataset(path, policy, dataset, args.metric))


if __name__ == "__main__":
    main()
