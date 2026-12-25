import math
import time

import numpy as np

WINDOW = (0.1, 0.9)
RATES = {
    "Qwen3-4B": {"GSM8K": [5, 10, 15], "Alpaca": [2, 5, 8]},
    "Llama-3.2-3B-Instruct": {"GSM8K": [7, 14, 21], "Alpaca": [5, 10, 15]},
    "Llama-3-8B-Instruct": {"GSM8K": [8, 16, 24], "Alpaca": [2, 5, 8]},
}


def install_frontend_token_clock(async_llm):
    original = async_llm.IterationStats

    class TimedIteration(original):
        def __init__(self):
            super().__init__()
            self.observed_at = time.monotonic()

        def update_from_output(
            self,
            output,
            engine_core_timestamp,
            is_prefilling,
            prompt_len,
            req_stats,
            lora_states=None,
            lora_name=None,
        ):
            if is_prefilling and output.new_token_ids:
                req_stats.first_token_observed_at = self.observed_at
            return super().update_from_output(
                output,
                engine_core_timestamp,
                is_prefilling,
                prompt_len,
                req_stats,
                lora_states,
                lora_name,
            )

    async_llm.IterationStats = TimedIteration
    return original


def middle_load(arrivals, dispatches, completions, left, right):
    grid = np.linspace(left, right, 41)
    offered = np.searchsorted(arrivals, grid, side="right")
    finished = np.searchsorted(np.sort(completions), grid, side="right")
    submitted = np.searchsorted(np.sort(dispatches), grid, side="right")
    backlog = offered - finished
    input_rate = (offered[-1] - offered[0]) / (right - left)
    throughput = (finished[-1] - finished[0]) / (right - left)
    dispatch_rate = (submitted[-1] - submitted[0]) / (right - left)
    client_slope = float(np.polyfit(grid - grid[0], offered - submitted, 1)[0])
    if dispatch_rate < 0.98 * input_rate or client_slope > 0.01 * input_rate:
        raise RuntimeError(
            "The open-loop client fell behind the arrival trace during the measurement window"
        )
    slope = float(np.polyfit(grid - grid[0], backlog, 1)[0])
    stable = throughput >= 0.98 * input_rate and slope <= 0.01 * input_rate
    return {
        "window_arrival_qps": float(input_rate),
        "window_throughput_qps": float(throughput),
        "throughput_fraction": float(throughput / input_rate),
        "backlog_growth_qps": slope,
        "window_dispatch_qps": float(dispatch_rate),
        "client_backlog_growth_qps": client_slope,
        "window_s": grid.tolist(),
        "window_backlog": backlog.tolist(),
        "sustainable": bool(stable),
    }


def excess_queue(info, max_sequences):
    return (
        min(info["window_backlog"]) > max_sequences
        and info["throughput_fraction"] < 0.98
        and info["backlog_growth_qps"] > 0.01 * info["window_arrival_qps"]
    )


class SaturatedTokenClock:
    def __init__(self, expected, max_sequences):
        self.expected = expected
        self.max_sequences = max_sequences
        self.low, self.high = (math.ceil(f * expected) for f in WINDOW)
        self.tokens = self.finished = 0
        self.start = self.stop = None
        self.busy = True
        self.active = False

    def attach(self, engine):
        core = engine.engine_core
        receive = core.get_output_async

        async def get_output():
            batch = await receive()
            if self.active:
                self.observe(batch)
            return batch

        self.core = core
        self.receive = receive
        self.active = True
        core.get_output_async = get_output

    def close(self):
        self.active = False
        self.core.get_output_async = self.receive

    def observe(self, batch):
        if self.finished == self.expected:
            return
        measured = [r for r in batch.outputs if not r.request_id.startswith("warmup")]
        stats = batch.scheduler_stats
        if not measured and (batch.outputs or stats is None or not self.tokens):
            return
        self.tokens += sum(len(r.new_token_ids) for r in measured)
        self.finished += sum(r.finished for r in measured)
        if self.finished < self.low or self.stop is not None:
            return
        if self.start is None:
            self.start = batch.timestamp, self.tokens
        if stats is None or (
            stats.num_waiting_reqs <= 0 and stats.num_running_reqs <= self.max_sequences
        ):
            self.busy = False
        if self.finished >= self.high:
            self.stop = batch.timestamp, self.tokens

    def throughput(self, output_tokens):
        if self.tokens != output_tokens or self.finished != self.expected:
            raise ValueError("Engine token and request counts differ from the recorded completions")
        if self.start is None or self.stop is None or not self.busy:
            raise ValueError("The engine did not sustain continuous excess demand")
        elapsed = self.stop[0] - self.start[0]
        generated = self.stop[1] - self.start[1]
        if not math.isfinite(elapsed) or elapsed <= 0 or generated <= 0:
            raise ValueError("Empty saturated measurement interval")
        return generated / elapsed
