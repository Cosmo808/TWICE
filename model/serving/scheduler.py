import math
from copy import copy

from vllm.v1.core.sched.request_queue import create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler

from ..checkpoints import load_policy
from ..confidence import calibrate
from ..predictor import TWICE


class Budget:
    def __init__(self, scheduler):
        self.width = scheduler.block_size
        self.context = scheduler.max_model_len
        self.tokens = scheduler.max_num_scheduled_tokens
        self.sequences = scheduler.max_num_running_reqs
        self.blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        self.eligible = scheduler.eligible
        self.step = scheduler.step
        reserve = min(len(self.eligible), self.sequences) * (self.step - 1)
        self.spare = self.blocks >= (
            self.blocks_for(self.context) + self.sequences + self.blocks_for(self.tokens + reserve)
        )
        self.tail = (
            math.inf
            if self.spare
            else min((self.tail_blocks(r) for r in scheduler.running), default=math.inf)
        )

    def blocks_for(self, n):
        return (n + self.width - 1) // self.width

    def tail_blocks(self, r):
        end = min(self.context - 1, r.num_prompt_tokens + r.max_tokens - 1)
        return max(0, self.blocks_for(end) - self.blocks_for(r.num_computed_tokens))

    def consume(self, r, n):
        if n <= 0 or n > self.tokens or self.sequences == 0:
            return False
        if self.spare:
            self.tokens -= n
            self.sequences -= 1
            return True
        end = r.num_computed_tokens + n
        if r.request_id in self.eligible:
            end = min(self.context - 1, r.num_prompt_tokens + min(self.step, r.max_tokens - 1))
        cost = self.blocks_for(end) - self.blocks_for(r.num_computed_tokens)
        tail = min(self.tail, max(0, self.tail_blocks(r) - cost))
        if self.blocks - cost < tail:
            return False
        self.blocks -= cost
        self.tokens -= n
        self.sequences -= 1
        self.tail = tail
        return True


class LengthScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            len(self.kv_cache_config.kv_cache_groups) != 1
            or self.num_spec_tokens
            or self.scheduler_config.async_scheduling
            or self.cache_config.enable_prefix_caching
            or self.parallel_config.world_size != 1
        ):
            raise ValueError(
                "Length scheduler expects one synchronous, dense-attention GPU without prefix sharing"
            )
        self.twice_policy = load_policy(self.vllm_config.additional_config["twice_checkpoint"])
        self.step = TWICE.second_step
        if self.twice_policy["decode_step"] != self.step:
            raise ValueError("The policy and predictor use different decode steps")
        settings = self.twice_policy["confidence"]
        self.cut = settings["calibration"]["cuts"][str(settings["percent"])]
        self.estimates = {}
        self.eligible = set()
        self.pinned = set()

    def rank(self, r):
        remaining = self.estimates[r.request_id][1] - r.num_output_tokens
        return remaining, r.arrival_time, r.request_id

    def promote(self, decodes, chosen, budget):
        if not chosen or not self.eligible or len(chosen) == len(decodes):
            return chosen
        selected = {r.request_id for r in chosen}
        candidates = []
        for r in decodes:
            key = r.request_id
            if key in self.eligible and key not in selected and 1 <= r.num_output_tokens <= self.step:
                step, _, conf = self.estimates[key]
                if step == 0:
                    candidates.append((conf, -r.num_output_tokens, r.arrival_time, key, r))
        if not candidates:
            return chosen
        victims = [i for i, r in enumerate(chosen) if r.request_id not in self.eligible]
        replacement = list(chosen)
        for _, _, _, _, r in sorted(candidates):
            if not victims:
                break
            proposal = replacement.copy()
            proposal[victims[-1]] = r
            check = copy(budget)
            if not all(check.consume(v, 1) for v in proposal):
                continue
            replacement = proposal
            victims.pop()
        return replacement

    def schedule(self):
        ceiling = self.max_num_running_reqs
        if (
            not self.waiting
            and self.running
            and len(self.running) <= min(ceiling, self.max_num_scheduled_tokens)
            and len(self.estimates) == len(self.running)
            and self.kv_cache_manager.block_pool.get_num_free_blocks()
            >= len(self.running) + math.ceil(self.max_model_len / self.block_size)
        ):
            count = len(self.running)
            result = super().schedule()
            if len(result.num_scheduled_tokens) != count or any(
                v != 1 for v in result.num_scheduled_tokens.values()
            ):
                raise RuntimeError("Unexpected native decode membership")
            self.pinned.update(self.eligible)
            return result
        budget = Budget(self)
        protected, initial, decodes = [], [], []
        for r in self.running:
            if r.request_id in self.pinned:
                if not budget.consume(r, 1):
                    raise RuntimeError(f"Insufficient protected decode budget for {r.request_id}")
                protected.append(r)
            elif r.request_id in self.estimates:
                decodes.append(r)
            else:
                initial.append(r)
        decodes.sort(key=self.rank)
        pending = self.waiting
        fresh = create_request_queue(self.policy)
        prefills = []
        chosen = []
        for r in initial:
            count = min(budget.tokens, r.num_prompt_tokens - r.num_computed_tokens)
            if count <= 0 and r.num_computed_tokens >= r.num_prompt_tokens:
                raise RuntimeError(f"Missing initial prediction for {r.request_id}")
            if budget.consume(r, count):
                prefills.append(r)
            else:
                break
        if len(prefills) == len(initial):
            while pending:
                r = pending.peek_request()
                count = min(budget.tokens, r.num_prompt_tokens)
                if not budget.consume(r, count):
                    break
                fresh.add_request(pending.pop_request())
        before_decode = copy(budget)
        if budget.spare:
            chosen = decodes[: min(budget.sequences, budget.tokens)]
        else:
            for r in decodes:
                if not budget.sequences or not budget.tokens:
                    break
                if budget.consume(r, 1):
                    chosen.append(r)
        chosen = self.promote(decodes, chosen, before_decode)
        active = [*protected, *prefills, *chosen]
        keep = {r.request_id for r in active}
        parked = [r for r in self.running if r.request_id not in keep]
        if not active and not fresh and (parked or pending):
            raise RuntimeError(
                "No feasible resident-KV batch under the live token and cache budgets"
            )
        self.running = active
        self.waiting = fresh
        try:
            result = super().schedule()
            if any(r.num_preemptions for r in active) or fresh:
                raise RuntimeError("Native KV allocation disagreed with the resident-KV budget")
            scheduled = result.num_scheduled_tokens
            if any(scheduled.get(r.request_id) != 1 for r in protected):
                raise RuntimeError("A protected request missed its decode step")
            self.pinned.update(self.eligible.intersection(scheduled))
            return result
        finally:
            self.running.extend(parked)
            pending.prepend_requests(fresh)
            self.waiting = pending

    def update_from_output(self, scheduler_output, model_runner_output):
        events = (
            model_runner_output.length_predictions
            if scheduler_output.total_num_scheduled_tokens
            else ()
        )
        for key, step, length, confidence, *extra in events:
            previous = self.estimates.get(key)
            if (step == 0 and previous is not None) or (
                step != 0 and (step != self.step or previous is None or previous[0] != 0)
            ):
                raise RuntimeError(f"Invalid prediction timing for {key} at decode step {step}")
            if step == 0:
                confidence = calibrate(
                    self.twice_policy,
                    confidence,
                    length,
                    self.requests[key].num_prompt_tokens,
                    *extra,
                )
                if confidence <= self.cut:
                    self.eligible.add(key)
            else:
                self.release(key)
            self.estimates[key] = (step, length, confidence)
        return super().update_from_output(scheduler_output, model_runner_output)

    def release(self, key):
        self.pinned.discard(key)
        self.eligible.discard(key)

    def _free_request(self, request):
        self.release(request.request_id)
        self.estimates.pop(request.request_id, None)
        return super()._free_request(request)
