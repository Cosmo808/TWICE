import torch

from .kernels import _advance_spikes, accumulate_decode, full_entropy


class LiveFeatures:
    def __init__(self, predictor):
        self.predictor = predictor
        self.step = predictor.second_step
        self.projection_chunk = 128
        self.dim = predictor.head.fc[0].in_features
        self.device = next(predictor.parameters()).device
        self.pending_prefix = {}
        self.slots = {}
        self.free = []
        self.sums = {}
        self.threshold = predictor.entropy_threshold.item()
        self.lif = [
            getattr(predictor.neuron, x).item()
            for x in ("gamma", "delta", "u_th", "u_reset", "eta")
        ]
        self._extend(128)

    def _extend(self, n):
        size = self.sums["mass"].shape[0] if self.sums else 0
        widths = {"hidden": self.dim, "mass": 1, "voltage": 20, "spikes": 20}
        for name, width in widths.items():
            new = torch.zeros((n, width), device=self.device, dtype=torch.float32)
            self.sums[name] = torch.cat((self.sums[name], new)) if size else new
        self.free.extend(range(size + n - 1, size - 1, -1))

    def release(self, request_ids):
        for key in request_ids:
            self.pending_prefix.pop(key, None)
            if key in self.slots:
                self.free.append(self.slots.pop(key))

    @torch.inference_mode()
    def observe(self, runner):
        state = runner.execute_model_state
        if state is None:
            return []
        schedule = state.scheduler_output
        self.release(schedule.finished_req_ids)
        asynchronous = self.device.type == "cuda"

        def index_tensor(data):
            if asynchronous:
                return torch.tensor(data, dtype=torch.int64).to(self.device, non_blocking=True)
            return torch.tensor(data, device=self.device, dtype=torch.int64)

        width_by_request = schedule.num_scheduled_tokens
        active = []
        cursor = 0
        for index, key in enumerate(runner.input_batch.req_ids):
            width = width_by_request[key]
            row = runner.requests[key]
            n = len(row.prompt_token_ids)
            start = int(runner.input_batch.num_computed_tokens_cpu[index])
            end = start + width
            limit = n + self.step
            if start < limit:
                if start == 0:
                    if key in self.slots:
                        raise RuntimeError("Unexpected KV recomputation of a resident request")
                    if not self.free:
                        self._extend(self.sums["mass"].shape[0])
                    self.slots[key] = self.free.pop()
                take = min(end, limit) - start
                if start < n < end or end > limit:
                    raise RuntimeError("Unexpected forward spans a prediction boundary")
                active.append((key, index, cursor, take, n, end, self.slots[key]))
            cursor += width
        if not active:
            return []
        buffered = []
        parts = []
        entropy_inputs = []
        for key, index, cursor, width, n, end, slot in active:
            h = state.hidden_states[cursor : cursor + width]
            if end <= n:
                parts.append(h)
                entropy_inputs.append((h, index, None))
            else:
                if width != 1:
                    raise ValueError("Expected single-step decode")
                rows = self.pending_prefix.setdefault(key, [])
                if len(rows) != end - n - 1:
                    raise ValueError("Noncontiguous prefix")
                if end < n + self.step:
                    rows.append((h.clone(), state.logits[index : index + 1].clone()))
                    continue
                self.pending_prefix.pop(key)
                rows.append((h, state.logits[index : index + 1]))
                width = len(rows)
                parts.extend(x[0] for x in rows)
                entropy_inputs.append((None, index, rows))
            buffered.append((key, index, cursor, width, n, end, slot))
        active = buffered
        if not active:
            return []
        hidden = torch.cat(parts)
        widths = [a[3] for a in active]
        native = []
        missing = []
        positions = []
        extra = []
        at = 0
        for ph, index, rows in entropy_inputs:
            if rows is None:
                if len(ph) > 1:
                    missing.append(ph[:-1])
                    extra.extend(range(at, at + len(ph) - 1))
                native.append(state.logits[index : index + 1])
                positions.append(at + len(ph) - 1)
                at += len(ph)
            else:
                native.extend(x[1] for x in rows)
                positions.extend(range(at, at + len(rows)))
                at += len(rows)
        entropy = full_entropy(torch.cat(native))
        if missing:
            earlier = torch.cat(
                [
                    full_entropy(runner.model.compute_logits(chunk))
                    for chunk in torch.cat(missing).split(self.projection_chunk)
                ]
            )
            order = [0] * len(hidden)
            for offset, pos in enumerate(positions + extra):
                order[pos] = offset
            entropy = torch.cat((entropy, earlier)).index_select(0, index_tensor(order))
        lengths = index_tensor(widths)
        slots = index_tensor([a[6] for a in active])
        fresh = [a[6] for a in active if a[5] == a[3]]
        if fresh:
            ix = index_tensor(fresh)
            for buffer in self.sums.values():
                buffer.index_fill_(0, ix, 0)
        if max(widths) == 1 and hidden.is_cuda:
            accumulate_decode(hidden, entropy, slots, self.sums)
        else:
            mass = entropy.exp().unsqueeze(-1)
            hidden32 = hidden.float()
            weighted = mass * hidden32
            if max(widths) > 1:
                if asynchronous and (
                    min(widths) < 1 or sum(widths) != len(hidden) or len(entropy) != len(hidden)
                ):
                    raise RuntimeError("Invalid TWICE segment boundaries")
                mass = torch.segment_reduce(mass, "sum", lengths=lengths, unsafe=asynchronous)
                weighted = torch.segment_reduce(
                    weighted, "sum", lengths=lengths, unsafe=asynchronous
                )
            self.sums["mass"].index_add_(0, slots, mass)
            self.sums["hidden"].index_add_(0, slots, weighted)
        current = self.predictor.temporal(
            hidden32 if max(widths) > 1 else hidden.float()
        ).contiguous()
        offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
        _advance_spikes[(len(active),)](
            current,
            entropy,
            offsets,
            slots,
            self.sums["voltage"],
            self.sums["spikes"],
            self.threshold,
            *self.lif,
            20,
            32,
            enable_fp_fusion=False,
        )
        outputs = [a for a in active if a[5] in (a[4], a[4] + self.step)]
        if not outputs:
            return []
        oi = index_tensor([a[6] for a in outputs])
        pooled = self.sums["hidden"][oi] / self.sums["mass"][oi]
        count = index_tensor([a[5] for a in outputs]).unsqueeze(-1)
        pooled = pooled + self.predictor.readout(self.sums["spikes"][oi] / count)
        logits, length = self.predictor.head(pooled)
        confidence = self.predictor.confidence_head(pooled).squeeze(-1).sigmoid()
        entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
        result = torch.stack([length, confidence, entropy], 1)
        if asynchronous:
            host = torch.empty_like(result, device="cpu", pin_memory=True)
            host.copy_(result, non_blocking=True)
            ready = torch.cuda.current_stream(self.device).record_event()
        else:
            values = result.tolist()
        self.release([a[0] for a in outputs if a[5] > a[4]])
        if asynchronous:

            def finish():
                ready.synchronize()
                return self._events(outputs, host.tolist())

            return finish
        return self._events(outputs, values)

    def _events(self, outputs, values):
        events = []
        for row, value in zip(outputs, values, strict=True):
            request_id, _, _, _, prompt_tokens, end, _ = row
            step = end - prompt_tokens
            events.append((request_id, step, *value))
        return events
