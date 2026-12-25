from typing import NamedTuple

import torch
from torch import Tensor, nn

from .temporal import EntropyLIF


class Prediction(NamedTuple):
    length: Tensor
    logits: Tensor
    confidence_logit: Tensor


def projection(width, outputs):
    return nn.Sequential(
        nn.Linear(width, width // 2),
        nn.LayerNorm(width // 2),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(width // 2, outputs),
    )


class LengthHead(nn.Module):
    def __init__(self, width, stats):
        super().__init__()
        self.fc = projection(width, 20)
        self.register_buffer(
            "bounds", torch.tensor([stats["ell_min"], stats["ell_max"]], dtype=torch.float32)
        )
        self.register_buffer(
            "bin_centers", torch.tensor(stats["bin_centers"], dtype=torch.float32).view(1, 20)
        )

    def forward(self, features):
        logits = self.fc(features)
        return logits, (logits.softmax(-1) * self.bin_centers).sum(-1)


class TWICE(nn.Module):
    second_step = 6

    def __init__(self, width, stats):
        super().__init__()
        self.head = LengthHead(width, stats)
        self.temporal = projection(width, 20)
        self.neuron = EntropyLIF(**stats["lif_parameters"])
        self.readout = nn.Linear(20, width)
        self.confidence_head = nn.Linear(width, 1)
        for name, source in (
            ("entropy_threshold", "entropy_threshold"),
            ("epsilon", "epsilon"),
            ("length_scale", "scale"),
        ):
            self.register_buffer(name, torch.tensor(stats[source], dtype=torch.float32))

    def forward(self, hidden, entropy, prompt_sizes):
        sizes = [len(row) for row in hidden]
        for size, values, n in zip(sizes, entropy, prompt_sizes, strict=True):
            if not (0 < n <= size <= n + self.second_step) or values.shape != (size,):
                raise ValueError("Invalid prompt or prefix dimensions")

        device = self.entropy_threshold.device
        states = torch.cat(hidden).to(device=device, dtype=torch.float32)
        ent = torch.cat(entropy).to(device=device, dtype=torch.float32)
        spikes = self.neuron(self.temporal(states), ent >= self.entropy_threshold, sizes)
        lengths = torch.tensor(
            [v for n, size in zip(prompt_sizes, sizes, strict=True) for v in (n, size - n)],
            device=device,
            dtype=torch.int64,
        )

        def pool(values):
            sums = torch.segment_reduce(values, "sum", lengths=lengths, unsafe=True)
            return sums.reshape(len(sizes), 2, -1).cumsum(1)

        weights = ent.exp().unsqueeze(-1)
        context = pool(states * weights) / pool(weights)
        counts = lengths.view(-1, 2, 1).cumsum(1)
        activity = pool(spikes) / counts
        fused = context + self.readout(activity)
        logits, length = self.head(fused.flatten(0, 1))
        confidence = self.confidence_head(fused[:, 0]).squeeze(-1)
        return Prediction(length.view(-1, 2), logits.view(-1, 2, 20), confidence)
