import torch
from spikingjelly.activation_based import surrogate
from torch import nn


class EntropyLIF(nn.Module):
    def __init__(self, gamma, delta, u_th, u_reset, eta):
        super().__init__()
        self.spike = surrogate.Sigmoid()
        for key, value in {
            "gamma": gamma,
            "delta": delta,
            "u_th": u_th,
            "u_reset": u_reset,
            "eta": eta,
        }.items():
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32))

    def forward(self, currents, hard_reset, sizes):
        if currents.is_cuda:
            from .scan import spike_scan

            return spike_scan(self, currents, hard_reset, sizes)

        spikes = []
        batches = zip(currents.split(sizes), hard_reset.split(sizes), strict=True)
        for signals, resets in batches:
            voltage = torch.zeros_like(signals[0])
            for signal, hard in zip(signals, resets, strict=True):
                potential = self.gamma * voltage + self.delta * signal
                spike = self.spike(potential - self.u_th)
                cleared = potential * (1 - spike) + self.u_reset * spike
                decayed = potential - self.eta * self.u_th * spike
                voltage = torch.where(hard, cleared, decayed)
                spikes.append(spike)
        return torch.stack(spikes)
