"""Controlled 128/64 LSTM extensions; all information channels enter the trunk."""
from __future__ import annotations

import torch
from torch import nn
from .fixed81_estimators import PaperLSTM


class GatedResidualNetwork(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, bypass=False):
        if bypass:
            return x, None
        hidden = self.linear2(torch.nn.functional.elu(self.linear1(x)))
        gate = torch.sigmoid(self.gate(hidden))
        return self.norm(x + self.value(hidden) * gate), gate


class ExtendedLSTM(PaperLSTM):
    def __init__(self, sequence_length, channels, architecture="attention"):
        if architecture not in ("attention", "grn", "attention_grn"):
            raise ValueError("unknown architecture")
        super().__init__(sequence_length, channels)
        self.architecture = architecture
        if architecture in ("grn", "attention_grn"):
            self.grn = GatedResidualNetwork()
        if architecture in ("attention", "attention_grn"):
            self.attention_projection = nn.Linear(64, 64)
            self.attention_score = nn.Linear(64, 1, bias=False)

    def forward(self, values, *, bypass_grn=False, attention_mode="learned", diagnostics=False):
        if attention_mode not in ("learned", "uniform", "last"):
            raise ValueError("unknown attention mode")
        if values.ndim == 2:
            values = values.reshape(-1, self.sequence_length, self.channels)
        if values.ndim != 3 or values.shape[1:] != (self.sequence_length, self.channels):
            raise ValueError("invalid sequence shape")
        states, _ = self.lstm_1(values)
        states, _ = self.lstm_2(states)
        gate, weights = None, None
        if hasattr(self, "grn"):
            states, gate = self.grn(states, bypass=bypass_grn)
        if hasattr(self, "attention_score") and attention_mode != "last":
            if attention_mode == "uniform":
                weights = torch.full_like(states[:, :, 0], 1 / self.sequence_length)
            else:
                weights = torch.softmax(self.attention_score(torch.tanh(self.attention_projection(states))).squeeze(-1), dim=1)
            pooled = (states * weights.unsqueeze(-1)).sum(dim=1)
        else:
            pooled = states[:, -1]
        prediction = self.output(pooled)
        return (prediction, weights, gate) if diagnostics else prediction


def sequence_model(sequence_length, channels, architecture="lstm"):
    if architecture == "lstm":
        return PaperLSTM(sequence_length, channels)
    return ExtendedLSTM(sequence_length, channels, architecture)
