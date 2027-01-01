"""Recurrent Neural Network (RNN) model using GRU layers."""

import torch.nn as nn
from torch import Tensor

from .noise_model import ModelConfig, NoiseModel


class RNN(NoiseModel):
    name = "rnn"

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.gru = nn.GRU(
            input_size=cfg.n_mels, hidden_size=64, num_layers=2,
            batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(128, cfg.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = x.squeeze(1).transpose(1, 2)
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])
