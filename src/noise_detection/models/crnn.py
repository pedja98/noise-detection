"""Convolutional Recurrent Neural Network (CRNN) model."""

import torch.nn as nn
from torch import Tensor

from .noise_model import ModelConfig, NoiseModel


class CRNN(NoiseModel):
    name = "crnn"

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )
        self.gru = nn.GRU(
            input_size=16 * (cfg.n_mels // 2), hidden_size=64,
            batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(128, cfg.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.cnn(x)
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])
