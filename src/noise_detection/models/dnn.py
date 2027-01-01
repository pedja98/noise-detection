"""Deep Neural Network (DNN) model (multi-layer perceptron)."""

import torch.nn as nn
from torch import Tensor

from .noise_model import ModelConfig, NoiseModel


class DNN(NoiseModel):
    name = "dnn"

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(cfg.n_mels * cfg.time_frames, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, cfg.num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
