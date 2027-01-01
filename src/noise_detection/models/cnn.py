"""Convolutional Neural Network (CNN) model."""

import torch.nn as nn
from torch import Tensor

from .noise_model import ModelConfig, NoiseModel


class CNN(NoiseModel):
    name = "cnn"

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(32, cfg.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x).flatten(1)
        return self.classifier(x)
