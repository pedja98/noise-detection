from abc import ABC, abstractmethod
from dataclasses import dataclass
from torch import Tensor
import torch.nn as nn

@dataclass(frozen=True)
class ModelConfig:
    n_mels: int
    time_frames: int
    num_classes: int

class NoiseModel(nn.Module, ABC):
    name: str = "model"

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        pass