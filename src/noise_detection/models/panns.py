"""Pretrained Audio Neural Networks (PANNs) CNN14-style audio tagging model."""

from torch import Tensor, nn

from .noise_model import ModelConfig, NoiseModel


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class PANNsCNN14(NoiseModel):
    """Compact PANNs CNN14-style convolutional audio tagging network.

    Uses six double-convolution blocks with batch normalization and average
    pooling over the log-mel spectrogram, followed by global pooling and a
    classification head.
    """

    name = "panns"

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        channels = (16, 32, 64, 128, 256, 512)
        blocks = []
        in_channels = 1
        for out_channels in channels:
            blocks.append(_ConvBlock(in_channels, out_channels))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(channels[-1], cfg.num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(x)
