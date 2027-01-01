"""Audio Spectrogram Transformer (AST) model."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .noise_model import ModelConfig, NoiseModel


class AST(NoiseModel):
    """Audio Spectrogram Transformer for audio classification.

    Splits the log-mel spectrogram into patches, embeds them, and applies a
    Transformer encoder with a CLS token, following the AST architecture.
    """

    name = "ast"

    def __init__(
        self,
        cfg: ModelConfig,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        patch_size: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(cfg)
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        self.patches_f = math.ceil(cfg.n_mels / patch_size)
        self.patches_t = math.ceil(cfg.time_frames / patch_size)
        num_patches = self.patches_f * self.patches_t

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, cfg.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        _, _, n_frames, n_time = x.shape
        pad_f = (self.patch_size - n_frames % self.patch_size) % self.patch_size
        pad_t = (self.patch_size - n_time % self.patch_size) % self.patch_size
        if pad_f or pad_t:
            x = F.pad(x, (0, pad_t, 0, pad_f))

        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(patches.size(0), -1, -1)
        x = torch.cat((cls, patches), dim=1)
        x = self.dropout(x + self.pos_embed[:, : x.size(1), :])
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.classifier(x)
