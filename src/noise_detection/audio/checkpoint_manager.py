from ..models.noise_model import ModelConfig, NoiseModel
from pathlib import Path
import torch

class CheckpointManager:

    @staticmethod
    def save(model: NoiseModel, path: Path, cfg: ModelConfig, class_names):
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "state_dict": model.state_dict(),
                "cfg": {
                    "n_mels": cfg.n_mels,
                    "time_frames": cfg.time_frames,
                    "num_classes": cfg.num_classes,
                },
                "class_names": list(class_names),
            },
            path,
        )

    @staticmethod
    def load(checkpoint: Path, device: torch.device):
        loaded = torch.load(
            checkpoint,
            map_location=device,
            weights_only=True,
        )

        if isinstance(loaded, dict) and "state_dict" in loaded:
            return (
                loaded["state_dict"],
                loaded.get("cfg"),
                loaded.get("class_names"),
            )

        return loaded, None, None