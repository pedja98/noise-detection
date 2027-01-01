import sys
from pathlib import Path

import torch

from ..config.constants import MODEL_CLASSES
from ..models.noise_model import ModelConfig
from .checkpoint_manager import CheckpointManager


class ModelFactory:
    @staticmethod
    def build(
        cfg: ModelConfig,
        checkpoint_dir: Path | None,
        device: torch.device,
        class_names=None,
    ):
        models = []

        for model_cls in MODEL_CLASSES:
            model = model_cls(cfg)

            if checkpoint_dir is not None:
                for ext in (".pt", ".pth"):
                    checkpoint = checkpoint_dir / f"{model.name}{ext}"
                    if not checkpoint.is_file():
                        continue

                    try:
                        state, ckpt_cfg, ckpt_class_names = CheckpointManager.load(checkpoint, device)

                        if ckpt_cfg is not None:
                            expected = (cfg.n_mels, cfg.time_frames, cfg.num_classes)
                            found = (
                                ckpt_cfg.get("n_mels"),
                                ckpt_cfg.get("time_frames"),
                                ckpt_cfg.get("num_classes"),
                            )
                            if tuple(found) != expected:
                                print(
                                    f"Warning: checkpoint {checkpoint} was trained with "
                                    f"(n_mels, time_frames, num_classes)={found}, but current "
                                    f"data uses {expected}; skipping checkpoint and using "
                                    "untrained weights.",
                                    file=sys.stderr,
                                )
                                break

                        model.load_state_dict(state)

                        if ckpt_class_names is not None and class_names is not None:
                            if list(ckpt_class_names) != list(class_names):
                                if set(ckpt_class_names) == set(class_names):
                                    model._checkpoint_class_names = list(ckpt_class_names)
                                    print(
                                        f"Note: checkpoint {checkpoint} has a different class "
                                        "order; remapping predictions by class name.",
                                        file=sys.stderr,
                                    )
                                else:
                                    print(
                                        f"Warning: checkpoint {checkpoint} class names "
                                        f"{list(ckpt_class_names)} do not match current classes "
                                        f"{list(class_names)}; predictions may be meaningless.",
                                        file=sys.stderr,
                                    )
                        print(f"Loaded checkpoint: {checkpoint}", file=sys.stderr)
                    except RuntimeError as exc:
                        print(
                            f"Warning: failed to load checkpoint {checkpoint}: {exc}. "
                            "Using untrained weights for this model.",
                            file=sys.stderr,
                        )
                        model = model_cls(cfg)
                    break
                else:
                    print(
                        f"Warning: no checkpoint for {model.name} in {checkpoint_dir}; "
                        "using untrained weights.",
                        file=sys.stderr,
                    )

            model.to(device)
            model.eval()
            models.append(model)

        return models
