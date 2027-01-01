from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config.audio import AUDIO_CFG
from ..config.constants import DEFAULT_FLAT_LABELS
from ..datasets.audio_noise_dataset import AudioNoiseDataset
from ..models.noise_model import ModelConfig
from .dataset import AudioDataset
from .model_factory import ModelFactory
from .predictor import AudioPredictor


class Evaluator:
    def __init__(
        self,
        data_dir: Path,
        checkpoint_dir: Path | None = None,
        device: torch.device | None = None,
        batch_size: int = 16,
        flat_labels=DEFAULT_FLAT_LABELS,
    ):
        self.data_dir = Path(data_dir)
        self.checkpoint_dir = checkpoint_dir
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.dataset = AudioDataset(data_dir, flat_labels)

    def evaluate(self):
        file_paths, labels, class_names = self.dataset.discover_sound_files()

        num_samples = int(AUDIO_CFG.sample_rate * AUDIO_CFG.duration_sec)
        time_frames = num_samples // AUDIO_CFG.hop_length + 1
        cfg = ModelConfig(
            n_mels=AUDIO_CFG.n_mels,
            time_frames=time_frames,
            num_classes=len(class_names),
        )

        dataset = AudioNoiseDataset(file_paths, labels)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        models = ModelFactory.build(cfg, self.checkpoint_dir, self.device, class_names)
        predictor = AudioPredictor(self.device)
        file_headers = [str(p.relative_to(self.data_dir)) for p in file_paths]

        rows = []
        for model in models:
            predictions = predictor.predict(model, loader, class_names)
            cells = [class_names[i] for i in predictions]
            rows.append([model.name, *cells])

        return {
            "headers": ["model", *file_headers],
            "rows": rows,
            "file_paths": file_paths,
            "labels": labels,
            "class_names": class_names,
        }
