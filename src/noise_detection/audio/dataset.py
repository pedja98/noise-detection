from pathlib import Path

from ..config.audio import AUDIO_CFG
from ..config.constants import DEFAULT_FLAT_LABELS


class AudioDataset:
    def __init__(self, data_dir: Path, flat_labels=DEFAULT_FLAT_LABELS):
        self.data_dir = Path(data_dir)
        self.flat_labels = flat_labels

    def discover_sound_files(self):
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        file_paths, labels, class_names = [], [], []

        for class_dir in sorted(
            p for p in self.data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        ):
            files = sorted(
                p
                for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in AUDIO_CFG.extensions
            )
            if not files:
                continue

            class_idx = len(class_names)
            class_names.append(class_dir.name)
            file_paths.extend(files)
            labels.extend([class_idx] * len(files))

        # Flat layout: audio files directly inside data_dir.
        if not file_paths:
            flat_files = sorted(
                p
                for p in self.data_dir.iterdir()
                if p.is_file() and p.suffix.lower() in AUDIO_CFG.extensions
            )
            if flat_files:
                class_names = list(self.flat_labels)
                file_paths.extend(flat_files)
                labels.extend([0] * len(flat_files))

        if not file_paths:
            raise ValueError(
                f"No audio files found in {self.data_dir}. Put audio files directly in "
                f"{self.data_dir} (flat) or use one subfolder per class "
                f"(e.g. {self.data_dir}/noise/*.wav, {self.data_dir}/not_noise/*.wav)."
            )
        return file_paths, labels, class_names
