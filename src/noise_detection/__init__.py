import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, random_split

from .audio.dataset import AudioDataset
from .audio.evaluator import Evaluator
from .audio.model_trainer import ModelTrainer
from .audio.training_progress import TrainingProgressMonitor
from .config.audio import AUDIO_CFG
from .config.constants import DEFAULT_FLAT_LABELS, MODEL_CLASSES
from .datasets.audio_noise_dataset import AudioNoiseDataset
from .export.csv_exporter import CSVExporter
from .models.noise_model import ModelConfig


def train_models(
    data_dir: Path,
    checkpoint_dir: Path,
    epochs: int,
    device: torch.device | None = None,
    batch_size: int = 16,
    flat_labels=DEFAULT_FLAT_LABELS,
):
    """Train every model on folder-per-class data and save checkpoints."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    file_paths, labels, class_names = AudioDataset(data_dir, flat_labels).discover_sound_files()
    if len(set(labels)) < 2:
        raise ValueError(
            "Training requires labeled folder-per-class data with at least two "
            "non-empty class subfolders."
        )
    if len(file_paths) < 2:
        raise ValueError("Training requires at least two audio files.")

    num_samples = int(AUDIO_CFG.sample_rate * AUDIO_CFG.duration_sec)
    time_frames = num_samples // AUDIO_CFG.hop_length + 1
    cfg = ModelConfig(
        n_mels=AUDIO_CFG.n_mels,
        time_frames=time_frames,
        num_classes=len(class_names),
    )

    dataset = AudioNoiseDataset(file_paths, labels)
    val_size = max(1, len(file_paths) // 5)
    val_size = min(val_size, len(file_paths) - 1)
    train_set, val_set = random_split(
        dataset,
        [len(file_paths) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    progress = TrainingProgressMonitor(device)
    trainer = ModelTrainer(device, progress_monitor=progress)
    for model_cls in MODEL_CLASSES:
        model = model_cls(cfg)
        trainer.train(model, train_loader, epochs=epochs, val_loader=val_loader)
        trainer.benchmark(
            model.name,
            model,
            val_loader,
            save_path=checkpoint_dir / f"{model.name}.pt",
            cfg=cfg,
            class_names=class_names,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run all noise-detection models on audio files (folder per class)."
    )
    parser.add_argument(
        "data_dir",
        nargs="?",
        default="data",
        type=Path,
        help="Directory with audio files (flat) or one subfolder per class (default: data)",
    )
    parser.add_argument(
        "--labels",
        default=",".join(DEFAULT_FLAT_LABELS),
        help="Comma-separated class names used when audio files are flat in "
        "data_dir (default: ok,glitch)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory with optional <model>.pt checkpoints",
    )
    parser.add_argument(
        "--train-epochs",
        type=int,
        default=0,
        help="If > 0, train each model on folder-per-class data for this many "
        "epochs and save checkpoints to --checkpoint-dir before evaluating "
        "(requires --checkpoint-dir)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Also write the CSV table to this file in addition to stdout. "
        "If not provided, a timestamped file in `results/` will be used.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    flat_labels = tuple(label.strip() for label in args.labels.split(",") if label.strip())
    if not flat_labels:
        parser.error("--labels must contain at least one comma-separated class name")

    if args.train_epochs > 0 and args.checkpoint_dir is None:
        parser.error("--train-epochs requires --checkpoint-dir")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    # Determine output path: use timestamped file in results/ if not provided
    output_path = args.output
    if output_path is None:
        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = results_dir / f"result_{timestamp}.csv"

    try:
        if args.train_epochs > 0:
            train_models(
                args.data_dir,
                args.checkpoint_dir,
                epochs=args.train_epochs,
                batch_size=args.batch_size,
                flat_labels=flat_labels,
            )
        result = Evaluator( 
            args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            batch_size=args.batch_size,
            flat_labels=flat_labels,
            ).evaluate()
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    CSVExporter.export(result["headers"], result["rows"], output_path)


if __name__ == "__main__":
    main()
