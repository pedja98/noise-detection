import sys
import time

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .checkpoint_manager import CheckpointManager
from .training_progress import TrainingProgressMonitor


class ModelTrainer:
    def __init__(self, device: torch.device, progress_monitor: TrainingProgressMonitor | None = None):
        self.device = device
        self.progress_monitor = progress_monitor or TrainingProgressMonitor(device)

    def train(self, model, train_loader, epochs=10, val_loader=None):
        """Train model for the given number of epochs.

        After each epoch (if val_loader is provided), records progress and prints a summary.
        """
        model.to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, epochs + 1):
            model.train()

            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)

                optimizer.zero_grad()

                loss = criterion(model(x), y)

                loss.backward()
                optimizer.step()

            # Evaluate after this epoch if validation data is available
            if val_loader is not None:
                metrics = self._eval_epoch(model, val_loader)
                model_name = getattr(model, "name", "unknown")
                self.progress_monitor.record(
                    model_name,
                    epoch,
                    loss=float(loss.item()) if loss is not None else None,
                    f1=metrics["macro_f1"],
                    latency_ms=metrics["latency_ms"],
                )
                self.progress_monitor.print_epoch_summary(epoch, epochs)

    def _eval_epoch(self, model, val_loader) -> dict:
        """Run one evaluation epoch and return metrics."""
        model.eval()

        preds, targets = [], []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        start_time = time.perf_counter()

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)

                logits = model(x)

                preds.extend(
                    logits.argmax(dim=1).cpu().tolist()
                )
                targets.extend(y.tolist())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        total_ms = (time.perf_counter() - start_time) * 1000

        elapsed_ms = total_ms / len(targets) if targets else float("nan")

        macro_f1 = f1_score(targets, preds, average="macro") if targets else float("nan")

        return {"macro_f1": macro_f1, "latency_ms": elapsed_ms}

    def benchmark(self, name, model, val_loader, save_path=None, cfg=None, class_names=None):
        if save_path is not None:
            CheckpointManager.save(model, save_path, cfg or model.cfg, class_names or [])

        model.eval()

        preds, targets = [], []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        start_time = time.perf_counter()

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)

                logits = model(x)

                preds.extend(logits.argmax(dim=1).cpu().tolist())
                targets.extend(y.tolist())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        total_ms = (time.perf_counter() - start_time) * 1000

        elapsed_ms = total_ms / len(targets) if targets else float("nan")

        macro_f1 = f1_score(targets, preds, average="macro") if targets else float("nan")

        params = sum(p.numel() for p in model.parameters())

        print(
            f"{name:<8} | Params: {params:>8,} | "
            f"Macro F1: {macro_f1:.4f} | "
            f"Latency: {elapsed_ms:.2f} ms/file",
            file=sys.stderr,
        )

        return {"macro_f1": macro_f1, "latency_ms": elapsed_ms, "params": params}
