"""Tracks training progress across epochs and prints per-epoch summaries."""

from pathlib import Path
from collections import defaultdict
import time

import torch
from sklearn.metrics import f1_score


class TrainingProgressMonitor:
    """Tracks and displays training progress for multiple models across epochs.

    Stores history of loss, macro-F1, and latency per model per epoch,
    and prints a summary table after each epoch.
    """

    def __init__(self, device: torch.device, class_names: list | None = None):
        self.device = device
        self.class_names = class_names or []
        # history[model_name][epoch] = {"loss": float, "f1": float, "latency_ms": float}
        self.history: dict[str, dict[int, dict]] = defaultdict(dict)

    def record(self, model_name: str, epoch: int, loss: float | None,
               f1: float | None, latency_ms: float | None) -> None:
        """Record metrics for a model at a given epoch."""
        self.history[model_name][epoch] = {
            "loss": loss,
            "f1": f1,
            "latency_ms": latency_ms,
        }

    def print_epoch_summary(self, epoch: int, total_epochs: int) -> None:
        """Print a summary table of all models' progress after this epoch."""
        lines = []
        lines.append("-" * 70)
        lines.append(
            f"Epoch {epoch}/{total_epochs} — Training Progress"
        )
        lines.append("-" * 70)

        # Table header
        header = f"{'Model':<12} | {'Loss':>8} | {'F1':>8} | {'Latency':>10}"
        lines.append(header)
        lines.append("-" * 70)

        # Per-model rows
        import sys
        for model_name in sorted(self.history.keys()):
            entries = self.history[model_name]
            # Latest epoch stats
            latest_epoch = max(entries.keys())
            latest = entries[latest_epoch]
            loss_str = f"{latest['loss']:.4f}" if latest["loss"] is not None else "—"
            f1_str = f"{latest['f1']:.4f}" if latest["f1"] is not None else "—"
            latency_str = f"{latest['latency_ms']:.2f}" if latest["latency_ms"] is not None else "—"

            line = f"{model_name:<12} | {loss_str:>8} | {f1_str:>8} | {latency_str:>10}"
            lines.append(line)

        # Show trend if we have multiple epochs
        if epoch > 1:
            lines.append("-" * 70)
            lines.append(
                "Trend: F1 improving" if self._f1_trend_is_improving()
                else "Trend: F1 declining"
            )
            lines.append("-" * 70)

        print("\n".join(lines), file=sys.stderr)

    def _get_model(self, model_name: str):
        """Return the most recently built model of this name.

        In practice the caller should pass the model directly; this is a
        best-effort helper for display purposes.
        """
        # Return None; caller should pass model explicitly if needed.
        return None

    def _f1_trend_is_improving(self) -> bool:
        """Check if macro-F1 has shown overall improvement across recorded epochs."""
        f1_vals = []
        for model_entries in self.history.values():
            for ep, data in sorted(model_entries.items()):
                if data["f1"] is not None:
                    f1_vals.append(data["f1"])
        if len(f1_vals) < 2:
            return False
        # Simple: first half vs second half
        mid = len(f1_vals) // 2
        return sum(f1_vals[mid:]) / max(1, len(f1_vals) - mid) >= sum(f1_vals[:mid]) / mid

    def summary(self) -> dict:
        """Return a dict with the latest metrics per model."""
        result = {}
        for model_name, entries in self.history.items():
            latest_epoch = max(entries.keys())
            latest = entries[latest_epoch]
            result[model_name] = {
                "epoch": latest_epoch,
                "loss": latest["loss"],
                "f1": latest["f1"],
                "latency_ms": latest["latency_ms"],
            }
        return result
