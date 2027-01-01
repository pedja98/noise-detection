# Noise Detection — Usage Guide

This project runs six PyTorch models (`cnn`, `crnn`, `dnn`, `rnn`, `ast`, `panns`)
on audio files organized in a folder-per-class layout and prints a CSV table of
predicted classes. `ast` is an Audio Spectrogram Transformer and `panns` is a
compact PANNs CNN14-style audio tagging network.

For a detailed explanation of labeled training data, what training does, how
checkpoints persist across sessions, and how to test trained models on new
audio, see [`docs/training_and_testing.md`](docs/training_and_testing.md).

## Quick start

If you have labeled audio in folder‑per‑class format, run the two‑step workflow
below:

### 1️⃣ Train the models (saves checkpoints)

```bash
uv run noise-detection data \
    --train-epochs 10 \
    --checkpoint-dir checkpoints \
    --batch-size 16
```

This trains every model on your data for 10 epochs and stores each checkpoint as
`checkpoints/<model>.pt`.  Metrics (params, macro‑F1, latency) are printed to
stderr.

### 2️⃣ Evaluate with the trained checkpoints

```bash
uv run noise-detection data \
    --checkpoint-dir checkpoints \
    --output results.csv
```

This loads the checkpoints, runs inference on all audio files in `data/`,
prints a CSV table to stdout, and writes it to `results.csv`.

---

## Requirements

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) (a virtualenv already exists in `.venv`)

Install / sync dependencies:

```bash
uv sync
```

If you prefer the existing venv directly:

```bash
source .venv/bin/activate
```

## Where to put `.wav` files

`data/` already exists in the project root. You can just drop your audio files
directly into it — no subfolders needed:

```text
data/
├── sample1.wav
├── sample2.wav
└── ...
```

When files are flat in `data/`, the models predict one of the labels given by
`--labels` (default: `ok,glitch`). For example:

```bash
uv run noise-detection data --labels ok,glitch
```

You can also use the older **folder-per-class** layout, where subfolder names
are the class labels and the models are compared against them:

```text
data/
├── noise/
│   ├── sample1.wav
│   └── ...
└── not_noise/
    ├── sample1.wav
    └── ...
```

Rules for the dataset layout:

- Flat files directly in `data/` are evaluated as unlabeled inputs. If any
  class subfolders with audio exist, they take precedence over flat files.
- In folder-per-class mode every subdirectory is a class (sorted alphabetically).
- Supported extension: `.wav`. The loader tries `torchaudio` first and falls
  back to `scipy.io.wavfile` if torchaudio codecs (torchcodec) are unavailable.
  Other formats (`.flac`, `.ogg`, `.mp3`, `.m4a`) require installing
  `torchcodec` and are not discovered by default.
- Subdirectories are searched recursively, so nested folders inside a class
  folder also work.
- Empty class folders are ignored.
- Audio is converted to mono, resampled to 16 kHz, and padded/truncated to
  2 seconds.
- Put only audio you want evaluated in `data/`; every file found is included in
  the output table.

> Note: audio files under `data/` are gitignored (the folder itself is kept via
> `data/.gitkeep`), so your samples will not be committed.

> Important: the models only know what they were trained on. With no checkpoints
> they run with **untrained (random) weights**, so predictions are meaningless.
> To actually detect glitches, train on labeled examples (e.g. `ok`/`glitch`
> folder-per-class data) and pass the resulting checkpoints via
> `--checkpoint-dir`.

### Optional: model checkpoints

Trained weights are optional. Put them in a separate directory, named after the
model:

```text
checkpoints/
├── ast.pt
├── cnn.pt
├── crnn.pt
├── dnn.pt
├── panns.pt
└── rnn.pt
```

`.pth` is also accepted. Without a matching checkpoint the model runs with
untrained weights and a warning is printed to stderr.

Checkpoints are saved as a dict containing `state_dict`, the model `cfg`
(`n_mels`, `time_frames`, `num_classes`), and `class_names`. Plain state-dict
checkpoints are still accepted for backwards compatibility. If a checkpoint was
trained with a different class order, predictions are remapped by class name; if
the architecture/class count does not match the current data, the checkpoint is
skipped with a warning.

### Training

Train on labeled folder‑per‑class data and save checkpoints (first step of the
quick‑start workflow):

```bash
uv run noise-detection data --train-epochs 10 --checkpoint-dir checkpoints
```

This trains every model, saves `checkpoints/<model>.pt`, and then evaluates all
models (using the freshly saved checkpoints) on the data. A random 20% split of
the files is held out for validation (at least one file), and metrics (params,
macro F1, latency) are printed to stderr. Use a single `--checkpoint-dir` for
both saving and loading.

After training, run the **evaluation** step:

```bash
uv run noise-detection data --checkpoint-dir checkpoints --output results.csv
```

## How to run the project

Run the CLI with the data directory as an argument (defaults to `data`):

```bash
uv run noise-detection data
```

With checkpoints and CSV output:

```bash
uv run noise-detection data --checkpoint-dir checkpoints --output results.csv
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `data_dir` (positional) | `data` | Folder with flat audio files or one subfolder per class |
| `--labels` | `ok,glitch` | Class names used for the flat (unlabeled) layout |
| `--checkpoint-dir` | none | Directory with optional `<model>.pt` / `.pth` checkpoints (and where `--train-epochs` saves them) |
| `--train-epochs` | `0` | If > 0, train each model on folder-per-class data for this many epochs before evaluating (requires `--checkpoint-dir`) |
| `--output` | none | Also write the CSV table to this file (in addition to stdout) |
| `--batch-size` | `16` | Inference / training batch size |

The output is a CSV table whose first column is the model name and whose remaining
columns are the relative paths of each audio file, e.g.:

```text
model,noise/sample1.wav,not_noise/sample1.wav
cnn,not_noise,not_noise
...
```

`uv run` automatically uses the project virtualenv; `source .venv/bin/activate`
followed by `noise-detection data` works too.

## How to run tests

`pytest` is a dev dependency and tests live in `tests/`:

```bash
uv run pytest
```

A quick manual forward-pass sanity check (no data needed):

```bash
uv run python -c "
import torch
from noise_detection.models.noise_model import ModelConfig
from noise_detection.models.ast import AST
from noise_detection.models.cnn import CNN
from noise_detection.models.crnn import CRNN
from noise_detection.models.dnn import DNN
from noise_detection.models.panns import PANNsCNN14
from noise_detection.models.rnn import RNN
cfg = ModelConfig(n_mels=64, time_frames=126, num_classes=2)
x = torch.randn(2, 1, 64, 126)
for cls in (CNN, CRNN, DNN, RNN, AST, PANNsCNN14):
    print(cls.name, cls(cfg)(x).shape)
"
```

Expected output: each model prints a shape of `torch.Size([2, 2])`.

## Command cheat sheet

| Command | What it does | When to use it |
| --- | --- | --- |
| `uv sync` | Installs/synchronizes dependencies using `pyproject.toml` and `uv.lock`. | First-time setup or after dependencies change. |
| `uv run noise-detection data --train-epochs 10 --checkpoint-dir checkpoints` | Trains all six models on folder-per-class data in `data/` (random 80/20 train/val split), saves `checkpoints/<model>.pt`, prints validation metrics to stderr, then evaluates on `data/`. | Creating checkpoints for the first time or retraining on labeled data. |
| `uv run noise-detection data --checkpoint-dir checkpoints --output results.csv` | Loads the trained checkpoints from `checkpoints/` and runs inference on `data/` **without training**; writes the prediction CSV. | Producing predictions with existing models, or re-running evaluation after training. |
| `uv run noise-detection data --labels ok,glitch` | Runs inference on flat `.wav` files in `data/` using the given class names (default `ok,glitch`). | Unlabeled audio placed directly in `data/`; use `--checkpoint-dir` if you have trained models. |
| `uv run noise-detection train_data --train-epochs 10 --checkpoint-dir checkpoints --output results/train_eval.csv` | Trains on a dedicated folder-per-class training set (`train_data/`) and saves checkpoints. | Your labeled training data lives in its own folder (dataset A). |
| `uv run noise-detection test_data --checkpoint-dir checkpoints --output results/test_predictions.csv` | Runs inference with saved checkpoints on a different folder (`test_data/`), labeled or flat, without training. | Checking generalization on a held-out test set (dataset B); compare the CSV predictions with the folder labels for accuracy/F1. |
| `uv run pytest` | Runs the test suite in `tests/`. | Verifying everything still works after code changes. |
| `source .venv/bin/activate` then `noise-detection data` | Runs the CLI from the existing virtualenv instead of via `uv run`. | Optional, if you prefer working inside an activated venv. |

Notes:

- Training (`--train-epochs`) requires **folder-per-class** data with at least two non-empty class subfolders.
- A test set used with checkpoints must have the **same class names and number of classes** as the training set.
- To train on one dataset and test on another, run the training command first, then run the test command pointing at the other folder with the same `--checkpoint-dir`.
