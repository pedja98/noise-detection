# Training and Testing Guide

This guide explains how to train the models, keep their learned weights, and
test them on new audio.

## The six models

| Name | Full name |
| --- | --- |
| `cnn` | Convolutional Neural Network (CNN) |
| `crnn` | Convolutional Recurrent Neural Network (CRNN) |
| `dnn` | Deep Neural Network (DNN), multi-layer perceptron |
| `rnn` | Recurrent Neural Network (RNN) using GRU layers |
| `ast` | Audio Spectrogram Transformer (AST) |
| `panns` | PANNs CNN14-style audio tagging network |

The `ast` and `panns` models are audio-specific architectures. All models are
implemented from scratch, so they start with random weights and need training
before their predictions are meaningful.

## 1. Prepare labeled training audio

Training requires samples whose correct class you already know. Use
folder-per-class layout with at least two non-empty class folders:

```text
train_data/
├── glitch/          # audio that contains glitches
│   ├── bad1.wav
│   ├── bad2.wav
│   └── ...
└── ok/              # clean audio without glitches
    ├── clean1.wav
    ├── clean2.wav
    └── ...
```

Rules:

- Folder names become the class labels (`glitch`, `ok`).
- Supported format is `.wav` by default.
- Keep training audio and test audio in separate folders so evaluation is honest.
- Flat files in `data/` are unlabeled and cannot be used for training until
  sorted into class folders.

## 2. Train and save checkpoints

```bash
uv run noise-detection train_data \
  --train-epochs 10 \
  --checkpoint-dir checkpoints \
  --batch-size 16
```

This trains every model and writes one checkpoint per model:

```text
checkpoints/
├── ast.pt
├── cnn.pt
├── crnn.pt
├── dnn.pt
├── panns.pt
└── rnn.pt
```

`--checkpoint-dir` is required when using `--train-epochs`.

### What training does

1. Loads the labeled audio files from the class folders.
2. Converts each file to mono, resamples it to 16 kHz, pads or truncates it to
   2 seconds, and computes a log-mel spectrogram (`64 × 126`).
3. Splits the files into 80% training and 20% validation (fixed seed `42`).
4. For each epoch:
   - predicts the class for each training sample;
   - computes cross-entropy loss against the true label;
   - uses backpropagation and the Adam optimizer to adjust model weights;
   - evaluates macro-F1 and latency on the validation set and prints progress.
5. Saves the learned weights to `checkpoints/<model>.pt`.
6. Evaluates the trained models on the data so a CSV result is produced.

With very small datasets (for example only one or two files per class),
models can memorize the examples instead of learning useful patterns. Use as
many labeled examples per class as possible.

## 3. Persistence: what happens after shutting down

Training results are saved on disk as checkpoint files. When the project is
closed and opened again:

- **The learned weights remain** in `checkpoints/`.
- The Python process loses in-memory state, but checkpoints are reloaded from
  disk during evaluation.
- Evaluation with `--checkpoint-dir checkpoints` does **not** retrain.
- Running `--train-epochs` again starts training **from scratch**; it does not
  resume from an existing checkpoint.
- Running evaluation without `--checkpoint-dir` (or with missing checkpoints)
  uses random untrained weights, so predictions are meaningless.
- `results/*.csv` files are just previous prediction outputs; they are not model
  memory.

Keep the `checkpoints/` folder safe between sessions.

## 4. Test on new or random audio

### Unlabeled flat audio

Place new `.wav` files directly in a folder such as `test_data/`:

```text
test_data/
├── random1.wav
├── random2.wav
└── random3.wav
```

Run evaluation with the trained checkpoints:

```bash
uv run noise-detection test_data \
  --checkpoint-dir checkpoints \
  --labels ok,glitch \
  --output results/test_predictions.csv
```

Each model predicts one of the labels given by `--labels` (default `ok,glitch`).

Example CSV output:

```text
model,random1.wav,random2.wav,random3.wav
cnn,glitch,ok,glitch
crnn,glitch,glitch,glitch
dnn,ok,ok,glitch
rnn,glitch,ok,glitch
ast,glitch,ok,glitch
panns,glitch,ok,glitch
```

This lets you see where models agree or disagree on new audio.

### Labeled test audio (to check accuracy)

Use the same folder-per-class layout as training:

```text
test_data/
├── glitch/
│   ├── new_bad.wav
│   └── ...
└── ok/
    ├── new_clean.wav
    └── ...
```

Run:

```bash
uv run noise-detection test_data \
  --checkpoint-dir checkpoints \
  --output results/test_predictions.csv
```

The class folder names must match the training class names and number of
classes. Compare the predicted labels in the CSV with the folder names to see
how well each model generalizes.

## Quick summary

```text
training   = labeled examples -> adjust weights -> save checkpoints/<model>.pt
evaluation = load checkpoints -> predict labels on audio -> write CSV
```
