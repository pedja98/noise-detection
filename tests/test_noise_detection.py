import struct

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from noise_detection import main
from noise_detection.audio.checkpoint_manager import CheckpointManager
from noise_detection.audio.dataset import AudioDataset
from noise_detection.audio.model_factory import ModelFactory
from noise_detection.audio.predictor import AudioPredictor
from noise_detection.config.audio import AUDIO_CFG
from noise_detection.datasets.audio_noise_dataset import AudioNoiseDataset
from noise_detection.models.ast import AST
from noise_detection.models.cnn import CNN
from noise_detection.models.crnn import CRNN
from noise_detection.models.dnn import DNN
from noise_detection.models.noise_model import ModelConfig
from noise_detection.models.panns import PANNsCNN14
from noise_detection.models.rnn import RNN


def write_wav(path, seconds=2.0, sr=16000, value=0.25):
    n = int(seconds * sr)
    t = np.linspace(0, seconds, n, endpoint=False)
    samples = (value * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    wavfile.write(path, sr, samples)
    return path


def write_24bit_wav(path, sr=16000, frames=160):
    samples = [int(0.5 * ((1 << 23) - 1)) * (1 if i % 2 == 0 else -1) for i in range(frames)]
    data = b"".join(int(s).to_bytes(3, "little", signed=True) for s in samples)
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 3, 3, 24)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(data)) + data)
    return path


# --- Models ---

@pytest.mark.parametrize("cls", [CNN, CRNN, DNN, RNN, AST, PANNsCNN14])
def test_model_forward_shapes(cls):
    cfg = ModelConfig(n_mels=64, time_frames=126, num_classes=2)
    x = torch.randn(2, 1, 64, 126)
    assert cls(cfg)(x).shape == (2, 2)


# --- Dataset ---

def test_dataset_shape_and_normalization(tmp_path):
    p = write_wav(tmp_path / "a.wav")
    ds = AudioNoiseDataset([p], [1])
    spec, label = ds[0]
    assert spec.shape == (1, AUDIO_CFG.n_mels, 126)
    assert label == 1
    assert abs(float(spec.mean())) < 1e-4
    assert abs(float(spec.std()) - 1.0) < 1e-2


def test_dataset_pads_and_truncates(tmp_path):
    short = write_wav(tmp_path / "short.wav", seconds=0.5)
    long = write_wav(tmp_path / "long.wav", seconds=3.0)
    ds = AudioNoiseDataset([short, long], [0, 0])
    for i in range(2):
        spec, _ = ds[i]
        assert spec.shape == (1, AUDIO_CFG.n_mels, 126)


def test_dataset_rejects_mismatched_labels(tmp_path):
    p = write_wav(tmp_path / "a.wav")
    with pytest.raises(ValueError):
        AudioNoiseDataset([p], [0, 1])


def test_dataset_24bit_wav_scaling(tmp_path):
    p = write_24bit_wav(tmp_path / "24bit.wav")
    wav, sr = AudioNoiseDataset.load_audio(p)
    assert sr == 16000
    assert wav.shape == (1, 160)
    # Samples are +/- 0.5 full scale.
    assert torch.allclose(wav.abs(), torch.full_like(wav, 0.5), atol=1e-3)


# --- Discovery ---

def test_discover_folder_per_class(tmp_path):
    (tmp_path / "ok").mkdir()
    (tmp_path / "glitch" / "nested").mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    (tmp_path / ".hidden").mkdir()
    write_wav(tmp_path / "ok" / "a.wav")
    write_wav(tmp_path / "glitch" / "nested" / "b.wav")
    write_wav(tmp_path / ".hidden" / "c.wav")
    files, labels, names = AudioDataset(tmp_path).discover_sound_files()
    assert names == ["glitch", "ok"]
    assert labels == [0, 1]
    assert len(files) == 2


def test_discover_flat(tmp_path):
    write_wav(tmp_path / "a.wav")
    write_wav(tmp_path / "b.wav")
    files, labels, names = AudioDataset(tmp_path, ("yes", "no")).discover_sound_files()
    assert names == ["yes", "no"]
    assert labels == [0, 0]
    assert len(files) == 2


def test_discover_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        AudioDataset(tmp_path / "nope").discover_sound_files()


# --- Checkpoints ---

def test_checkpoint_roundtrip_and_class_order_warning(tmp_path, capsys):
    cfg = ModelConfig(n_mels=64, time_frames=126, num_classes=2)
    model = CNN(cfg)

    path = tmp_path / "cnn.pt"
    CheckpointManager.save(model, path, cfg, ["glitch", "ok"])
    models = ModelFactory.build(cfg, tmp_path, torch.device("cpu"), class_names=["ok", "glitch"])
    loaded = next(m for m in models if m.name == "cnn")
    assert getattr(loaded, "_checkpoint_class_names") == ["glitch", "ok"]
    err = capsys.readouterr().err
    assert "Loaded checkpoint" in err
    assert "remapping predictions" in err


def test_checkpoint_incompatible_type_is_skipped(tmp_path, capsys):
    cfg = ModelConfig(n_mels=64, time_frames=126, num_classes=2)
    # DNN expects n_mels*time_frames input; CNN weights cannot load into it.
    cnn = CNN(cfg)
    path = tmp_path / "dnn.pt"
    torch.save({"state_dict": cnn.state_dict(), "class_names": ["ok", "glitch"]}, path)
    models = ModelFactory.build(cfg, tmp_path, torch.device("cpu"), class_names=["ok", "glitch"])
    dnn = next(m for m in models if m.name == "dnn")
    assert not hasattr(dnn, "_checkpoint_class_names")
    assert "failed to load checkpoint" in capsys.readouterr().err


def test_predict_classes_remaps_checkpoint_labels():
    class FixedModel(torch.nn.Module):
        def forward(self, x):
            logits = torch.tensor([[0.0, 10.0]])  # predicts index 1
            return logits

    model = FixedModel()
    model._checkpoint_class_names = ["glitch", "ok"]
    loader = [(torch.zeros(1, 1, 64, 126), torch.tensor([0]))]
    # checkpoint index 1 == "ok", which is index 0 in current class_names
    predictor = AudioPredictor(torch.device("cpu"))
    preds = predictor.predict(model, loader, class_names=["ok", "glitch"])
    assert preds == [0]


# --- CLI / output ---

def test_main_writes_stdout_and_file(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    write_wav(data / "a.wav")
    out = tmp_path / "out" / "results.csv"
    main([str(data), "--batch-size", "2", "--output", str(out)])
    captured = capsys.readouterr().out
    file_content = out.read_text()
    assert captured == file_content
    assert file_content.splitlines()[0].startswith("model,")


def test_main_train_saves_checkpoints_and_evaluates(tmp_path, capsys):
    data = tmp_path / "data"
    (data / "ok").mkdir(parents=True)
    (data / "glitch").mkdir()
    write_wav(data / "ok" / "a.wav")
    write_wav(data / "glitch" / "b.wav")
    ckpt = tmp_path / "checkpoints"
    main([str(data), "--train-epochs", "1", "--checkpoint-dir", str(ckpt), "--batch-size", "2"])
    assert sorted(p.name for p in ckpt.glob("*.pt")) == [
        "ast.pt",
        "cnn.pt",
        "crnn.pt",
        "dnn.pt",
        "panns.pt",
        "rnn.pt",
    ]
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("model,")


def test_main_train_requires_checkpoint_dir(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--train-epochs", "1"])


def test_main_rejects_bad_labels(tmp_path):
    write_wav(tmp_path / "a.wav")
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--labels", ","])
