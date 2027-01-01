import os
import struct
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset

from ..config.audio import AUDIO_CFG


class AudioNoiseDataset(Dataset):
    def __init__(
        self,
        file_paths,
        labels,
        sample_rate=AUDIO_CFG.sample_rate,
        duration_sec=AUDIO_CFG.duration_sec,
        n_mels=AUDIO_CFG.n_mels,
        n_fft=AUDIO_CFG.n_fft,
        hop_length=AUDIO_CFG.hop_length,
    ):
        if len(file_paths) != len(labels):
            raise ValueError(
                f"file_paths ({len(file_paths)}) and labels ({len(labels)}) must have the same length"
            )
        self.file_paths = file_paths
        self.labels = labels
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration_sec)
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB()

    @staticmethod
    def _wav_bits_per_sample(path):
        """Read the bits-per-sample field from a WAV file's fmt chunk."""
        try:
            with open(path, "rb") as f:
                header = f.read(12)
                if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                    return None
                while True:
                    chunk_header = f.read(8)
                    if len(chunk_header) < 8:
                        return None
                    chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
                    if chunk_id == b"fmt ":
                        fmt = f.read(chunk_size)
                        if len(fmt) < 16:
                            return None
                        _, _, _, _, _, bits_per_sample = struct.unpack("<HHIIHH", fmt[:16])
                        return bits_per_sample
                    f.seek(chunk_size + (chunk_size & 1), os.SEEK_CUR)
        except OSError:
            return None

    @staticmethod
    def _to_float32(data, path):
        """Convert raw PCM/float samples to float32 in [-1, 1]."""
        if np.issubdtype(data.dtype, np.floating):
            return data.astype(np.float32)
        if data.dtype == np.uint8:
            return (data.astype(np.float32) - 128.0) / 128.0

        bits = None
        if data.dtype == np.int32:
            # scipy returns both 24-bit and 32-bit PCM as int32. Depending on
            # the WAV header/scipy version, 24-bit samples may be left-justified
            # (values up to ~2**31) or right-justified (values up to ~2**23).
            bits = AudioNoiseDataset._wav_bits_per_sample(path)
            peak = int(np.abs(data).max(initial=0))
            if bits == 24 and peak > (1 << 23):
                bits = 32
            elif bits not in (24, 32):
                bits = 24 if peak <= (1 << 23) else 32
        if bits is None:
            bits = data.dtype.itemsize * 8
        scale = float(1 << (bits - 1))
        return data.astype(np.float32) / scale

    @staticmethod
    def load_audio(path):
        """Load audio as a [channels, samples] float tensor, with a WAV fallback."""
        try:
            return torchaudio.load(path)
        except (ImportError, RuntimeError, OSError):
            if Path(path).suffix.lower() != ".wav":
                raise
            from scipy.io import wavfile
            from scipy.io.wavfile import WavFileWarning

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WavFileWarning)
                sr, data = wavfile.read(path)
            if data.ndim == 1:
                data = data[:, None]
            data = AudioNoiseDataset._to_float32(data, path)
            return torch.from_numpy(data.T.copy()), sr

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        wav, sr = AudioNoiseDataset.load_audio(self.file_paths[idx])
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)  # Convert to mono
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        # Pad or truncate to fixed length
        if wav.shape[1] < self.num_samples:
            wav = nn.functional.pad(wav, (0, self.num_samples - wav.shape[1]))
        else:
            wav = wav[:, : self.num_samples]

        # Shape: [1, n_mels, time_frames]
        spec = self.to_db(self.mel_spec(wav))
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)
        return spec, self.labels[idx]
