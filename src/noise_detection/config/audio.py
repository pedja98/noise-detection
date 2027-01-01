from dataclasses import dataclass


@dataclass(frozen=True)
class AudioConfig:
    # Only WAV is supported without torchcodec installed.
    extensions: frozenset[str] = frozenset({".wav"})
    sample_rate: int = 16000
    duration_sec: float = 2.0
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 256


AUDIO_CFG = AudioConfig()
