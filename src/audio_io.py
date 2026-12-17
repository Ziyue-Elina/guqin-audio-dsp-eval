"""Audio I/O utilities and controlled noise injection at calibrated SNR levels."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf


def load_audio(
    file_path: str | Path,
    sr: int = 22050,
    mono: bool = True,
    normalize: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load an audio file, resample to target `sr`, and optionally peak-normalize."""
    y, actual_sr = librosa.load(str(file_path), sr=sr, mono=mono)
    y = y.astype(np.float64)
    if normalize:
        peak = np.max(np.abs(y))
        if peak > 0:
            y = 0.95 * (y / peak)
    return y, actual_sr


def save_audio(file_path: str | Path, y: np.ndarray, sr: int) -> None:
    """Save waveform safely clipped to [-1.0, 1.0] as 16-bit PCM WAV."""
    out = Path(file_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    y_safe = np.clip(y, -1.0, 1.0).astype(np.float32)
    sf.write(str(out), y_safe, sr, subtype="PCM_16")


def add_controlled_noise(
    clean: np.ndarray,
    sr: int,
    snr_db: float,
    noise_type: str = "white",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mix controlled synthetic noise into `clean` at exact target SNR (dB).

    Parameters
    ----------
    clean : np.ndarray
        Clean reference signal.
    sr : int
        Sampling rate in Hz.
    snr_db : float
        Target Signal-to-Noise Ratio in decibels (10 * log10(P_signal / P_noise)).
    noise_type : {"white", "pink_hum"}
        - "white": broadband additive white Gaussian noise (AWGN).
        - "pink_hum": realistic room/recording noise combining 1/f pink ambient
          floor with 50 Hz European mains hum and its 100 Hz / 150 Hz harmonics.
    seed : int
        Random seed for deterministic reproducibility.

    Returns
    -------
    noisy : np.ndarray
        Clean signal plus scaled noise.
    noise_scaled : np.ndarray
        Exact additive noise component applied.
    """
    rng = np.random.default_rng(seed)
    n = len(clean)

    if noise_type == "white":
        raw_noise = rng.standard_normal(n)
    elif noise_type == "pink_hum":
        # Generate 1/f-like pink noise in frequency domain
        white = rng.standard_normal(n)
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        spec = np.fft.rfft(white)
        scale = np.ones_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
        pink = np.fft.irfft(spec * scale, n=n)
        pink = pink / (np.std(pink) + 1e-12)

        # Add 50 Hz mains hum + 2nd & 3rd harmonics (typical indoor acoustic capture)
        t = np.arange(n) / sr
        hum = (
            0.55 * np.sin(2.0 * np.pi * 50.0 * t)
            + 0.28 * np.sin(2.0 * np.pi * 100.0 * t + 0.4)
            + 0.14 * np.sin(2.0 * np.pi * 150.0 * t + 0.9)
        )
        hum = hum / (np.std(hum) + 1e-12)
        raw_noise = 0.70 * pink + 0.30 * hum
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type!r}")

    # Calibrate noise RMS to exact target SNR over active signal power
    signal_power = np.mean(clean ** 2) + 1e-12
    noise_power = np.mean(raw_noise ** 2) + 1e-12
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_scaled = raw_noise * np.sqrt(target_noise_power / noise_power)
    noisy = clean + noise_scaled
    return noisy, noise_scaled
