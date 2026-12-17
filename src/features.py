"""MIR & musical acoustics feature extraction tailored for solo Guqin audio."""

from __future__ import annotations

from typing import Dict

import librosa
import numpy as np


def extract_features(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 55.0,
    fmax: float = 1200.0,
) -> Dict[str, np.ndarray]:
    """Extract time-frequency, pitch (F0), dynamic, and timbral features.

    Guqin pitch range note:
    Open strings typically span ~C2 (~65 Hz) to ~D3 (~147 Hz), while stopped notes
    and high harmonics (*fanyin*) extend beyond 1000 Hz. Using `fmin=55 Hz` and
    `fmax=1200 Hz` cleanly tracks both low open/stopped notes and sliding *zouyin*
    ornaments via probabilistic YIN (pYIN).
    """
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    rms = librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=hop_length)

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=n_fft,
        hop_length=hop_length,
    )

    return {
        "S": S,
        "S_db": S_db,
        "times": times,
        "freqs": freqs,
        "rms": rms,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "flatness": flatness,
        "zcr": zcr,
        "mfcc": mfcc,
        "f0": f0,
        "voiced_flag": voiced_flag,
        "voiced_prob": voiced_prob,
    }


def summarize_segment(
    features: Dict[str, np.ndarray],
    t_start: float,
    t_end: float,
    label: str,
) -> Dict[str, float | str]:
    """Compute summary statistics over a specific time window (e.g., Fanyin vs. Anyin)."""
    times = features["times"]
    mask = (times >= t_start) & (times <= t_end)
    active = mask & (features["rms"] > np.percentile(features["rms"][mask], 20))

    f0_seg = features["f0"][mask]
    valid_f0 = f0_seg[~np.isnan(f0_seg)]

    return {
        "Segment": label,
        "Window (s)": f"{t_start:.1f}–{t_end:.1f}",
        "Mean Centroid (Hz)": float(np.mean(features["centroid"][active])),
        "Mean Bandwidth (Hz)": float(np.mean(features["bandwidth"][active])),
        "Mean Rolloff 85% (Hz)": float(np.mean(features["rolloff"][active])),
        "Mean Flatness": float(np.mean(features["flatness"][active])),
        "Mean RMS": float(np.mean(features["rms"][active])),
        "Median F0 (Hz)": float(np.median(valid_f0)) if len(valid_f0) > 0 else np.nan,
        "Voiced Ratio (%)": float(100.0 * np.mean(~np.isnan(f0_seg))),
    }
