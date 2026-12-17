"""Objective signal quality and musical/timbral preservation evaluation metrics."""

from __future__ import annotations

from typing import Dict

import librosa
import numpy as np


def compute_snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute global Signal-to-Noise Ratio (dB) against clean reference."""
    min_len = min(len(reference), len(estimate))
    ref = reference[:min_len]
    est = estimate[:min_len]
    noise = est - ref
    p_sig = np.sum(ref ** 2) + 1e-12
    p_err = np.sum(noise ** 2) + 1e-12
    return float(10.0 * np.log10(p_sig / p_err))


def compute_log_spectral_distance(
    reference: np.ndarray,
    estimate: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> float:
    """Compute mean Log-Spectral Distance (LSD, in dB; lower = closer spectral envelope)."""
    min_len = min(len(reference), len(estimate))
    S_ref = np.abs(librosa.stft(reference[:min_len], n_fft=n_fft, hop_length=hop_length)) ** 2
    S_est = np.abs(librosa.stft(estimate[:min_len], n_fft=n_fft, hop_length=hop_length)) ** 2

    log_ref = 10.0 * np.log10(np.maximum(S_ref, 1e-10))
    log_est = 10.0 * np.log10(np.maximum(S_est, 1e-10))
    frame_lsd = np.sqrt(np.mean((log_ref - log_est) ** 2, axis=0))
    return float(np.mean(frame_lsd))


def compute_mfcc_cosine_similarity(
    reference: np.ndarray,
    estimate: np.ndarray,
    sr: int,
    n_mfcc: int = 13,
) -> float:
    """Compute mean frame-wise cosine similarity of MFCCs (excluding C0 energy term).

    Higher similarity (closer to 1.0) indicates stronger timbral fidelity.
    """
    min_len = min(len(reference), len(estimate))
    m_ref = librosa.feature.mfcc(y=reference[:min_len], sr=sr, n_mfcc=n_mfcc)[1:, :]
    m_est = librosa.feature.mfcc(y=estimate[:min_len], sr=sr, n_mfcc=n_mfcc)[1:, :]

    # Focus on frames with meaningful musical energy
    rms = librosa.feature.rms(y=reference[:min_len])[0]
    active = rms > np.percentile(rms, 25)
    m_ref = m_ref[:, active]
    m_est = m_est[:, active]

    dot = np.sum(m_ref * m_est, axis=0)
    norm = (np.linalg.norm(m_ref, axis=0) * np.linalg.norm(m_est, axis=0)) + 1e-12
    return float(np.mean(dot / norm))


def compute_centroid_shift_hz(
    reference: np.ndarray,
    estimate: np.ndarray,
    sr: int,
) -> float:
    """Compute signed shift in mean active Spectral Centroid (est - ref, Hz).

    Negative values reveal high-frequency harmonic dulling caused by aggressive denoising.
    """
    min_len = min(len(reference), len(estimate))
    ref = reference[:min_len]
    est = estimate[:min_len]
    rms = librosa.feature.rms(y=ref)[0]
    active = rms > np.percentile(rms, 25)

    c_ref = librosa.feature.spectral_centroid(y=ref, sr=sr)[0][active]
    c_est = librosa.feature.spectral_centroid(y=est, sr=sr)[0][active]
    return float(np.mean(c_est) - np.mean(c_ref))


def compute_f0_preservation(
    ref_f0: np.ndarray,
    est_f0: np.ndarray,
    tolerance_cents: float = 50.0,
) -> float:
    """Compute percentage of reference voiced frames tracked within ±50 cents (quarter-tone)."""
    min_len = min(len(ref_f0), len(est_f0))
    r = ref_f0[:min_len]
    e = est_f0[:min_len]

    ref_voiced = ~np.isnan(r)
    if np.sum(ref_voiced) == 0:
        return np.nan

    both_voiced = ref_voiced & (~np.isnan(e))
    cents_err = np.full(min_len, np.inf)
    cents_err[both_voiced] = np.abs(1200.0 * np.log2((e[both_voiced] + 1e-12) / (r[both_voiced] + 1e-12)))
    accurate = both_voiced & (cents_err <= tolerance_cents)
    return float(100.0 * np.sum(accurate) / np.sum(ref_voiced))


def evaluate_all(
    clean: np.ndarray,
    noisy: np.ndarray,
    estimate: np.ndarray,
    sr: int,
    clean_f0: np.ndarray,
    est_f0: np.ndarray,
) -> Dict[str, float]:
    """Bundle objective denoising gain and musical/timbral preservation metrics."""
    in_snr = compute_snr_db(clean, noisy)
    out_snr = compute_snr_db(clean, estimate)
    return {
        "Input_SNR_dB": round(in_snr, 2),
        "Output_SNR_dB": round(out_snr, 2),
        "Delta_SNR_dB": round(out_snr - in_snr, 2),
        "LSD_dB": round(compute_log_spectral_distance(clean, estimate), 3),
        "MFCC_Cosine_Sim": round(compute_mfcc_cosine_similarity(clean, estimate, sr), 4),
        "Centroid_Shift_Hz": round(compute_centroid_shift_hz(clean, estimate, sr), 1),
        "F0_Retention_50c_Pct": round(compute_f0_preservation(clean_f0, est_f0), 2),
    }
