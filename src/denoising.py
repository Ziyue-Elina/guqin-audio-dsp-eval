"""Transparent STFT-based classical audio denoising algorithms (NumPy / SciPy).

Implements two foundational single-channel speech/music enhancement baselines:
1. Spectral Subtraction with Over-Subtraction & Spectral Floor (Berouti et al., 1979)
2. Wiener Filtering using Decision-Directed a priori SNR estimation (Ephraim & Malah, 1984)

Both operate directly in the Short-Time Fourier Transform (STFT) domain using a Hann
window with 75% overlap (COLA-compliant), keeping every DSP step transparent and inspectable.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def _estimate_noise_psd(
    mag: np.ndarray,
    noise_frames: int = 20,
    percentile: float = 15.0,
) -> np.ndarray:
    """Estimate per-frequency noise magnitude/PSD from quietest STFT frames.

    Combines the lowest-energy frames (robust when an excerpt has no long leading
    silence) with a conservative lower-percentile magnitude floor.
    """
    frame_energy = np.mean(mag ** 2, axis=0)
    k = max(5, min(noise_frames, mag.shape[1] // 4))
    quiet_idx = np.argsort(frame_energy)[:k]
    quiet_est = np.mean(mag[:, quiet_idx] ** 2, axis=1, keepdims=True)
    pct_est = np.percentile(mag ** 2, percentile, axis=1, keepdims=True)
    return np.minimum(quiet_est, pct_est) + 1e-12


def spectral_subtraction(
    noisy: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    alpha: float = 2.0,
    beta: float = 0.05,
    noise_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Magnitude-power Spectral Subtraction with over-subtraction (`alpha`) and floor (`beta`).

    Gain formulation:
        |S_hat(f, t)|^2 = max(|Y(f, t)|^2 - alpha * N_hat(f)^2, beta * |Y(f, t)|^2)
    Original noisy phase is preserved for ISTFT reconstruction.

    Parameters
    ----------
    alpha : float
        Over-subtraction factor (>= 1.0). Higher values remove more noise but increase
        harmonic attenuation and musical-noise artifacts on delicate plucked strings.
    beta : float
        Spectral floor factor (0 < beta << 1) preventing zeroing artifacts.
    noise_ref : np.ndarray, optional
        Known noise-only reference segment for calibrated oracle noise PSD estimation.
        If None, noise PSD is estimated blindly from low-energy frames.
    """
    noverlap = n_fft - hop_length
    _, _, Zxx = signal.stft(
        noisy, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap
    )
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)
    power = mag ** 2

    if noise_ref is not None:
        _, _, Z_noise = signal.stft(
            noise_ref, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap
        )
        noise_psd = np.mean(np.abs(Z_noise) ** 2, axis=1, keepdims=True) + 1e-12
    else:
        noise_psd = _estimate_noise_psd(mag)

    # Power spectral subtraction with spectral flooring
    clean_power = np.maximum(power - alpha * noise_psd, beta * power)
    clean_mag = np.sqrt(clean_power)

    # Mild temporal smoothing across adjacent frames to suppress isolated musical-noise peaks
    clean_mag = signal.medfilt(clean_mag, kernel_size=(1, 3))

    Z_est = clean_mag * np.exp(1j * phase)
    _, y_est = signal.istft(
        Z_est, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap
    )
    return _match_length(y_est, len(noisy))


def wiener_filter(
    noisy: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    dd_alpha: float = 0.96,
    gain_floor: float = 0.08,
    noise_ref: np.ndarray | None = None,
) -> np.ndarray:
    """STFT Wiener Filter with Decision-Directed a priori SNR estimation.

    Wiener gain per time-frequency bin:
        G(f, t) = xi(f, t) / (1 + xi(f, t))
    where `xi(f, t)` is the decision-directed a priori SNR smoothly blending the
    previous frame's enhanced estimate (`dd_alpha`) with the current a posteriori SNR.
    """
    noverlap = n_fft - hop_length
    _, _, Zxx = signal.stft(
        noisy, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap
    )
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)
    power = mag ** 2

    if noise_ref is not None:
        _, _, Z_noise = signal.stft(
            noise_ref, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap
        )
        noise_psd = np.mean(np.abs(Z_noise) ** 2, axis=1, keepdims=True) + 1e-12
    else:
        noise_psd = _estimate_noise_psd(mag)

    n_bins, n_frames = power.shape
    gain = np.zeros_like(power)
    prev_clean_power = np.maximum(power[:, 0:1] - noise_psd, 0.0)

    for t in range(n_frames):
        gamma_t = power[:, t : t + 1] / noise_psd  # a posteriori SNR
        xi_inst = np.maximum(gamma_t - 1.0, 0.0)
        xi_dd = dd_alpha * (prev_clean_power / noise_psd) + (1.0 - dd_alpha) * xi_inst
        g_t = xi_dd / (1.0 + xi_dd)
        g_t = np.clip(g_t, gain_floor, 1.0)
        gain[:, t : t + 1] = g_t
        prev_clean_power = (g_t ** 2) * power[:, t : t + 1]

    Z_est = (gain * mag) * np.exp(1j * phase)
    _, y_est = signal.istft(
        Z_est, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap
    )
    return _match_length(y_est, len(noisy))


def _match_length(x: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or zero-pad reconstructed ISTFT signal to exact input length."""
    if len(x) >= target_len:
        return x[:target_len]
    return np.pad(x, (0, target_len - len(x)), mode="constant")
