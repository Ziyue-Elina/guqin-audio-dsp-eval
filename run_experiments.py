"""End-to-end reproducible experiment suite for Guqin DSP feature & denoising analysis.

Generates:
- results/segment_comparison.csv       (Fanyin harmonics vs. Anyin stopped/sliding acoustics)
- results/benchmark_metrics.csv        (SNR, LSD, MFCC similarity, Centroid shift, F0 retention)
- results/audio_demos/*.wav            (Audible A/B comparison clips at 5 dB Pink+50Hz Hum)
- figures/01_fanyin_vs_anyin_analysis.png
- figures/02_spectrogram_denoising_comparison.png
- figures/03_snr_timbre_tradeoff.png
- figures/04_f0_pitch_tracking_robustness.png
"""

from __future__ import annotations

from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audio_io import add_controlled_noise, load_audio, save_audio
from src.denoising import spectral_subtraction, wiener_filter
from src.features import extract_features, summarize_segment
from src.metrics import evaluate_all

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "guqin_excerpt.wav"
RESULTS_DIR = ROOT / "results"
DEMO_DIR = RESULTS_DIR / "audio_demos"
FIG_DIR = ROOT / "figures"

SR = 22050
N_FFT = 2048
HOP = 512

# Clean publication matplotlib styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
    }
)


def plot_fanyin_vs_anyin(y: np.ndarray, sr: int, feat: dict, out_path: Path) -> None:
    """Figure 1: Acoustic & MIR contrast between low-register opening and Anyin/Zouyin melodic phrase."""
    fig, axes = plt.subplots(
        3, 1, figsize=(11.8, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.85, 1.15]}
    )
    t_wave = np.arange(len(y)) / sr
    times = feat["times"]

    # Panel 1: Waveform + shaded musical sections
    axes[0].plot(t_wave, y, color="#1f4e79", linewidth=0.55, alpha=0.9)
    axes[0].axvspan(0.5, 23.0, color="#2a9d8f", alpha=0.11, label="Phrase A: Open/Harmonic Opening (0.5–23.0 s)")
    axes[0].axvspan(25.0, 49.0, color="#e76f51", alpha=0.11, label="Phrase B: Stopped & Sliding Melody / Anyin (25.0–49.0 s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, t_wave[-1])
    axes[0].set_title("Solo Guqin Excerpt — Waveform, Log-Power Spectrogram & F0 / Timbral Contour")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.8)

    # Panel 2: Log-Power Spectrogram + pYIN F0 overlay
    img = librosa.display.specshow(
        feat["S_db"],
        sr=sr,
        hop_length=HOP,
        x_axis="time",
        y_axis="log",
        ax=axes[1],
        cmap="magma",
        vmin=-75,
        vmax=0,
    )
    axes[1].plot(times, feat["f0"], color="#00f5d4", linewidth=1.45, label="pYIN F0 Contour")
    axes[1].set_ylim(50, 6000)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Frequency (Hz, log)")
    axes[1].legend(loc="upper right", frameon=True, facecolor="black", edgecolor="none", labelcolor="white", fontsize=8.8)

    # Panel 3: Spectral Centroid & RMS Dynamics
    ax_rms = axes[2].twinx()
    ax_rms.spines["top"].set_visible(False)
    l1 = axes[2].plot(times, feat["centroid"], color="#e76f51", linewidth=1.2, label="Spectral Centroid (Hz)")
    l2 = ax_rms.plot(times, feat["rms"], color="#264653", linewidth=1.0, alpha=0.75, label="RMS Energy")
    axes[2].axvline(24.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[2].set_ylabel("Spectral Centroid (Hz)", color="#e76f51")
    ax_rms.set_ylabel("RMS Energy", color="#264653")
    axes[2].set_xlabel("Time (s)")
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    axes[2].legend(lines, labels, loc="upper right", frameon=True, framealpha=0.92, fontsize=8.8)

    # Align all 3 panels vertically and place colorbar in dedicated margin
    fig.subplots_adjust(left=0.08, right=0.87, top=0.94, bottom=0.07, hspace=0.14)
    pos1 = axes[1].get_position()
    cbar_ax = fig.add_axes([0.92, pos1.y0, 0.015, pos1.height])
    fig.colorbar(img, cax=cbar_ax, format="%+2.0f dB").set_label("Power (dB)")
    fig.savefig(out_path)
    plt.close(fig)


def plot_spectrogram_comparison(
    signals: dict[str, np.ndarray], sr: int, out_path: Path, t_start: float = 24.5, t_end: float = 42.5
) -> None:
    """Figure 2: Side-by-side spectrogram comparison on the expressive Anyin sliding phrase."""
    s0, s1 = int(t_start * sr), int(t_end * sr)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.8), sharex=True, sharey=True)
    axes = axes.ravel()

    titles = [
        ("clean", "Clean Reference (Solo Guqin Anyin Phrase)"),
        ("noisy", "Noisy Input (5 dB SNR, Pink Ambient + 50 Hz Hum)"),
        ("specsub_agg", "Aggressive Spectral Subtraction (α = 3.0)"),
        ("wiener", "Decision-Directed Wiener Filter"),
    ]

    for idx, (ax, (key, title)) in enumerate(zip(axes, titles)):
        seg = signals[key][s0:s1]
        S_db = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
        img = librosa.display.specshow(
            S_db, sr=sr, hop_length=HOP, x_axis="time", y_axis="log", ax=ax, cmap="magma", vmin=-75, vmax=0
        )
        ax.set_ylim(45, 7000)
        ax.set_title(title)
        ax.set_xlabel("Excerpt Time (s)" if idx >= 2 else "")
        ax.set_ylabel("Frequency (Hz, log)" if idx % 2 == 0 else "")

    fig.subplots_adjust(left=0.08, right=0.90, top=0.93, bottom=0.09, hspace=0.24, wspace=0.08)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.016, 0.76])
    fig.colorbar(img, cax=cbar_ax, format="%+2.0f dB").set_label("Power (dB)")
    fig.savefig(out_path)
    plt.close(fig)


def plot_snr_timbre_tradeoff(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: Quantitative SNR gain vs. timbral fidelity across noise levels (Pink + 50 Hz Hum)."""
    sub = df[df["Noise_Type"] == "pink_hum"].copy()
    methods = [
        ("Noisy (Unprocessed)", "#8d99ae", "--", "o"),
        ("SpecSub (Mild, α=1.5)", "#2a9d8f", "-", "s"),
        ("SpecSub (Aggressive, α=3.0)", "#e76f51", "-", "^"),
        ("Wiener Filter (DD)", "#1d3557", "-", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    metrics_cfg = [
        ("Delta_SNR_dB", "SNR Improvement ΔSNR (dB)  [↑ higher better]", axes[0, 0], True),
        ("LSD_dB", "Log-Spectral Distance (dB)  [↓ lower better]", axes[0, 1], False),
        ("MFCC_Cosine_Sim", "MFCC Timbral Cosine Similarity  [↑ higher better]", axes[1, 0], False),
        ("Centroid_Shift_Hz", "Spectral Centroid Shift vs. Clean (Hz)  [→ 0 ideal]", axes[1, 1], False),
    ]

    for col, title, ax, skip_noisy in metrics_cfg:
        for name, color, ls, marker in methods:
            if skip_noisy and name == "Noisy (Unprocessed)":
                continue
            m_df = sub[sub["Method"] == name].sort_values("Target_SNR_dB")
            ax.plot(
                m_df["Target_SNR_dB"],
                m_df[col],
                label=name,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=2.0,
                markersize=6,
            )
        if col == "Centroid_Shift_Hz":
            ax.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Input SNR (dB)")
        ax.set_xticks([0, 5, 10, 15])
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Objective Denoising Gain vs. Musical Timbre Preservation (Pink Ambient + 50 Hz Hum)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.98])
    fig.savefig(out_path)
    plt.close(fig)


def plot_f0_robustness(
    df: pd.DataFrame,
    times: np.ndarray,
    f0_dict: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Figure 4: Guqin sliding-pitch (Zouyin) F0 contour overlay & cross-SNR pitch retention."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Zoomed F0 glide tracking (25–42 s at 5 dB Pink+50Hz)
    mask = (times >= 25.0) & (times <= 42.0)
    t_sub = times[mask]
    axes[0].plot(t_sub, f0_dict["clean"][mask], color="#111111", linewidth=2.6, label="Clean Reference F0")
    axes[0].plot(t_sub, f0_dict["noisy"][mask], color="#adb5bd", linewidth=1.2, linestyle=":", label="Noisy (5 dB)")
    axes[0].plot(t_sub, f0_dict["specsub_agg"][mask], color="#e76f51", linewidth=1.4, alpha=0.85, label="SpecSub (α=3.0)")
    axes[0].plot(t_sub, f0_dict["wiener"][mask], color="#1d3557", linewidth=1.6, alpha=0.9, label="Wiener Filter (DD)")
    axes[0].set_title("Pitch Glide (Zouyin) F0 Tracking at 5 dB Pink + 50 Hz Hum")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Fundamental Frequency F0 (Hz)")
    axes[0].set_ylim(55, 290)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True, framealpha=0.92)

    # Right: F0 retention across SNR levels (both noise types averaged or Pink+Hum)
    sub = df[df["Noise_Type"] == "pink_hum"]
    styles = [
        ("Noisy (Unprocessed)", "#8d99ae", "--", "o"),
        ("SpecSub (Mild, α=1.5)", "#2a9d8f", "-", "s"),
        ("SpecSub (Aggressive, α=3.0)", "#e76f51", "-", "^"),
        ("Wiener Filter (DD)", "#1d3557", "-", "D"),
    ]
    for name, color, ls, marker in styles:
        m_df = sub[sub["Method"] == name].sort_values("Target_SNR_dB")
        axes[1].plot(
            m_df["Target_SNR_dB"],
            m_df["F0_Retention_50c_Pct"],
            label=name,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.0,
            markersize=6,
        )
    axes[1].set_title("Voiced F0 Accuracy Within ±50 Cents vs. Input SNR")
    axes[1].set_xlabel("Input SNR (dB)")
    axes[1].set_ylabel("F0 Retention Accuracy (%)")
    axes[1].set_xticks([0, 5, 10, 15])
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading clean Guqin excerpt: {DATA_FILE}")
    clean, sr = load_audio(DATA_FILE, sr=SR)
    print(f"Loaded {len(clean) / sr:.2f} s at {sr} Hz.")

    # 1. Extract reference acoustic & MIR features
    print("Extracting clean reference MIR features (STFT, pYIN F0, MFCC, spectral descriptors)...")
    clean_feat = extract_features(clean, sr, n_fft=N_FFT, hop_length=HOP)
    clean_f0 = clean_feat["f0"]

    seg_rows = [
        summarize_segment(clean_feat, 0.5, 23.0, "Phrase A: Open/Harmonic Opening"),
        summarize_segment(clean_feat, 25.0, 49.0, "Phrase B: Stopped & Sliding Melody (Anyin)"),
    ]
    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv(RESULTS_DIR / "segment_comparison.csv", index=False)
    print("\n--- Playing Technique Acoustic Comparison ---")
    print(seg_df.to_string(index=False))

    plot_fanyin_vs_anyin(clean, sr, clean_feat, FIG_DIR / "01_fanyin_vs_anyin_analysis.png")

    # 2. Controlled denoising benchmark across noise profiles & SNR levels
    snr_levels = [0, 5, 10, 15]
    noise_types = ["white", "pink_hum"]
    records = []

    demo_signals: dict[str, np.ndarray] = {}
    demo_f0s: dict[str, np.ndarray] = {"clean": clean_f0}

    for ntype in noise_types:
        for snr_db in snr_levels:
            print(f"Running benchmark: noise={ntype}, SNR={snr_db} dB ...")
            noisy, _ = add_controlled_noise(clean, sr, snr_db=snr_db, noise_type=ntype, seed=42)

            ss_mild = spectral_subtraction(noisy, sr, n_fft=N_FFT, hop_length=HOP, alpha=1.5, beta=0.08)
            ss_agg = spectral_subtraction(noisy, sr, n_fft=N_FFT, hop_length=HOP, alpha=3.0, beta=0.02)
            wiener = wiener_filter(noisy, sr, n_fft=N_FFT, hop_length=HOP, dd_alpha=0.96, gain_floor=0.08)

            candidates = [
                ("Noisy (Unprocessed)", noisy),
                ("SpecSub (Mild, α=1.5)", ss_mild),
                ("SpecSub (Aggressive, α=3.0)", ss_agg),
                ("Wiener Filter (DD)", wiener),
            ]

            for method_name, est in candidates:
                est_f0, _, _ = librosa.pyin(est, fmin=55.0, fmax=1200.0, sr=sr, frame_length=N_FFT, hop_length=HOP)
                metrics = evaluate_all(clean, noisy, est, sr, clean_f0, est_f0)
                records.append({"Noise_Type": ntype, "Target_SNR_dB": snr_db, "Method": method_name, **metrics})

                if ntype == "pink_hum" and snr_db == 5:
                    key_map = {
                        "Noisy (Unprocessed)": "noisy",
                        "SpecSub (Mild, α=1.5)": "specsub_mild",
                        "SpecSub (Aggressive, α=3.0)": "specsub_agg",
                        "Wiener Filter (DD)": "wiener",
                    }
                    k = key_map[method_name]
                    demo_signals[k] = est
                    demo_f0s[k] = est_f0

    demo_signals["clean"] = clean

    df = pd.DataFrame(records)
    df.to_csv(RESULTS_DIR / "benchmark_metrics.csv", index=False)
    print("\n--- Denoising Benchmark (Pink Ambient + 50 Hz Hum) ---")
    print(df[df["Noise_Type"] == "pink_hum"].to_string(index=False))

    # 3. Export audible 15-second demo WAVs (25–40 s expressive sliding phrase)
    s0, s1 = int(25.0 * sr), int(40.0 * sr)
    save_audio(DEMO_DIR / "clean_demo.wav", clean[s0:s1], sr)
    save_audio(DEMO_DIR / "noisy_5dB_pink_hum.wav", demo_signals["noisy"][s0:s1], sr)
    save_audio(DEMO_DIR / "specsub_mild_5dB.wav", demo_signals["specsub_mild"][s0:s1], sr)
    save_audio(DEMO_DIR / "specsub_agg_5dB.wav", demo_signals["specsub_agg"][s0:s1], sr)
    save_audio(DEMO_DIR / "wiener_5dB.wav", demo_signals["wiener"][s0:s1], sr)

    # 4. Generate publication figures
    plot_spectrogram_comparison(demo_signals, sr, FIG_DIR / "02_spectrogram_denoising_comparison.png")
    plot_snr_timbre_tradeoff(df, FIG_DIR / "03_snr_timbre_tradeoff.png")
    plot_f0_robustness(df, clean_feat["times"], demo_f0s, FIG_DIR / "04_f0_pitch_tracking_robustness.png")
    print("\nAll CSVs, WAV demos, and figures generated successfully!")


if __name__ == "__main__":
    main()
