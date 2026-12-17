"""Interactive Streamlit + Plotly Dashboard for Guqin Audio DSP & Denoising Evaluation.

Launch locally:
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import soundfile as sf
import streamlit as st

from src.audio_io import add_controlled_noise, load_audio
from src.denoising import spectral_subtraction, wiener_filter
from src.features import extract_features
from src.metrics import evaluate_all

ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIO = ROOT / "data" / "guqin_excerpt.wav"
BENCHMARK_CSV = ROOT / "results" / "benchmark_metrics.csv"
SEGMENT_CSV = ROOT / "results" / "segment_comparison.csv"
SR = 22050
N_FFT = 2048
HOP = 512

st.set_page_config(
    page_title="Guqin Audio DSP & Denoising Evaluator",
    page_icon="🎵",
    layout="wide",
)


def to_wav_bytes(y: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def load_default_audio(path_str: str) -> tuple[np.ndarray, int]:
    return load_audio(path_str, sr=SR)


@st.cache_data(show_spinner=False)
def cached_extract_features(y: np.ndarray, sr: int) -> dict:
    return extract_features(y, sr, n_fft=N_FFT, hop_length=HOP)


def plot_interactive_spectrogram(
    y: np.ndarray, sr: int, title: str, f0: np.ndarray | None = None
) -> go.Figure:
    S_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=HOP)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    # Cap display at 6000 Hz for clear musical detail and smooth browser rendering
    freq_mask = freqs <= 6000
    fig = go.Figure(
        data=go.Heatmap(
            x=times,
            y=freqs[freq_mask],
            z=S_db[freq_mask, :],
            colorscale="Magma",
            zmin=-75,
            zmax=0,
            colorbar=dict(title="dB"),
        )
    )
    if f0 is not None:
        fig.add_trace(
            go.Scatter(
                x=times,
                y=f0,
                mode="lines",
                name="pYIN F0",
                line=dict(color="#00f5d4", width=2),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        yaxis_type="log",
        yaxis_range=[np.log10(45), np.log10(6000)],
        height=360,
        margin=dict(l=50, r=20, t=45, b=40),
    )
    return fig


def main() -> None:
    st.title("Guqin Audio DSP: Spectral Feature Extraction & Denoising Evaluation")
    st.caption(
        "Interactive Sound & Music Computing tool comparing transparent STFT Spectral Subtraction "
        "and Decision-Directed Wiener Filtering on solo Guqin recordings (harmonics *Fanyin* & "
        "stopped/sliding *Anyin*)."
    )

    # Sidebar controls
    st.sidebar.header("1. Audio Input")
    uploaded = st.sidebar.file_uploader("Upload custom audio (.wav / .mp3 / .flac)", type=["wav", "mp3", "flac", "ogg"])
    if uploaded is not None:
        y_full, sr = librosa.load(uploaded, sr=SR, mono=True)
        peak = np.max(np.abs(y_full))
        if peak > 0:
            y_full = 0.95 * (y_full / peak)
        audio_label = uploaded.name
    else:
        y_full, sr = load_default_audio(str(DEFAULT_AUDIO))
        audio_label = "Solo Guqin Excerpt (Built-in Reference)"

    dur = len(y_full) / sr
    st.sidebar.markdown(f"**Loaded:** `{audio_label}` ({dur:.1f} s @ {sr} Hz)")
    win = st.sidebar.slider(
        "Analysis window (seconds)",
        min_value=0.0,
        max_value=float(round(dur, 1)),
        value=(24.0, min(42.0, float(round(dur, 1)))) if dur >= 42.0 else (0.0, float(round(dur, 1))),
        step=0.5,
    )
    y_clean = y_full[int(win[0] * sr) : int(win[1] * sr)]

    st.sidebar.header("2. Controlled Noise Injection")
    noise_type = st.sidebar.selectbox(
        "Noise profile",
        options=["pink_hum", "white"],
        format_func=lambda x: "Pink Ambient + 50 Hz Mains Hum" if x == "pink_hum" else "Broadband White Noise (AWGN)",
    )
    snr_db = st.sidebar.slider("Input SNR (dB)", min_value=0, max_value=20, value=5, step=1)

    st.sidebar.header("3. DSP Algorithm Parameters")
    alpha = st.sidebar.slider("Spectral Subtraction α (over-subtraction)", 1.0, 4.0, 2.5, 0.25)
    beta = st.sidebar.slider("Spectral Floor β", 0.01, 0.20, 0.04, 0.01)
    dd_alpha = st.sidebar.slider("Wiener Decision-Directed Smoothing", 0.80, 0.99, 0.96, 0.01)

    tab1, tab2, tab3 = st.tabs(
        ["Interactive Denoising Lab", "Acoustic & MIR Feature Explorer", "Full Benchmark Results"]
    )

    # Compute noisy & denoised signals for selected window
    noisy, _ = add_controlled_noise(y_clean, sr, snr_db=snr_db, noise_type=noise_type, seed=42)
    est_ss = spectral_subtraction(noisy, sr, n_fft=N_FFT, hop_length=HOP, alpha=alpha, beta=beta)
    est_wiener = wiener_filter(noisy, sr, n_fft=N_FFT, hop_length=HOP, dd_alpha=dd_alpha, gain_floor=0.08)

    with st.spinner("Computing MIR features and pYIN F0 contours..."):
        clean_feat = cached_extract_features(y_clean, sr)
        clean_f0 = clean_feat["f0"]
        noisy_f0, _, _ = librosa.pyin(noisy, fmin=55.0, fmax=1200.0, sr=sr, frame_length=N_FFT, hop_length=HOP)
        ss_f0, _, _ = librosa.pyin(est_ss, fmin=55.0, fmax=1200.0, sr=sr, frame_length=N_FFT, hop_length=HOP)
        wiener_f0, _, _ = librosa.pyin(est_wiener, fmin=55.0, fmax=1200.0, sr=sr, frame_length=N_FFT, hop_length=HOP)

    m_noisy = evaluate_all(y_clean, noisy, noisy, sr, clean_f0, noisy_f0)
    m_ss = evaluate_all(y_clean, noisy, est_ss, sr, clean_f0, ss_f0)
    m_wiener = evaluate_all(y_clean, noisy, est_wiener, sr, clean_f0, wiener_f0)

    # ---------------- TAB 1: Interactive Denoising Lab ----------------
    with tab1:
        st.subheader("A/B Listening Comparison")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("**Clean Reference**")
            st.audio(to_wav_bytes(y_clean, sr), format="audio/wav")
        with c2:
            st.markdown(f"**Noisy Input ({snr_db} dB)**")
            st.audio(to_wav_bytes(noisy, sr), format="audio/wav")
        with c3:
            st.markdown(f"**Spectral Subtraction (α={alpha})**")
            st.audio(to_wav_bytes(est_ss, sr), format="audio/wav")
        with c4:
            st.markdown("**Wiener Filter (DD)**")
            st.audio(to_wav_bytes(est_wiener, sr), format="audio/wav")

        st.subheader("Quantitative Evaluation (Objective Gain vs. Timbre & Pitch Preservation)")
        eval_df = pd.DataFrame(
            [
                {"Method": "Noisy (Unprocessed)", **m_noisy},
                {"Method": f"Spectral Subtraction (α={alpha})", **m_ss},
                {"Method": "Wiener Filter (DD)", **m_wiener},
            ]
        )
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(
                plot_interactive_spectrogram(y_clean, sr, "Clean Reference Spectrogram + pYIN F0", clean_f0),
                use_container_width=True,
            )
            st.plotly_chart(
                plot_interactive_spectrogram(est_ss, sr, f"Spectral Subtraction (α={alpha}) + F0", ss_f0),
                use_container_width=True,
            )
        with col_r:
            st.plotly_chart(
                plot_interactive_spectrogram(noisy, sr, f"Noisy Input ({snr_db} dB) + F0", noisy_f0),
                use_container_width=True,
            )
            st.plotly_chart(
                plot_interactive_spectrogram(est_wiener, sr, "Wiener Filter (Decision-Directed) + F0", wiener_f0),
                use_container_width=True,
            )

    # ---------------- TAB 2: Acoustic & MIR Feature Explorer ----------------
    with tab2:
        st.subheader("Spectral & Dynamic Descriptors of Selected Excerpt")
        times = clean_feat["times"]
        fig_feat = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("pYIN Fundamental Frequency F0 (Hz)", "Spectral Centroid & Bandwidth (Hz)", "RMS Energy & Spectral Flatness"),
            vertical_spacing=0.09,
        )
        fig_feat.add_trace(
            go.Scatter(x=times, y=clean_feat["f0"], name="F0 (Hz)", line=dict(color="#1d3557", width=2)),
            row=1, col=1,
        )
        fig_feat.add_trace(
            go.Scatter(x=times, y=clean_feat["centroid"], name="Spectral Centroid", line=dict(color="#e76f51")),
            row=2, col=1,
        )
        fig_feat.add_trace(
            go.Scatter(x=times, y=clean_feat["bandwidth"], name="Spectral Bandwidth", line=dict(color="#2a9d8f")),
            row=2, col=1,
        )
        fig_feat.add_trace(
            go.Scatter(x=times, y=clean_feat["rms"], name="RMS Energy", line=dict(color="#264653")),
            row=3, col=1,
        )
        fig_feat.add_trace(
            go.Scatter(x=times, y=clean_feat["flatness"], name="Spectral Flatness", line=dict(color="#f4a261")),
            row=3, col=1,
        )
        fig_feat.update_layout(height=680, xaxis3_title="Excerpt Time (s)")
        st.plotly_chart(fig_feat, use_container_width=True)

        if SEGMENT_CSV.exists():
            st.subheader("Playing-Technique Contrast: Fanyin (Harmonics) vs. Anyin (Stopped/Sliding)")
            st.dataframe(pd.read_csv(SEGMENT_CSV), use_container_width=True, hide_index=True)

    # ---------------- TAB 3: Full Benchmark Results ----------------
    with tab3:
        if BENCHMARK_CSV.exists():
            bench = pd.read_csv(BENCHMARK_CSV)
            ntype_view = st.radio(
                "Filter noise condition:",
                options=["pink_hum", "white"],
                horizontal=True,
                format_func=lambda x: "Pink Ambient + 50 Hz Hum" if x == "pink_hum" else "White Noise (AWGN)",
            )
            sub = bench[bench["Noise_Type"] == ntype_view]
            st.dataframe(sub, use_container_width=True, hide_index=True)

            fig_tr = make_subplots(
                rows=1, cols=2, subplot_titles=("ΔSNR Gain (dB) vs. Input SNR", "MFCC Timbral Similarity vs. Input SNR")
            )
            for method, grp in sub.groupby("Method"):
                grp = grp.sort_values("Target_SNR_dB")
                if method != "Noisy (Unprocessed)":
                    fig_tr.add_trace(
                        go.Scatter(x=grp["Target_SNR_dB"], y=grp["Delta_SNR_dB"], mode="lines+markers", name=method),
                        row=1, col=1,
                    )
                fig_tr.add_trace(
                    go.Scatter(x=grp["Target_SNR_dB"], y=grp["MFCC_Cosine_Sim"], mode="lines+markers", name=method, showlegend=False),
                    row=1, col=2,
                )
            fig_tr.update_layout(height=400, xaxis_title="Input SNR (dB)", xaxis2_title="Input SNR (dB)")
            st.plotly_chart(fig_tr, use_container_width=True)
        else:
            st.info("Run `python run_experiments.py` first to populate full multi-SNR benchmark tables.")


if __name__ == "__main__":
    main()
