# Guqin Audio DSP: Spectral Feature Extraction & Denoising Trade-off Evaluation

![Python](https://img.shields.io/badge/Python-3.12-2563EB?style=for-the-badge&logo=python&logoColor=white&labelColor=1E293B)
![DSP](https://img.shields.io/badge/DSP-STFT%20%7C%20Wiener%20%7C%20Spectral%20Subtraction-7C3AED?style=for-the-badge&labelColor=1E293B)
![MIR](https://img.shields.io/badge/MIR-librosa%20%7C%20pYIN%20F0%20%7C%20MFCC-0D9488?style=for-the-badge&labelColor=1E293B)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-F43F5E?style=for-the-badge&labelColor=1E293B)

Acoustic recordings of traditional Chinese plucked-string instruments such as the **Guqin** (seven-string zither) combine low-register fundamentals (~65–90 Hz), delicate decaying upper partials, and continuous pitch glides (*zouyin*). While standard single-channel denoising benchmarks optimize waveform-level Signal-to-Noise Ratio (SNR), they rarely measure how enhancement affects **musical timbre** and downstream **Music Information Retrieval (MIR)** pitch tracking.

This repository provides a reproducible Python DSP evaluation toolkit built around an original solo Guqin recording. It implements two transparent Short-Time Fourier Transform (STFT) enhancement baselines in pure **NumPy / SciPy**—**Over-Subtraction Spectral Subtraction** and a **Decision-Directed Wiener Filter**—and quantifies the trade-off between objective noise suppression ($\Delta\text{SNR}$, Log-Spectral Distance) and musical fidelity (MFCC timbral similarity, spectral centroid shift, and `pYIN` F0 pitch-tracking accuracy within ±50 cents) across controlled noise profiles.

---

## Key Empirical Findings

1. **Large MIR Pitch-Tracking Recovery Under Severe Noise (0–10 dB):** Under realistic indoor interference (`0 dB` 1/f pink ambient noise + 50 Hz European mains hum), unprocessed `pYIN` F0 accuracy collapses to **33.97%**. Decision-Directed Wiener Filtering restores F0 accuracy to **69.41% (+35.44 pp)** while delivering **+2.69 dB $\Delta\text{SNR}$** and reducing Log-Spectral Distance (LSD) from **39.53 dB to 34.68 dB**.
2. **Objective vs. Musical Crossover at Moderate/High SNR (15 dB):** At **15 dB SNR**, unprocessed audio already reaches **97.57%** F0 accuracy (`pink_hum`) and **98.28%** (`white`). Applying blind single-channel denoising still yields positive $\Delta\text{SNR}$ (+0.37 to +2.05 dB) and lower LSD, **yet consistently degrades F0 retention (down to 92.59%) and MFCC timbral cosine similarity**—demonstrating how blind stationary noise-floor estimation erodes quiet plucked-string decay tails and subtle harmonics.
3. **Wiener Filtering vs. Aggressive Spectral Subtraction:** Across every SNR level, Decision-Directed Wiener Filtering achieves the strongest SNR gain and lowest spectral envelope distortion (LSD) with smoother time-frequency attenuation than hard spectral subtraction ($\alpha = 3.0$).

---

## Acoustic & MIR Analysis (Solo Guqin Reference)

The benchmark excerpt (`data/guqin_excerpt.wav`, 50 s, 22.05 kHz mono) captures two contrasting acoustic regimes from an original solo Guqin performance:
- **Phrase A (0.5–23.0 s):** Low-register open & harmonic opening (`Median F0 = 79.6 Hz`, `Mean Spectral Centroid = 690.1 Hz`, `Voiced Ratio = 74.7%`).
- **Phrase B (25.0–49.0 s):** Mid-register stopped & sliding melody (*Anyin / Zouyin*, `Median F0 = 173.6 Hz`, `Mean Spectral Centroid = 701.1 Hz`, `Voiced Ratio = 81.0%`), exhibiting continuous pitch inflections tracked via `pYIN` (`fmin = 55 Hz, fmax = 1200 Hz`).

![Solo Guqin Acoustic and MIR Feature Analysis](figures/01_fanyin_vs_anyin_analysis.png)

---

## Denoising Evaluation Results

### 1. Visual Spectrogram Comparison (5 dB Pink Ambient + 50 Hz Hum)

![Spectrogram Denoising Comparison](figures/02_spectrogram_denoising_comparison.png)

### 2. Quantitative Benchmark Table (Pink Ambient + 50 Hz Mains Hum)

| Input SNR | Method | Output SNR (dB) | $\Delta$SNR (dB) ↑ | LSD (dB) ↓ | MFCC Cosine Sim ↑ | Centroid Shift (Hz) | F0 Accuracy ±50¢ (%) ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0 dB** | Noisy (Unprocessed) | 0.00 | 0.00 | 39.53 | 0.9181 | +2113.8 | 33.97 |
| **0 dB** | SpecSub (Mild, $\alpha=1.5$) | 1.46 | +1.46 | 37.46 | 0.9226 | +2038.4 | 48.13 |
| **0 dB** | SpecSub (Aggressive, $\alpha=3.0$) | 2.45 | +2.45 | 35.32 | 0.9225 | +1948.0 | 69.24 |
| **0 dB** | **Wiener Filter (DD)** | **2.69** | **+2.69** | **34.68** | **0.9240** | **+1894.7** | **69.41** |
| **5 dB** | Noisy (Unprocessed) | 5.00 | 0.00 | 35.03 | 0.9445 | +1711.6 | 72.79 |
| **5 dB** | SpecSub (Mild, $\alpha=1.5$) | 6.37 | +1.37 | 33.02 | **0.9465** | +1603.1 | 80.68 |
| **5 dB** | SpecSub (Aggressive, $\alpha=3.0$) | 7.24 | +2.24 | 30.97 | 0.9446 | +1480.8 | **86.37** |
| **5 dB** | **Wiener Filter (DD)** | **7.49** | **+2.49** | **30.36** | 0.9447 | **+1416.8** | 84.88 |
| **10 dB** | Noisy (Unprocessed) | 10.00 | 0.00 | 30.62 | 0.9639 | +1258.3 | 86.90 |
| **10 dB** | SpecSub (Mild, $\alpha=1.5$) | 11.10 | +1.10 | 28.68 | **0.9646** | +1141.1 | 91.40 |
| **10 dB** | SpecSub (Aggressive, $\alpha=3.0$) | 11.70 | +1.70 | 26.75 | 0.9625 | +1016.9 | 91.70 |
| **10 dB** | **Wiener Filter (DD)** | **12.05** | **+2.05** | **26.18** | 0.9621 | **+956.2** | **91.82** |
| **15 dB** | Noisy (Unprocessed) | 15.00 | 0.00 | 26.33 | **0.9772** | +838.5 | **97.57** |
| **15 dB** | SpecSub (Mild, $\alpha=1.5$) | 15.37 | +0.37 | 24.48 | **0.9772** | +735.4 | 94.72 |
| **15 dB** | SpecSub (Aggressive, $\alpha=3.0$) | 15.47 | +0.47 | 22.70 | 0.9753 | +632.3 | 94.13 |
| **15 dB** | **Wiener Filter (DD)** | **16.13** | **+1.13** | **22.18** | 0.9748 | **+585.5** | 92.59 |

*(Full results across both `pink_hum` and broadband `white` Gaussian noise are exported in [`results/benchmark_metrics.csv`](results/benchmark_metrics.csv). Audible 15 s A/B comparison clips at 5 dB are saved under [`results/audio_demos/`](results/audio_demos/).)*

### 3. Objective Gain vs. Timbral Fidelity & Pitch-Glide Tracking

![Objective Denoising Gain vs Musical Timbre Preservation](figures/03_snr_timbre_tradeoff.png)

![F0 Pitch Glide Tracking Robustness](figures/04_f0_pitch_tracking_robustness.png)

---

## Methodology

All signal processing operates in the STFT domain (`n_fft = 2048`, `hop_length = 512`, Hann window, 75% COLA-compliant overlap, `sr = 22050 Hz` → `10.77 Hz/bin` frequency resolution suitable for separating low Guqin fundamentals from 50 Hz mains hum):

1. **Blind Stationary Noise PSD Estimation (`src/denoising.py`):** Combines the mean power of the lowest-energy STFT frames with a per-frequency 15th-percentile floor to avoid requiring manually segmented silence.
2. **Spectral Subtraction with Over-Subtraction & Floor (Berouti et al., 1979):**
   $$|\hat{S}(f,t)|^2 = \max\!\left(|Y(f,t)|^2 - \alpha \hat{N}(f)^2,\; \beta |Y(f,t)|^2\right)$$
   followed by lightweight 3-frame temporal median smoothing to suppress isolated musical-noise peaks while preserving noisy phase for ISTFT reconstruction.
3. **Decision-Directed Wiener Filtering (Ephraim & Malah, 1984):**
   $$G(f,t) = \frac{\xi_{\text{DD}}(f,t)}{1 + \xi_{\text{DD}}(f,t)}, \quad \xi_{\text{DD}}(f,t) = \alpha_{\text{DD}} \frac{|\hat{S}(f,t-1)|^2}{\hat{N}(f)^2} + (1 - \alpha_{\text{DD}})\max(\gamma(f,t) - 1, 0)$$
   producing smooth MMSE spectral attenuation that limits high-frequency harmonic artifacts.
4. **Evaluation Suite (`src/metrics.py`):** Evaluates waveform SNR ($\Delta\text{SNR}$), Log-Spectral Distance (LSD), active-frame MFCC cosine similarity (C1–C12 excluding energy C0), spectral centroid shift, and voiced F0 retention within ±50 cents against the clean reference contour.

---

## Repository Structure

```text
.
├── app.py                        # Interactive Streamlit + Plotly evaluation dashboard
├── run_experiments.py            # Reproducible multi-SNR benchmark & figure generator
├── requirements.txt              # Python dependencies
├── data/
│   ├── guqin_excerpt.wav         # 50 s original solo Guqin reference (22.05 kHz mono)
│   └── ATTRIBUTION.md            # Recording provenance & open academic license
├── src/
│   ├── audio_io.py               # Audio I/O & calibrated noise injection (AWGN / Pink+50Hz)
│   ├── denoising.py              # Pure NumPy/SciPy STFT Spectral Subtraction & Wiener Filter
│   ├── features.py               # librosa MIR descriptors (STFT, pYIN F0, MFCC, spectral stats)
│   └── metrics.py                # SNR, LSD, MFCC similarity, Centroid shift & F0 retention
├── results/
│   ├── benchmark_metrics.csv     # Full 32-condition quantitative evaluation table
│   ├── segment_comparison.csv    # Phrase A vs. Phrase B acoustic descriptor summary
│   └── audio_demos/              # 15 s WAV A/B clips (Clean, Noisy 5 dB, SpecSub, Wiener)
└── figures/                      # Publication-ready PNG visualizations embedded above
```

---

## Quickstart & Interactive Streamlit Dashboard

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce all benchmark CSVs, audio demos, and figures
python run_experiments.py

# 3. Launch the interactive audio DSP & A/B listening dashboard
streamlit run app.py
```

In the Streamlit app, users can analyze the built-in Guqin excerpt or upload any `.wav / .mp3 / .flac` recording, adjust noise profile and input SNR in real time, tune $\alpha / \beta / \alpha_{\text{DD}}$ parameters, listen to A/B outputs directly in the browser, and inspect interactive Plotly spectrograms overlaid with `pYIN` F0 contours.

---

## Author

**Ziyue Zou** — Musicology & Audio Signal Analysis  
Barcelona, Spain · [zou_ziyue@outlook.com](mailto:zou_ziyue@outlook.com)
