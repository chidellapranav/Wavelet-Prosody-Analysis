import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pywt
import parselmouth
import os
from scipy.signal import butter, filtfilt

def run_voice_diagnosis(audio_path):
    """Extracts and visualizes key voice features from an audio file."""
    y, sr = librosa.load(audio_path, sr=None)
    duration = len(y) / sr
    os.makedirs("outputs/diagnosis_plots", exist_ok=True)
    plots = []

    # --- 1. Spectrogram ---
    D = librosa.stft(y)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='log', ax=ax)
    ax.set(title="Spectrogram (STFT)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    spec_path = "outputs/diagnosis_plots/spectrogram.png"
    fig.savefig(spec_path, bbox_inches="tight")
    plt.close(fig)
    plots.append(spec_path)

    # --- 2. Pitch (F0) ---
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch()
    pitch_values = pitch.selected_array['frequency']
    pitch_values[pitch_values == 0] = np.nan

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pitch.xs(), pitch_values, '.', color='c')
    ax.set(title="Pitch Contour", xlabel="Time (s)", ylabel="Frequency (Hz)")
    pitch_path = "outputs/diagnosis_plots/pitch.png"
    fig.savefig(pitch_path, bbox_inches="tight")
    plt.close(fig)
    plots.append(pitch_path)

    # --- 3. Formants (F1, F2) ---
    formant = snd.to_formant_burg()
    times = np.arange(0, snd.duration, 0.01)
    f1_vals, f2_vals = [], []
    for t_ in times:
        f1 = formant.get_value_at_time(1, t_)
        f2 = formant.get_value_at_time(2, t_)
        f1_vals.append(np.nan if f1 == 0 else f1)
        f2_vals.append(np.nan if f2 == 0 else f2)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, f1_vals, '.', label="F1", alpha=0.7)
    ax.plot(times, f2_vals, '.', label="F2", alpha=0.7)
    ax.set(title="Formant Frequencies (F1 & F2)", xlabel="Time (s)", ylabel="Frequency (Hz)")
    ax.legend()
    formant_path = "outputs/diagnosis_plots/formants.png"
    fig.savefig(formant_path, bbox_inches="tight")
    plt.close(fig)
    plots.append(formant_path)

    # --- 4. Continuous Wavelet Transform ---
    scales = np.arange(1, 128)
    segment_duration = min(2, duration)
    segment_samples = int(segment_duration * sr)
    coeffs, _ = pywt.cwt(y[:segment_samples], scales, 'morl', sampling_period=1/sr)
    freqs = pywt.scale2frequency('morl', scales) / (1/sr)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(np.abs(coeffs), extent=[0, segment_duration, freqs.min(), freqs.max()],
               aspect='auto', origin='lower', cmap='viridis')
    ax.set(title="CWT of Audio Segment", xlabel="Time (s)", ylabel="Frequency (Hz)")
    cwt_path = "outputs/diagnosis_plots/cwt.png"
    fig.savefig(cwt_path, bbox_inches="tight")
    plt.close(fig)
    plots.append(cwt_path)

    return plots
