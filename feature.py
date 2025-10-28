import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pywt
import parselmouth
from scipy.signal import butter, lfilter
import os
import re 
#Audio file :
audio_path =  r"D:\Wavelet Prosody\Sample.flac"

#output folder with same name as file (without extension)
base_name = os.path.splitext(os.path.basename(audio_path))[0]
output_dir = f"{base_name}_results"
os.makedirs(output_dir, exist_ok=True)

# Log file for all textual outputs
log_path = os.path.join(output_dir, "results_summary.txt")
log = open(log_path, "w", encoding="utf-8")

y, sr = librosa.load(audio_path, sr=None)
duration = len(y) / sr
t = np.linspace(0, duration, len(y))

log.write(f"Audio File: {audio_path}\n")
log.write(f"Sampling Rate: {sr} Hz\n")
log.write(f"Duration: {duration:.2f} s\n\n")
print(f"Loaded audio file: {audio_path}")


# STFT - Spectrogram : 
print("Extracting STFT features...")
D = librosa.stft(y)
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

plt.figure(figsize=(12, 6))
librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrogram (STFT)')
spectrogram_path = os.path.join(output_dir, "spectrogram_stft.png")
plt.savefig(spectrogram_path)
plt.close()
log.write(f"Spectrogram saved: {spectrogram_path}\n")


# Pitch Extraction :
print("Extracting Pitch (F0) and Formants...")
snd = parselmouth.Sound(y, sampling_frequency=sr)
pitch = snd.to_pitch()
formant = snd.to_formant_burg()

#Pitch Contour:
pitch_values = pitch.selected_array['frequency']
pitch_values[pitch_values == 0] = np.nan
pitch_mean = np.nanmean(pitch_values)
pitch_std = np.nanstd(pitch_values)

plt.figure(figsize=(12, 6))
plt.plot(pitch.xs(), pitch_values, 'o', markersize=2, color='c')
plt.grid(True)
plt.ylim(0, np.nanmax(pitch_values) * 1.2)
plt.title("Pitch (F0) Contour")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
pitch_path = os.path.join(output_dir, "pitch_contour.png")
plt.savefig(pitch_path)
plt.close()

log.write(f"\nPitch Info:\nMean F0: {pitch_mean:.2f} Hz\nStd F0: {pitch_std:.2f} Hz\n")
log.write(f"Pitch contour plot saved: {pitch_path}\n")


#Formant Analysis:
formant_values = []
times = np.arange(0, snd.duration, 0.01)
for t_ in times:
    f1 = formant.get_value_at_time(1, t_)
    f2 = formant.get_value_at_time(2, t_)
    formant_values.append((t_, f1, f2))
formant_values = np.array(formant_values)

plt.figure(figsize=(10, 6))
plt.plot(formant_values[:, 0], formant_values[:, 1], '.', label='F1', alpha=0.7)
plt.plot(formant_values[:, 0], formant_values[:, 2], '.', label='F2', alpha=0.7)
plt.legend()
plt.title("Formant Frequencies (F1 & F2)")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
formant_path = os.path.join(output_dir, "formants_f1_f2.png")
plt.savefig(formant_path)
plt.close()
log.write(f"Formant plot saved: {formant_path}\n")

# Wavelet Transform: 
print("Performing Wavelet Transform...")
scales = np.arange(1, 128)
segment_duration = min(2, duration)
segment_samples = int(segment_duration * sr)
coefficients, frequencies = pywt.cwt(y[:segment_samples], scales, 'morl', sampling_period=1/sr)

plt.figure(figsize=(12, 6))
plt.imshow(np.abs(coefficients), extent=[0, segment_duration, frequencies[-1], frequencies[0]],
           cmap='viridis', aspect='auto',
           vmax=np.abs(coefficients).max(), vmin=-np.abs(coefficients).max())
plt.title("Continuous Wavelet Transform (CWT) Segment")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
wavelet_path = os.path.join(output_dir, "wavelet_cwt.png")
plt.savefig(wavelet_path)
plt.close()
log.write(f"Wavelet transform plot saved: {wavelet_path}\n")


# ZCR :
print("Calculating ZCR...")
def butter_lowpass_filter(data, cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y_filtered = lfilter(b, a, data)
    return y_filtered

y_lfr = butter_lowpass_filter(y, cutoff=500, fs=sr, order=6)
zcr = librosa.feature.zero_crossing_rate(y_lfr)[0]
zcr_mean = np.mean(zcr)
zcr_std = np.std(zcr)

plt.figure(figsize=(12, 6))
plt.plot(np.linspace(0, duration, len(zcr)), zcr)
plt.title("Zero-Crossing Rate (ZCR) in LFR")
plt.xlabel("Time (s)")
plt.ylabel("Rate")
plt.xlim(0, duration)
plt.grid()
zcr_path = os.path.join(output_dir, "zcr_plot.png")
plt.savefig(zcr_path)
plt.close()

log.write(f"\nZCR Info:\nMean ZCR: {zcr_mean:.5f}\nStd ZCR: {zcr_std:.5f}\n")
log.write(f"ZCR plot saved: {zcr_path}\n")


print("Detecting silence regions...")
non_silent_intervals = librosa.effects.split(y, top_db=40)

log.write("\nDetected Non-Silent Intervals (seconds):\n")
for interval in non_silent_intervals:
    start = interval[0] / sr
    end = interval[1] / sr
    log.write(f"  Start: {start:.2f} s | End: {end:.2f} s | Duration: {end-start:.2f} s\n")

plt.figure(figsize=(12, 4))
librosa.display.waveshow(y, sr=sr, alpha=0.7)
for interval in non_silent_intervals:
    plt.axvspan(interval[0]/sr, interval[1]/sr, color='green', alpha=0.3)
plt.title("Detected Non-Silent Intervals (Speech Segments)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
silence_path = os.path.join(output_dir, "non_silent_intervals.png")
plt.savefig(silence_path)
plt.close()
log.write(f"Non-silent intervals plot saved: {silence_path}\n")



log.write("\n Feature extraction completed successfully.\n")
log.close()
