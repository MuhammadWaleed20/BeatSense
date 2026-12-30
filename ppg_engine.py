import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch


def bandpass_filter(signal: np.ndarray, fps: float, low_hz=0.85, high_hz=3.5, order=3):
    """Keep only frequencies inside the human heart-rate band (51-210 BPM)."""
    b, a = butter(order, [low_hz, high_hz], btype="bandpass", fs=fps)
    return filtfilt(b, a, signal)


def clip_motion_spikes(signal: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Softly clip huge finger-shake/breathing spikes using robust MAD scaling."""
    median = np.median(signal)
    mad = np.median(np.abs(signal - median))
    robust_std = 1.4826 * mad if mad > 1e-9 else np.std(signal)
    if robust_std <= 1e-9:
        return signal
    limit = k * robust_std
    return np.clip(signal, median - limit, median + limit)


def analyze_signal(red_values: list[float], fps: float) -> dict:
    """Run bandpass filtering, spike clipping, peak detection, and Welch PSD."""
    red = np.array(red_values, dtype=np.float64)
    if fps <= 5 or len(red) < int(fps * 8):
        raise ValueError("Recording is too short. Please record at least 10 seconds.")

    time_sec = np.arange(len(red)) / fps

    # Trim first 2s and last 1s (finger placement/removal wobble)
    start_idx = int(2 * fps)
    end_idx = len(red) - int(1 * fps)
    t_trim = time_sec[start_idx:end_idx]
    red_trim = red[start_idx:end_idx]

    # Filter, invert (peaks UP), and clip extreme motion spikes
    ppg_raw_clean = -bandpass_filter(red_trim, fps)
    ppg_clean = clip_motion_spikes(ppg_raw_clean, k=3.0)

    # Method 1: Peak Detection (allows up to 180 BPM for cardio)
    min_distance = max(1, int(0.33 * fps))
    robust_std = 1.4826 * np.median(np.abs(ppg_clean - np.median(ppg_clean)))
    min_prominence = 0.45 * (robust_std if robust_std > 1e-9 else np.std(ppg_clean))

    peaks, _ = find_peaks(
        ppg_clean,
        distance=min_distance,
        prominence=min_prominence,
        height=0.0,
    )

    peak_times = t_trim[peaks]
    ibi = np.diff(peak_times)
    valid_ibi = ibi[(ibi >= 0.32) & (ibi <= 1.3)]  # 46-187 BPM
    bpm_peaks = float(60.0 / np.median(valid_ibi)) if len(valid_ibi) > 0 else 0.0

    # Method 2: Welch Power Spectral Density (much more motion-resistant than raw FFT)
    nperseg = min(len(ppg_clean), int(10 * fps))
    freqs, psd = welch(ppg_clean, fs=fps, nperseg=nperseg, noverlap=nperseg // 2)

    band = (freqs >= 0.85) & (freqs <= 3.5)  # 51-210 BPM
    freqs_bpm = freqs[band] * 60.0
    mag_band = psd[band]
    bpm_fft = float(freqs_bpm[np.argmax(mag_band)])

    # Combine & score confidence
    if bpm_peaks > 0:
        diff_bpm = abs(bpm_peaks - bpm_fft)
        if diff_bpm <= 12.0:
            final_bpm = (bpm_peaks + bpm_fft) / 2.0
        else:
            # Prefer FFT/Welch when peaks are noisy, but flag Low confidence
            final_bpm = bpm_peaks if bpm_peaks >= 65 and bpm_fft < 60 else bpm_fft
    else:
        final_bpm = bpm_fft
        diff_bpm = 99.0

    confidence = "High" if diff_bpm <= 4.0 else ("Medium" if diff_bpm <= 10.0 else "Low")

    return {
        "final_bpm": round(final_bpm, 1),
        "bpm_peaks": round(bpm_peaks, 1),
        "bpm_fft": round(bpm_fft, 1),
        "diff_bpm": round(diff_bpm, 1),
        "confidence": confidence,
        "detected_beats": int(len(peaks)),
        "duration_sec": round(float(time_sec[-1]), 1),
        "fps": round(float(fps), 1),
        "time_sec": [round(float(x), 3) for x in t_trim],
        "ppg_clean": [round(float(x), 4) for x in ppg_clean],
        "peak_indices": [int(i) for i in peaks],
        "fft_bpm": [round(float(x), 1) for x in freqs_bpm],
        "fft_mag": [round(float(x), 3) for x in mag_band],
    }


def analyze_video(video_path: str) -> dict:
    """Extract mean Red channel from an uploaded video file and analyze it."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not read the uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    red_vals = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        red_vals.append(float(np.mean(frame[:, :, 2])))

    cap.release()
    return analyze_signal(red_vals, fps)