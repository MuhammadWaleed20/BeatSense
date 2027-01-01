import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter, welch

from bp_estimator import estimate_blood_pressure, validate_calibration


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


def morphology_filter(signal: np.ndarray, fps: float, low_hz: float = 0.5, high_hz: float = 8.0, order: int = 3):
    """Wider-band PPG filter preserving systolic/diastolic morphology and dicrotic notch."""
    max_safe_hz = 0.42 * fps
    eff_high = min(high_hz, max_safe_hz)
    if eff_high <= low_hz + 0.5 or len(signal) < 16:
        return None
    b, a = butter(order, [low_hz, eff_high], btype="bandpass", fs=fps)
    filtered = -filtfilt(b, a, signal)
    return clip_motion_spikes(filtered, k=4.0)


def _interp_crossing(arr: np.ndarray, level: float, reverse: bool = False) -> float | None:
    """Find sub-sample index where a 1D segment crosses `level`."""
    n = len(arr)
    if n < 2:
        return None
    indices = range(n - 2, -1, -1) if reverse else range(n - 1)
    for idx in indices:
        y0, y1 = float(arr[idx]), float(arr[idx + 1])
        if (y0 <= level <= y1) or (y1 <= level <= y0):
            dy = y1 - y0
            frac = 0.0 if abs(dy) < 1e-9 else (level - y0) / dy
            return float(idx + np.clip(frac, 0.0, 1.0))
    return None


def _empty_morphology_features() -> dict:
    return {
        "valid_morphology_beats": 0,
        "morphology_sqi": 0.0,
        "systolic_peak_amp": None,
        "crest_time_sec": None,
        "crest_time_ratio": None,
        "diastolic_to_systolic_ratio": None,
        "notch_to_systolic_ratio": None,
        "peak_to_peak_time_sec": None,
        "notch_detected_ratio": 0.0,
        "pulse_width_50_sec": None,
        "pulse_width_50_ratio": None,
        "vpg_max_upslope": None,
        "vpg_min_downslope": None,
        "apg_b_over_a": None,
        "apg_max": None,
        "apg_min": None,
    }


def extract_ppg_morphology(red_trim: np.ndarray, fps: float, peaks: np.ndarray) -> dict:
    """Extract PPG pulse morphology (systolic peak, notch/diastolic ratio, pulse width, VPG, APG)."""
    if fps < 15.0 or len(peaks) < 3:
        return _empty_morphology_features()

    ppg_morph = morphology_filter(red_trim, fps)
    if ppg_morph is None:
        return _empty_morphology_features()

    win = max(5, int(round(0.15 * fps)) | 1)
    if win >= len(ppg_morph):
        return _empty_morphology_features()

    dt = 1.0 / fps
    ppg_smooth = savgol_filter(ppg_morph, window_length=win, polyorder=3)
    vpg = savgol_filter(ppg_morph, window_length=win, polyorder=3, deriv=1, delta=dt)
    apg = savgol_filter(ppg_morph, window_length=win, polyorder=3, deriv=2, delta=dt)

    n = len(ppg_smooth)
    search_pad = max(2, int(round(0.12 * fps)))

    beats_data = []
    for i in range(len(peaks) - 1):
        p_curr = int(peaks[i])
        p_next = int(peaks[i + 1])
        ibi_sec = (p_next - p_curr) / fps
        if not (0.32 <= ibi_sec <= 1.3):
            continue

        # Refine systolic peak in the morphology-preserving signal
        s_lo = max(0, p_curr - search_pad)
        s_hi = min(n, p_curr + search_pad + 1)
        s_idx = s_lo + int(np.argmax(ppg_smooth[s_lo:s_hi]))

        # Locate beat onset (foot) before systolic peak and next foot before next peak
        foot_pre_lo = max(0, s_idx - max(3, int(round(0.45 * ibi_sec * fps))))
        if foot_pre_lo >= s_idx:
            continue
        f_start = foot_pre_lo + int(np.argmin(ppg_smooth[foot_pre_lo : s_idx + 1]))

        foot_post_lo = min(n - 1, s_idx + max(3, int(round(0.35 * ibi_sec * fps))))
        foot_post_hi = min(n, p_next + 1)
        if foot_post_lo >= foot_post_hi:
            continue
        f_end = foot_post_lo + int(np.argmin(ppg_smooth[foot_post_lo:foot_post_hi]))

        if not (f_start < s_idx < f_end):
            continue

        beat_len = f_end - f_start + 1
        beat_dur = (f_end - f_start) / fps
        if beat_len < 8 or not (0.32 <= beat_dur <= 1.3):
            continue

        seg = ppg_smooth[f_start : f_end + 1]
        baseline = np.linspace(seg[0], seg[-1], beat_len)
        beat = seg - baseline

        sys_search_end = max(2, int(round(0.6 * beat_len)))
        rel_s = int(np.argmax(beat[:sys_search_end]))
        amp = float(beat[rel_s])
        if amp <= 1e-6 or rel_s < 1:
            continue

        beat_norm = beat / amp
        vpg_norm = vpg[f_start : f_end + 1] / amp
        apg_norm = apg[f_start : f_end + 1] / amp

        beats_data.append(
            {
                "beat_norm": beat_norm,
                "vpg_norm": vpg_norm,
                "apg_norm": apg_norm,
                "rel_s": rel_s,
                "amp": amp,
                "beat_dur": beat_dur,
            }
        )

    if len(beats_data) < 2:
        return _empty_morphology_features()

    # Reject outlier beats by amplitude (MAD)
    amps = np.array([b["amp"] for b in beats_data], dtype=np.float64)
    med_amp = float(np.median(amps))
    mad_amp = float(np.median(np.abs(amps - med_amp)))
    rob_amp = 1.4826 * mad_amp if mad_amp > 1e-9 else float(np.std(amps))
    if rob_amp > 1e-9:
        filtered_beats = [b for b in beats_data if abs(b["amp"] - med_amp) <= 3.0 * rob_amp]
        if len(filtered_beats) >= 2:
            beats_data = filtered_beats

    # Compute template correlation SQI across normalized beats
    grid = np.linspace(0.0, 1.0, 100)
    resampled = np.array(
        [
            np.interp(grid, np.linspace(0.0, 1.0, len(b["beat_norm"])), b["beat_norm"])
            for b in beats_data
        ]
    )
    template = np.median(resampled, axis=0)
    tpl_std = float(np.std(template))

    corrs = []
    for row in resampled:
        row_std = float(np.std(row))
        if tpl_std <= 1e-9 or row_std <= 1e-9:
            corrs.append(0.0)
        else:
            c = float(np.corrcoef(row, template)[0, 1])
            corrs.append(c if np.isfinite(c) else 0.0)

    morphology_sqi = float(np.clip(np.median(corrs), 0.0, 1.0))

    # Keep consistent beats for feature aggregation when available
    quality_beats = [b for b, c in zip(beats_data, corrs) if c >= 0.5]
    use_beats = quality_beats if len(quality_beats) >= 3 else beats_data

    sys_amps = []
    crest_secs = []
    crest_ratios = []
    ri_list = []
    notch_ratios = []
    delta_t_list = []
    notch_hits = 0
    pw50_secs = []
    pw50_ratios = []
    vpg_max_list = []
    vpg_min_list = []
    apg_ba_list = []
    apg_max_list = []
    apg_min_list = []

    for b in use_beats:
        bn = b["beat_norm"]
        vn = b["vpg_norm"]
        an = b["apg_norm"]
        rel_s = b["rel_s"]
        beat_dur = b["beat_dur"]
        blen = len(bn)

        sys_amps.append(b["amp"])
        crest_sec = rel_s / fps
        crest_secs.append(crest_sec)
        crest_ratios.append(crest_sec / beat_dur)

        # Pulse width at 50% systolic height (FWHM)
        left_x = _interp_crossing(bn[: rel_s + 1], 0.5, reverse=True)
        right_rel = _interp_crossing(bn[rel_s:], 0.5, reverse=False)
        if left_x is not None and right_rel is not None:
            pw_sec = ((rel_s + right_rel) - left_x) / fps
            if 0.05 <= pw_sec <= beat_dur:
                pw50_secs.append(pw_sec)
                pw50_ratios.append(pw_sec / beat_dur)

        # 1st derivative (VPG)
        vpg_max_list.append(float(np.max(vn[: rel_s + 1])))
        vpg_min_list.append(float(np.min(vn[rel_s:])))

        # 2nd derivative (APG) a-wave (early systolic peak) and b-wave (early systolic trough)
        apg_max_list.append(float(np.max(an)))
        apg_min_list.append(float(np.min(an)))
        a_end = min(blen, rel_s + 1)
        if a_end >= 2:
            a_idx = int(np.argmax(an[:a_end]))
            a_val = float(an[a_idx])
            b_end = min(blen, rel_s + max(3, int(round(0.18 * fps))))
            if a_val > 1e-6 and b_end > a_idx + 1:
                b_idx = a_idx + int(np.argmin(an[a_idx:b_end]))
                b_val = float(an[b_idx])
                ratio_ba = b_val / a_val
                if -2.5 <= ratio_ba <= 0.5:
                    apg_ba_list.append(float(ratio_ba))

        # Dicrotic notch & diastolic peak on descending limb
        desc_len = blen - rel_s
        if desc_len >= 5:
            desc = bn[rel_s:]
            v_desc = vn[rel_s:]
            a_desc = an[rel_s:]

            w_lo = max(1, int(round(0.12 * desc_len)))
            w_hi = min(desc_len - 1, int(round(0.78 * desc_len)))

            if w_hi > w_lo + 2:
                # Method A: direct local minimum (notch) followed by local maximum (diastolic peak)
                sub_desc = desc[w_lo : w_hi + 1]
                loc_mins, _ = find_peaks(-sub_desc)
                loc_maxs, _ = find_peaks(sub_desc)

                notch_rel = None
                dia_rel = None
                if len(loc_mins) > 0 and len(loc_maxs) > 0:
                    for m in loc_mins:
                        later_maxs = loc_maxs[loc_maxs > m]
                        if len(later_maxs) > 0:
                            notch_rel = int(w_lo + m)
                            dia_rel = int(w_lo + later_maxs[0])
                            break

                if notch_rel is not None and dia_rel is not None:
                    notch_hits += 1
                    notch_ratios.append(float(np.clip(desc[notch_rel], 0.02, 0.95)))
                    ri_list.append(float(np.clip(desc[dia_rel], 0.05, 0.98)))
                    delta_t_list.append(float(dia_rel / fps))
                else:
                    # Method B: derivative inflection fallback for shoulder-shaped diastolic waves
                    sub_v = v_desc[w_lo : w_hi + 1]
                    v_peak_local = int(np.argmax(sub_v))
                    dia_rel = w_lo + v_peak_local
                    # Notch sits where curvature (APG) peaks just before the shoulder
                    sub_a = a_desc[w_lo : dia_rel + 1]
                    notch_rel = w_lo + int(np.argmax(sub_a)) if len(sub_a) > 0 else max(w_lo, dia_rel - 1)
                    if sub_v[v_peak_local] > np.min(sub_v) + 0.25 * (np.max(sub_v) - np.min(sub_v) + 1e-6):
                        notch_hits += 1
                    notch_ratios.append(float(np.clip(desc[notch_rel], 0.02, 0.95)))
                    ri_list.append(float(np.clip(desc[dia_rel], 0.05, 0.98)))
                    delta_t_list.append(float(dia_rel / fps))

    def _med_round(vals: list[float], digits: int = 4) -> float | None:
        return round(float(np.median(vals)), digits) if vals else None

    return {
        "valid_morphology_beats": int(len(use_beats)),
        "morphology_sqi": round(morphology_sqi, 3),
        "systolic_peak_amp": _med_round(sys_amps, 4),
        "crest_time_sec": _med_round(crest_secs, 4),
        "crest_time_ratio": _med_round(crest_ratios, 4),
        "diastolic_to_systolic_ratio": _med_round(ri_list, 4),
        "notch_to_systolic_ratio": _med_round(notch_ratios, 4),
        "peak_to_peak_time_sec": _med_round(delta_t_list, 4),
        "notch_detected_ratio": round(float(notch_hits / len(use_beats)), 3),
        "pulse_width_50_sec": _med_round(pw50_secs, 4),
        "pulse_width_50_ratio": _med_round(pw50_ratios, 4),
        "vpg_max_upslope": _med_round(vpg_max_list, 4),
        "vpg_min_downslope": _med_round(vpg_min_list, 4),
        "apg_b_over_a": _med_round(apg_ba_list, 4),
        "apg_max": _med_round(apg_max_list, 4),
        "apg_min": _med_round(apg_min_list, 4),
    }


def analyze_signal(red_values: list[float], fps: float, calibration: dict | None = None) -> dict:
    """Bandpass filter + spike clip + Welch PSD + adaptive peak detection + BP morphology."""
    validate_calibration(calibration)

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

    # Step 1: Welch Power Spectral Density (motion-resistant dominant BPM)
    nperseg = min(len(ppg_clean), int(10 * fps))
    freqs, psd = welch(ppg_clean, fs=fps, nperseg=nperseg, noverlap=nperseg // 2)

    band = (freqs >= 0.85) & (freqs <= 3.5)  # 51-210 BPM
    freqs_bpm = freqs[band] * 60.0
    mag_band = psd[band]
    bpm_fft = float(freqs_bpm[np.argmax(mag_band)])

    # Step 2: Adaptive Peak Detection guided by Welch BPM
    expected_period_sec = 60.0 / max(bpm_fft, 45.0)
    min_distance = max(int(0.32 * fps), int(0.65 * expected_period_sec * fps))

    robust_std = 1.4826 * np.median(np.abs(ppg_clean - np.median(ppg_clean)))
    scale = robust_std if robust_std > 1e-9 else np.std(ppg_clean)

    peaks, _ = find_peaks(
        ppg_clean,
        distance=min_distance,
        prominence=0.65 * scale,
        height=0.20 * scale,
    )

    peak_times = t_trim[peaks]
    ibi = np.diff(peak_times)
    valid_ibi = ibi[(ibi >= 0.32) & (ibi <= 1.3)]  # 46-187 BPM
    bpm_peaks = float(60.0 / np.median(valid_ibi)) if len(valid_ibi) > 0 else bpm_fft

    # Combine & score confidence
    diff_bpm = abs(bpm_peaks - bpm_fft)
    final_bpm = (bpm_peaks + bpm_fft) / 2.0 if diff_bpm <= 12.0 else bpm_fft
    confidence = "High" if diff_bpm <= 4.0 else ("Medium" if diff_bpm <= 10.0 else "Low")

    # Step 3: Parallel PPG morphology extraction & experimental BP estimation
    ppg_features = extract_ppg_morphology(red_trim, fps, peaks)
    blood_pressure = estimate_blood_pressure(
        final_bpm=final_bpm,
        confidence=confidence,
        detected_beats=int(len(peaks)),
        fps=float(fps),
        features=ppg_features,
        calibration=calibration,
    )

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
        "ppg_features": ppg_features,
        "blood_pressure": blood_pressure,
    }


def analyze_video(video_path: str, calibration: dict | None = None) -> dict:
    """Extract mean Red channel from an uploaded video file and analyze it."""
    validate_calibration(calibration)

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
    return analyze_signal(red_vals, fps, calibration=calibration)
