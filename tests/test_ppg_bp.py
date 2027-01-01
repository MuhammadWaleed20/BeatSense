import asyncio
import io
import os
import tempfile
import unittest

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from app import SignalPayload, analyze_live_signal, analyze_uploaded_video, health
import bp_estimator
from bp_estimator import EXPERIMENTAL_DISCLAIMER, LOW_SIGNAL_STATUS
from ppg_engine import analyze_signal


def generate_synthetic_ppg_red(
    bpm: float = 72.0,
    fps: float = 30.0,
    duration_sec: float = 20.0,
    sys_center_frac: float = 0.20,
    sys_width_frac: float = 0.07,
    dia_center_frac: float = 0.48,
    dia_width_frac: float = 0.11,
    dia_amp_ratio: float = 0.42,
    pulse_amp: float = 4.0,
    dc_level: float = 185.0,
    noise_std: float = 0.04,
    seed: int = 42,
) -> list[float]:
    """
    Generate a realistic fingertip camera Red-channel signal.

    Blood volume pulse increases light absorption, so raw camera Red intensity
    is inverted relative to arterial PPG (`dc_level - ppg(t)`).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fps))
    t = np.arange(n_samples, dtype=np.float64) / fps
    period = 60.0 / bpm
    phase = (t % period) / period

    # Dual-Gaussian cardiac pulse: systolic peak + reflected diastolic wave (creates dicrotic notch)
    systolic = np.exp(-0.5 * ((phase - sys_center_frac) / sys_width_frac) ** 2)
    diastolic = dia_amp_ratio * np.exp(-0.5 * ((phase - dia_center_frac) / dia_width_frac) ** 2)
    ppg = pulse_amp * (systolic + diastolic)

    # Mild slow respiratory baseline drift (~0.2 Hz) + small sensor noise
    drift = 0.4 * np.sin(2.0 * np.pi * 0.2 * t)
    noise = rng.normal(0.0, noise_std, size=n_samples)
    red = dc_level - ppg + drift + noise
    return red.tolist()


def add_finger_movement(red: list[float], fps: float, jumps: list[tuple[float, float]], wander: float = 0.0):
    """
    Simulate finger shifts like a real phone recording:
      - sudden baseline jump (time_sec, size) over ~150 ms,
      - a ~1.5 s wobble right after the shift (pressure settling), which distorts
        the pulse shape in the heart-rate band,
      - slow up/down wander of the whole signal.
    """
    x = np.array(red, dtype=np.float64)
    t = np.arange(len(x)) / fps
    for t_jump, size in jumps:
        ramp = np.clip((t - t_jump) / 0.15, 0.0, 1.0)
        x += size * ramp
        dt = t - t_jump
        after = dt > 0
        x[after] += 0.5 * abs(size) * np.exp(-dt[after] / 0.5) * np.sin(2.0 * np.pi * 1.6 * dt[after])
    x += wander * np.sin(2.0 * np.pi * 0.08 * t)
    return x.tolist()


class TestPPGBPEngine(unittest.TestCase):
    ORIGINAL_KEYS = {
        "final_bpm",
        "bpm_peaks",
        "bpm_fft",
        "diff_bpm",
        "confidence",
        "detected_beats",
        "duration_sec",
        "fps",
        "time_sec",
        "ppg_clean",
        "peak_indices",
        "fft_bpm",
        "fft_mag",
    }

    def test_hr_backward_compatibility_and_accuracy(self):
        for target_bpm in (72.0, 104.0):
            red = generate_synthetic_ppg_red(bpm=target_bpm, fps=30.0, duration_sec=20.0)
            result = analyze_signal(red, fps=30.0)

            self.assertTrue(self.ORIGINAL_KEYS.issubset(result.keys()))
            self.assertAlmostEqual(result["final_bpm"], target_bpm, delta=2.0)
            self.assertEqual(result["confidence"], "High")
            self.assertGreaterEqual(result["detected_beats"], 15)

    def test_morphological_features_and_physiological_direction(self):
        # Compliant resting pulse
        compliant_red = generate_synthetic_ppg_red(
            bpm=68.0,
            fps=30.0,
            sys_center_frac=0.23,
            sys_width_frac=0.08,
            dia_center_frac=0.54,
            dia_amp_ratio=0.35,
            seed=10,
        )
        # Stiffer, faster-reflected pulse at higher HR
        stiff_red = generate_synthetic_ppg_red(
            bpm=92.0,
            fps=30.0,
            sys_center_frac=0.17,
            sys_width_frac=0.055,
            dia_center_frac=0.40,
            dia_amp_ratio=0.55,
            seed=11,
        )

        res_comp = analyze_signal(compliant_red, fps=30.0)
        res_stiff = analyze_signal(stiff_red, fps=30.0)

        for res in (res_comp, res_stiff):
            feats = res["ppg_features"]
            self.assertGreaterEqual(feats["valid_morphology_beats"], 10)
            self.assertGreater(feats["morphology_sqi"], 0.85)
            self.assertIsNotNone(feats["systolic_peak_amp"])
            self.assertIsNotNone(feats["crest_time_sec"])
            self.assertIsNotNone(feats["diastolic_to_systolic_ratio"])
            self.assertIsNotNone(feats["notch_to_systolic_ratio"])
            self.assertIsNotNone(feats["pulse_width_50_sec"])
            self.assertIsNotNone(feats["vpg_max_upslope"])
            self.assertIsNotNone(feats["apg_b_over_a"])

            bp = res["blood_pressure"]
            self.assertTrue(bp["available"])
            self.assertEqual(bp["status"], "Estimated")
            self.assertTrue(bp["experimental"])
            self.assertEqual(bp["disclaimer"], EXPERIMENTAL_DISCLAIMER)
            self.assertGreaterEqual(bp["sbp"], 85)
            self.assertLessEqual(bp["sbp"], 185)
            self.assertGreaterEqual(bp["dbp"], 50)
            self.assertLessEqual(bp["dbp"], 115)
            self.assertGreater(bp["sbp"], bp["dbp"])

        # Morphological timing features reflect the stiffer/faster synthetic pulse
        self.assertLess(
            res_stiff["ppg_features"]["crest_time_sec"],
            res_comp["ppg_features"]["crest_time_sec"],
        )
        self.assertLess(
            res_stiff["ppg_features"]["peak_to_peak_time_sec"],
            res_comp["ppg_features"]["peak_to_peak_time_sec"],
        )

        # Heuristic fallback model remains monotonically directional on synthetic pulses
        h_comp_sbp, h_comp_dbp = bp_estimator.estimate_raw_bp_heuristic(
            res_comp["final_bpm"], res_comp["ppg_features"]
        )
        h_stiff_sbp, h_stiff_dbp = bp_estimator.estimate_raw_bp_heuristic(
            res_stiff["final_bpm"], res_stiff["ppg_features"]
        )
        self.assertGreater(h_stiff_sbp, h_comp_sbp)
        self.assertGreater(h_stiff_dbp, h_comp_dbp)

    def test_single_point_cuff_calibration_and_offset_reuse(self):
        baseline_red = generate_synthetic_ppg_red(bpm=74.0, fps=30.0, seed=21)
        uncal = analyze_signal(baseline_red, fps=30.0)
        self.assertTrue(uncal["blood_pressure"]["available"])
        self.assertFalse(uncal["blood_pressure"]["calibrated"])

        # Establish single-point calibration against a 126/82 mmHg cuff reading
        cal = analyze_signal(
            baseline_red,
            fps=30.0,
            calibration={"cuff_sbp": 126.0, "cuff_dbp": 82.0},
        )
        bp_cal = cal["blood_pressure"]
        self.assertTrue(bp_cal["available"])
        self.assertTrue(bp_cal["calibrated"])
        self.assertEqual(bp_cal["status"], "Calibrated Estimate")
        self.assertEqual(bp_cal["sbp"], 126)
        self.assertEqual(bp_cal["dbp"], 82)
        self.assertIsNotNone(bp_cal["calibration_offset"])

        # Reuse returned offsets on a higher-HR follow-up scan
        followup_red = generate_synthetic_ppg_red(
            bpm=95.0,
            fps=30.0,
            sys_center_frac=0.17,
            dia_center_frac=0.42,
            dia_amp_ratio=0.52,
            seed=22,
        )
        followup_uncal = analyze_signal(followup_red, fps=30.0)
        followup_cal = analyze_signal(
            followup_red,
            fps=30.0,
            calibration={
                "offset_sbp": bp_cal["calibration_offset"]["sbp"],
                "offset_dbp": bp_cal["calibration_offset"]["dbp"],
            },
        )
        self.assertTrue(followup_cal["blood_pressure"]["calibrated"])
        expected_sbp = round(
            followup_uncal["blood_pressure"]["raw_sbp"] + bp_cal["calibration_offset"]["sbp"]
        )
        expected_dbp = round(
            followup_uncal["blood_pressure"]["raw_dbp"] + bp_cal["calibration_offset"]["dbp"]
        )
        self.assertAlmostEqual(followup_cal["blood_pressure"]["sbp"], expected_sbp, delta=1)
        self.assertAlmostEqual(followup_cal["blood_pressure"]["dbp"], expected_dbp, delta=1)

    def test_low_signal_returns_unavailable(self):
        rng = np.random.default_rng(99)

        # Pure random noise -> poor morphology SQI / low confidence
        noisy_red = (180.0 + rng.normal(0.0, 12.0, size=600)).tolist()
        res_noise = analyze_signal(noisy_red, fps=30.0)
        bp_noise = res_noise["blood_pressure"]
        self.assertFalse(bp_noise["available"])
        self.assertEqual(bp_noise["status"], LOW_SIGNAL_STATUS)
        self.assertIsNone(bp_noise["sbp"])
        self.assertIsNone(bp_noise["dbp"])
        self.assertEqual(bp_noise["disclaimer"], EXPERIMENTAL_DISCLAIMER)

        # Low FPS (10 FPS) -> HR still works, BP cleanly gated out
        low_fps_red = generate_synthetic_ppg_red(bpm=72.0, fps=10.0, duration_sec=18.0)
        res_low_fps = analyze_signal(low_fps_red, fps=10.0)
        self.assertFalse(res_low_fps["blood_pressure"]["available"])
        self.assertEqual(res_low_fps["blood_pressure"]["status"], LOW_SIGNAL_STATUS)

    def test_clean_signal_has_no_motion(self):
        res = analyze_signal(generate_synthetic_ppg_red(bpm=72.0, seed=5), fps=30.0)
        self.assertFalse(res["motion_detected"])
        self.assertEqual(res["motion_fraction"], 0.0)
        self.assertEqual(res["ppg_features"]["motion_events"], 0)

    def test_few_finger_shifts_are_corrected(self):
        fps = 30.0
        clean = generate_synthetic_ppg_red(bpm=72.0, fps=fps, duration_sec=25.0, seed=7)
        moved = add_finger_movement(clean, fps, jumps=[(9.0, 12.0), (17.0, -9.0)], wander=3.0)

        res_clean = analyze_signal(clean, fps)
        res_moved = analyze_signal(moved, fps)

        self.assertTrue(res_moved["motion_detected"])
        self.assertEqual(res_moved["ppg_features"]["motion_events"], 2)
        self.assertLess(res_moved["motion_fraction"], 0.35)

        bp_c, bp_m = res_clean["blood_pressure"], res_moved["blood_pressure"]
        self.assertTrue(bp_m["available"])
        # Movement should shift the estimate by only a few mmHg after correction
        self.assertLessEqual(abs(bp_m["sbp"] - bp_c["sbp"]), 4)
        self.assertLessEqual(abs(bp_m["dbp"] - bp_c["dbp"]), 4)

        f_c, f_m = res_clean["ppg_features"], res_moved["ppg_features"]
        # Within ~1 video frame (1/30 s of a ~0.83 s beat = 0.04)
        self.assertAlmostEqual(f_m["crest_time_ratio"], f_c["crest_time_ratio"], delta=0.05)
        self.assertAlmostEqual(f_m["pulse_width_50_ratio"], f_c["pulse_width_50_ratio"], delta=0.05)

    def test_constant_finger_movement_blocks_bp(self):
        fps = 30.0
        clean = generate_synthetic_ppg_red(bpm=72.0, fps=fps, duration_sec=25.0, seed=8)
        rng = np.random.default_rng(3)
        jumps = [(t, float(rng.choice([-1, 1]) * rng.uniform(8, 15))) for t in np.arange(3.0, 24.0, 1.4)]
        moved = add_finger_movement(clean, fps, jumps=jumps, wander=4.0)

        res = analyze_signal(moved, fps)
        bp = res["blood_pressure"]
        self.assertTrue(res["motion_detected"])
        self.assertFalse(bp["available"])
        self.assertEqual(bp["status"], LOW_SIGNAL_STATUS)
        self.assertIn("movement", bp["reason"].lower())

    def test_ml_model_used_with_heuristic_fallback(self):
        red = generate_synthetic_ppg_red(bpm=74.0, fps=30.0, seed=44)
        res_ml = analyze_signal(red, fps=30.0)
        self.assertTrue(res_ml["blood_pressure"]["available"])
        self.assertEqual(res_ml["blood_pressure"]["model_source"], "ml_lightgbm")

        # Simulate missing model file -> cleanly falls back to heuristic formula
        orig_path = bp_estimator.BP_MODEL_PATH
        try:
            bp_estimator.BP_MODEL_PATH = "nonexistent_bp_model.joblib"
            bp_estimator._load_ml_bundle.cache_clear()
            res_fb = analyze_signal(red, fps=30.0)
            self.assertTrue(res_fb["blood_pressure"]["available"])
            self.assertEqual(res_fb["blood_pressure"]["model_source"], "heuristic_fallback")
        finally:
            bp_estimator.BP_MODEL_PATH = orig_path
            bp_estimator._load_ml_bundle.cache_clear()

    def test_invalid_calibration_raises_value_error(self):
        red = generate_synthetic_ppg_red(bpm=72.0, fps=30.0)
        with self.assertRaises(ValueError):
            analyze_signal(red, fps=30.0, calibration={"cuff_sbp": 120.0})
        with self.assertRaises(ValueError):
            analyze_signal(red, fps=30.0, calibration={"cuff_sbp": 80.0, "cuff_dbp": 90.0})
        with self.assertRaises(ValueError):
            analyze_signal(red, fps=30.0, calibration={"cuff_sbp": 300.0, "cuff_dbp": 80.0})

    def test_api_endpoints_backward_compatible_and_calibrated(self):
        self.assertEqual(health(), {"status": "ok"})

        red = generate_synthetic_ppg_red(bpm=75.0, fps=30.0, duration_sec=16.0)

        # 1. Existing SignalPayload without calibration fields
        res_plain = analyze_live_signal(SignalPayload(red=red, fps=30.0))
        self.assertTrue(self.ORIGINAL_KEYS.issubset(res_plain.keys()))
        self.assertTrue(res_plain["blood_pressure"]["available"])
        self.assertFalse(res_plain["blood_pressure"]["calibrated"])

        # 2. SignalPayload with cuff calibration
        res_cal = analyze_live_signal(
            SignalPayload(red=red, fps=30.0, cuff_sbp=122.0, cuff_dbp=78.0)
        )
        self.assertTrue(res_cal["blood_pressure"]["calibrated"])
        self.assertEqual(res_cal["blood_pressure"]["sbp"], 122)
        self.assertEqual(res_cal["blood_pressure"]["dbp"], 78)

        # 3. Invalid calibration returns HTTP 400
        with self.assertRaises(HTTPException) as ctx:
            analyze_live_signal(SignalPayload(red=red, fps=30.0, cuff_sbp=120.0))
        self.assertEqual(ctx.exception.status_code, 400)

        # 4. Upload video endpoint with synthetic AVI video
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as tmp:
                tmp_path = tmp.name

            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(tmp_path, fourcc, 30.0, (16, 16))
            for r_val in red:
                frame = np.zeros((16, 16, 3), dtype=np.uint8)
                frame[:, :, 2] = int(np.clip(round(r_val), 0, 255))
                writer.write(frame)
            writer.release()

            with open(tmp_path, "rb") as f:
                video_bytes = f.read()

            upload = UploadFile(filename="synthetic.avi", file=io.BytesIO(video_bytes))
            res_video = asyncio.run(
                analyze_uploaded_video(
                    file=upload,
                    cuff_sbp=124.0,
                    cuff_dbp=80.0,
                    bp_offset_sbp=None,
                    bp_offset_dbp=None,
                )
            )
            self.assertAlmostEqual(res_video["final_bpm"], 75.0, delta=2.5)
            self.assertTrue(res_video["blood_pressure"]["available"])
            self.assertEqual(res_video["blood_pressure"]["sbp"], 124)
            self.assertEqual(res_video["blood_pressure"]["dbp"], 80)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
