from functools import lru_cache
import math
import os
from typing import Any

import numpy as np

BP_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bp_model.joblib")

EXPERIMENTAL_DISCLAIMER = "Experimental — Not for Medical Use"
LOW_SIGNAL_STATUS = "Unavailable / Low Signal"

MIN_FPS_FOR_BP = 15.0
MIN_DETECTED_BEATS = 5
MIN_VALID_MORPH_BEATS = 4
MIN_MORPHOLOGY_SQI = 0.65
MAX_MOTION_FRACTION = 0.35

CUFF_SBP_MIN = 70.0
CUFF_SBP_MAX = 220.0
CUFF_DBP_MIN = 40.0
CUFF_DBP_MAX = 130.0
MIN_CUFF_PULSE_PRESSURE = 10.0

MAX_ALLOWED_INPUT_OFFSET = 60.0
MAX_APPLIED_OFFSET = 45.0


def _is_finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def validate_calibration(calibration: dict | None) -> dict | None:
    """Validate optional single-point cuff calibration or pre-computed offset."""
    if not calibration:
        return None

    cuff_sbp = calibration.get("cuff_sbp")
    cuff_dbp = calibration.get("cuff_dbp")
    offset_sbp = calibration.get("offset_sbp")
    offset_dbp = calibration.get("offset_dbp")

    has_cuff = cuff_sbp is not None or cuff_dbp is not None
    has_offset = offset_sbp is not None or offset_dbp is not None

    if not has_cuff and not has_offset:
        return None

    if has_cuff:
        if cuff_sbp is None or cuff_dbp is None:
            raise ValueError("Both cuff_sbp and cuff_dbp are required for cuff calibration.")
        if not (_is_finite_number(cuff_sbp) and _is_finite_number(cuff_dbp)):
            raise ValueError("Cuff calibration values must be valid numbers.")

        sbp_val = float(cuff_sbp)
        dbp_val = float(cuff_dbp)
        if not (CUFF_SBP_MIN <= sbp_val <= CUFF_SBP_MAX):
            raise ValueError(
                f"Cuff systolic BP must be between {int(CUFF_SBP_MIN)} and {int(CUFF_SBP_MAX)} mmHg."
            )
        if not (CUFF_DBP_MIN <= dbp_val <= CUFF_DBP_MAX):
            raise ValueError(
                f"Cuff diastolic BP must be between {int(CUFF_DBP_MIN)} and {int(CUFF_DBP_MAX)} mmHg."
            )
        if sbp_val - dbp_val < MIN_CUFF_PULSE_PRESSURE:
            raise ValueError(
                f"Cuff systolic BP must exceed diastolic BP by at least {int(MIN_CUFF_PULSE_PRESSURE)} mmHg."
            )
        return {"mode": "cuff", "cuff_sbp": sbp_val, "cuff_dbp": dbp_val}

    if offset_sbp is None or offset_dbp is None:
        raise ValueError("Both bp_offset_sbp and bp_offset_dbp are required when applying offsets.")
    if not (_is_finite_number(offset_sbp) and _is_finite_number(offset_dbp)):
        raise ValueError("Calibration offset values must be valid numbers.")

    off_s = float(offset_sbp)
    off_d = float(offset_dbp)
    if abs(off_s) > MAX_ALLOWED_INPUT_OFFSET or abs(off_d) > MAX_ALLOWED_INPUT_OFFSET:
        raise ValueError(
            f"Calibration offsets must be within +/-{int(MAX_ALLOWED_INPUT_OFFSET)} mmHg."
        )
    return {"mode": "offset", "offset_sbp": off_s, "offset_dbp": off_d}


def _z_score(value: float | None, mean: float, std: float, clip: float = 2.5) -> float:
    if value is None or not _is_finite_number(value) or std <= 1e-9:
        return 0.0
    return float(np.clip((float(value) - mean) / std, -clip, clip))


@lru_cache(maxsize=1)
def _load_ml_bundle(model_path: str) -> dict | None:
    """Load the trained LightGBM BP bundle once; return None if missing or unavailable."""
    if not model_path or not os.path.exists(model_path):
        return None
    try:
        import joblib

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "sbp_model" not in bundle or "dbp_model" not in bundle:
            return None
        return bundle
    except Exception:
        return None


def predict_raw_bp_ml(final_bpm: float, features: dict, model_path: str | None = None) -> tuple[float, float] | None:
    """Predict uncalibrated (SBP, DBP) using bp_model.joblib, or return None on fallback."""
    bundle = _load_ml_bundle(BP_MODEL_PATH if model_path is None else model_path)
    if bundle is None:
        return None

    feat_map = {"final_bpm": final_bpm, **features}
    row = []
    for name in bundle["features"]:
        val = feat_map.get(name)
        row.append(float(val) if _is_finite_number(val) else np.nan)

    X = np.array([row], dtype=np.float64)
    raw_sbp = float(bundle["sbp_model"].predict(X)[0])
    raw_dbp = float(bundle["dbp_model"].predict(X)[0])

    label_range = bundle.get("label_range") or {}
    lo_s, hi_s = label_range.get("sbp", (85.0, 185.0))
    lo_d, hi_d = label_range.get("dbp", (50.0, 115.0))
    raw_sbp = float(np.clip(raw_sbp, max(75.0, float(lo_s)), min(200.0, float(hi_s))))
    raw_dbp = float(np.clip(raw_dbp, max(45.0, float(lo_d)), min(130.0, float(hi_d))))
    if raw_sbp - raw_dbp < 20.0:
        raw_sbp = min(200.0, raw_dbp + 20.0)
        if raw_sbp - raw_dbp < 20.0:
            raw_dbp = raw_sbp - 20.0

    return raw_sbp, raw_dbp


def estimate_raw_bp_heuristic(final_bpm: float, features: dict) -> tuple[float, float]:
    """
    Heuristic fallback: estimate uncalibrated SBP and DBP (mmHg) from PPG morphology and HR.

    Grounded in pulse-wave-analysis correlates of arterial stiffness & vascular resistance:
    - Shorter crest time & steeper systolic upstroke (VPG) -> higher SBP
    - Less-negative APG b/a ratio & shorter peak-to-peak time (delta-T) -> stiffer vessels -> higher SBP
    - Higher Reflection Index (diastolic/systolic ratio) & wider FWHM -> higher vascular resistance -> higher DBP
    - Higher heart rate -> modest elevation in both SBP and DBP
    """
    z_bpm = _z_score(final_bpm, mean=72.0, std=15.0)
    z_crest = _z_score(features.get("crest_time_ratio"), mean=0.22, std=0.05)
    z_upslope = _z_score(features.get("vpg_max_upslope"), mean=7.5, std=2.0)
    z_ri = _z_score(features.get("diastolic_to_systolic_ratio"), mean=0.45, std=0.15)
    z_delta_t = _z_score(features.get("peak_to_peak_time_sec"), mean=0.24, std=0.06)
    z_pw50 = _z_score(features.get("pulse_width_50_ratio"), mean=0.38, std=0.08)
    z_apg_ba = _z_score(features.get("apg_b_over_a"), mean=-0.75, std=0.25)

    raw_sbp = (
        118.0
        + 5.5 * z_bpm
        - 5.0 * z_crest
        + 4.0 * z_upslope
        + 6.5 * z_apg_ba
        - 5.5 * z_delta_t
        + 2.5 * z_ri
    )
    raw_dbp = (
        76.0
        + 3.5 * z_bpm
        + 4.5 * z_ri
        + 4.5 * z_pw50
        + 2.5 * z_apg_ba
        - 2.0 * z_delta_t
    )

    raw_sbp = float(np.clip(raw_sbp, 85.0, 185.0))
    raw_dbp = float(np.clip(raw_dbp, 50.0, 115.0))
    if raw_sbp - raw_dbp < 20.0:
        raw_sbp = min(185.0, raw_dbp + 20.0)
        if raw_sbp - raw_dbp < 20.0:
            raw_dbp = raw_sbp - 20.0

    return raw_sbp, raw_dbp


def estimate_raw_bp(final_bpm: float, features: dict) -> tuple[float, float]:
    """Use trained LightGBM model if available; otherwise fall back to heuristic formula."""
    ml_pred = predict_raw_bp_ml(final_bpm, features)
    if ml_pred is not None:
        return ml_pred
    return estimate_raw_bp_heuristic(final_bpm, features)


def _unavailable_response(reason: str, morphology_sqi: float | None = None) -> dict:
    return {
        "status": LOW_SIGNAL_STATUS,
        "available": False,
        "sbp": None,
        "dbp": None,
        "raw_sbp": None,
        "raw_dbp": None,
        "pulse_pressure": None,
        "mean_arterial_pressure": None,
        "calibrated": False,
        "calibration_offset": None,
        "morphology_sqi": round(float(morphology_sqi), 3) if morphology_sqi is not None else None,
        "reason": reason,
        "experimental": True,
        "disclaimer": EXPERIMENTAL_DISCLAIMER,
    }


def estimate_blood_pressure(
    final_bpm: float,
    confidence: str,
    detected_beats: int,
    fps: float,
    features: dict | None,
    calibration: dict | None = None,
) -> dict:
    """Estimate experimental SBP/DBP with confidence/SQI gating and optional cuff calibration."""
    cal = validate_calibration(calibration)
    sqi = features.get("morphology_sqi") if features else None

    # Signal quality & confidence gates
    if features and float(features.get("motion_fraction") or 0.0) > MAX_MOTION_FRACTION:
        pct = int(round(100 * float(features["motion_fraction"])))
        return _unavailable_response(
            f"Too much finger movement ({pct}% of the recording). Rest your hand on a table "
            "and keep your fingertip still with light pressure.",
            morphology_sqi=sqi,
        )
    if confidence == "Low":
        return _unavailable_response(
            "Heart rate signal confidence is low; hold finger still for a cleaner pulse wave.",
            morphology_sqi=sqi,
        )
    if fps < MIN_FPS_FOR_BP:
        return _unavailable_response(
            f"Frame rate ({fps:.1f} FPS) is too low for pulse morphology analysis.",
            morphology_sqi=sqi,
        )
    if detected_beats < MIN_DETECTED_BEATS:
        return _unavailable_response(
            "Too few clean heartbeats detected to estimate blood pressure.",
            morphology_sqi=sqi,
        )
    if not features or features.get("valid_morphology_beats", 0) < MIN_VALID_MORPH_BEATS:
        return _unavailable_response(
            "Not enough clean pulse cycles to extract reliable waveform morphology.",
            morphology_sqi=sqi,
        )
    if sqi is None or float(sqi) < MIN_MORPHOLOGY_SQI:
        return _unavailable_response(
            "Pulse waveform shape is too inconsistent or noisy for blood pressure estimation.",
            morphology_sqi=sqi,
        )

    required_core = ("crest_time_ratio", "pulse_width_50_ratio", "vpg_max_upslope")
    if any(features.get(k) is None for k in required_core):
        return _unavailable_response(
            "Key pulse morphology features could not be extracted cleanly.",
            morphology_sqi=sqi,
        )

    ml_pred = predict_raw_bp_ml(final_bpm, features)
    if ml_pred is not None:
        raw_sbp, raw_dbp = ml_pred
        model_source = "ml_lightgbm"
    else:
        raw_sbp, raw_dbp = estimate_raw_bp_heuristic(final_bpm, features)
        model_source = "heuristic_fallback"

    calibrated = False
    offset_dict = None
    sbp = raw_sbp
    dbp = raw_dbp

    if cal is not None:
        if cal["mode"] == "cuff":
            off_s = float(np.clip(cal["cuff_sbp"] - raw_sbp, -MAX_APPLIED_OFFSET, MAX_APPLIED_OFFSET))
            off_d = float(np.clip(cal["cuff_dbp"] - raw_dbp, -MAX_APPLIED_OFFSET, MAX_APPLIED_OFFSET))
        else:
            off_s = float(np.clip(cal["offset_sbp"], -MAX_APPLIED_OFFSET, MAX_APPLIED_OFFSET))
            off_d = float(np.clip(cal["offset_dbp"], -MAX_APPLIED_OFFSET, MAX_APPLIED_OFFSET))

        sbp = raw_sbp + off_s
        dbp = raw_dbp + off_d
        calibrated = True
        offset_dict = {
            "sbp": round(off_s, 1),
            "dbp": round(off_d, 1),
        }

    sbp = float(np.clip(sbp, CUFF_SBP_MIN, CUFF_SBP_MAX))
    dbp = float(np.clip(dbp, CUFF_DBP_MIN, 140.0))
    if sbp - dbp < 15.0:
        sbp = min(CUFF_SBP_MAX, dbp + 15.0)
        if sbp - dbp < 15.0:
            dbp = sbp - 15.0

    sbp_int = int(round(sbp))
    dbp_int = int(round(dbp))
    pulse_pressure = sbp_int - dbp_int
    map_val = int(round(dbp_int + pulse_pressure / 3.0))

    return {
        "status": "Calibrated Estimate" if calibrated else "Estimated",
        "available": True,
        "sbp": sbp_int,
        "dbp": dbp_int,
        "raw_sbp": round(raw_sbp, 1),
        "raw_dbp": round(raw_dbp, 1),
        "pulse_pressure": pulse_pressure,
        "mean_arterial_pressure": map_val,
        "calibrated": calibrated,
        "calibration_offset": offset_dict,
        "morphology_sqi": round(float(sqi), 3),
        "model_source": model_source,
        "reason": None,
        "experimental": True,
        "disclaimer": EXPERIMENTAL_DISCLAIMER,
    }
