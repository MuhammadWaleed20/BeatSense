"""
Drop-in helper for ppg_engine.py: predict SBP/DBP with the trained bp_model.joblib.

Runtime needs (add to requirements.txt when you integrate):
    lightgbm
    joblib

Usage inside analyze_signal(), after ppg_features is computed:
    ml_bp = predict_bp({"final_bpm": final_bpm, **ppg_features})
"""

import math
import os
from functools import lru_cache

import joblib
import numpy as np

BP_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bp_model.joblib")


@lru_cache(maxsize=1)
def _load_bp_bundle():
    if not os.path.exists(BP_MODEL_PATH):
        return None
    return joblib.load(BP_MODEL_PATH)


def predict_bp(features_dict: dict) -> dict | None:
    """
    Predict uncalibrated SBP/DBP (mmHg) from final_bpm + ppg_features.

    Returns None if the model file is missing, so callers can fall back to the
    heuristic estimator. Missing features are passed as NaN (LightGBM handles them).
    """
    bundle = _load_bp_bundle()
    if bundle is None:
        return None

    row = []
    for name in bundle["features"]:
        v = features_dict.get(name)
        try:
            v = float(v)
            row.append(v if math.isfinite(v) else np.nan)
        except (TypeError, ValueError):
            row.append(np.nan)
    X = np.array([row], dtype=np.float64)

    sbp = float(bundle["sbp_model"].predict(X)[0])
    dbp = float(bundle["dbp_model"].predict(X)[0])

    # Keep outputs inside the range seen in training and physiologically ordered
    lo_s, hi_s = bundle["label_range"]["sbp"]
    lo_d, hi_d = bundle["label_range"]["dbp"]
    sbp = float(np.clip(sbp, lo_s, hi_s))
    dbp = float(np.clip(dbp, lo_d, hi_d))
    if sbp - dbp < 20.0:
        sbp = dbp + 20.0

    return {
        "sbp": round(sbp, 1),
        "dbp": round(dbp, 1),
        "model_version": bundle.get("version"),
    }
