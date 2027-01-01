"""
End-to-end SBP / DBP training pipeline on real, cuff-labelled PPG datasets.

Datasets (both real fingertip PPG with cuff BP labels):
  1. PPG-based BP assessment dataset (Vasquez Salazar et al., 2024)
     https://github.com/sanvsquezsz/PPG-based-BP-assessment
     56 outpatient subjects, 120 s PPG @ 100 Hz.
  2. PPG-BP Database (Liang et al., Sci Data 2018)
     https://figshare.com/articles/dataset/PPG-BP_Database_zip/5459299
     219 subjects, 3 x 2.1 s PPG segments @ 1 kHz.

Every recording is resampled to 30 Hz and passed through the SAME
`analyze_signal()` function the FastAPI app uses, so training features are
identical to production features (no train/serve skew).

Run from the project root:
    .\\.venv\\Scripts\\python.exe ml\\train_bp_model.py
"""

import os
import sys
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import openpyxl
from scipy.signal import find_peaks, resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ppg_engine import analyze_signal  # noqa: E402

warnings.filterwarnings("ignore")

TARGET_FPS = 30.0
WINDOW_SEC = 25.0  # matches the app's 25 s live scan
STEP_SEC = 10.0
SEED = 42

GH_DIR = os.path.join(ROOT, "data", "ppg_gh")
LIANG_DIR = os.path.join(ROOT, "data", "ppg_bp", "Data File")
OUT_PATH = os.path.join(ROOT, "bp_model.joblib")

FEATURES = [
    "final_bpm",
    "crest_time_sec",
    "crest_time_ratio",
    "diastolic_to_systolic_ratio",
    "notch_to_systolic_ratio",
    "peak_to_peak_time_sec",
    "notch_detected_ratio",
    "pulse_width_50_sec",
    "pulse_width_50_ratio",
    "vpg_max_upslope",
    "vpg_min_downslope",
    "apg_b_over_a",
    "apg_max",
    "apg_min",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def orient_peaks_up(ppg: np.ndarray) -> np.ndarray:
    """PPG upstroke is faster than the decay: rising fraction < 0.5 when peaks are up."""
    d = np.diff(ppg)
    rising_frac = float(np.mean(d > 0)) if len(d) else 0.5
    return ppg if rising_frac <= 0.5 else -ppg


def window_features(ppg_30hz: np.ndarray) -> dict | None:
    """Run the production pipeline on one window and apply the production quality gate."""
    red_like = -ppg_30hz  # analyze_signal inverts camera red -> peaks up
    try:
        res = analyze_signal(red_like.tolist(), TARGET_FPS)
    except Exception:
        return None

    feats = res["ppg_features"]
    if (
        res["confidence"] == "Low"
        or res["detected_beats"] < 5
        or feats["valid_morphology_beats"] < 4
        or feats["morphology_sqi"] < 0.65
    ):
        return None

    row = {"final_bpm": res["final_bpm"]}
    for k in FEATURES[1:]:
        v = feats.get(k)
        row[k] = np.nan if v is None else float(v)
    if any(np.isnan(row[k]) for k in ("crest_time_ratio", "pulse_width_50_ratio", "vpg_max_upslope")):
        return None
    return row


# --------------------------------------------------------------------------- #
# Dataset loaders
# --------------------------------------------------------------------------- #
def load_github_dataset():
    wb = openpyxl.load_workbook(os.path.join(GH_DIR, "Datos_Registros_PPG.xlsx"), read_only=True)
    labels = {}
    for r in wb.active.iter_rows(values_only=True):
        if r and isinstance(r[0], str) and r[0].startswith("PPG_subj_"):
            labels[r[0]] = (float(r[5]), float(r[6]))

    rows = []
    for rec, (sbp, dbp) in sorted(labels.items()):
        path = os.path.join(GH_DIR, "Dataset", "PPG_csv", f"{rec}.csv")
        if not os.path.exists(path):
            continue
        sig = np.loadtxt(path, delimiter=",", dtype=np.float64).ravel()
        sig = orient_peaks_up(sig - np.median(sig))
        sig30 = resample_poly(sig, 3, 10)  # 100 Hz -> 30 Hz

        win = int(WINDOW_SEC * TARGET_FPS)
        step = int(STEP_SEC * TARGET_FPS)
        for start in range(0, max(1, len(sig30) - win + 1), step):
            feats = window_features(sig30[start : start + win])
            if feats:
                rows.append({**feats, "subject": f"gh_{rec}", "sbp": sbp, "dbp": dbp})
    return rows


def _trim_foot_to_foot(seg: np.ndarray, fs: float) -> np.ndarray | None:
    """Cut a short segment from its first beat foot to its last beat foot (whole beats only)."""
    feet, _ = find_peaks(-seg, distance=int(0.35 * fs), prominence=0.2 * np.ptp(seg))
    if len(feet) < 2:
        return None
    piece = seg[feet[0] : feet[-1] + 1].astype(np.float64)
    piece -= np.linspace(piece[0], piece[-1], len(piece))  # feet at 0 -> seamless joins
    return piece


def load_liang_dataset():
    wb = openpyxl.load_workbook(os.path.join(LIANG_DIR, "PPG-BP dataset.xlsx"), read_only=True)
    labels = {}
    for r in wb.active.iter_rows(values_only=True):
        if r and isinstance(r[1], (int, float)) and isinstance(r[6], (int, float)):
            labels[int(r[1])] = (float(r[6]), float(r[7]))

    fs = 1000.0
    rows = []
    for sid, (sbp, dbp) in sorted(labels.items()):
        pieces = []
        for k in (1, 2, 3):
            path = os.path.join(LIANG_DIR, "0_subject", f"{sid}_{k}.txt")
            if not os.path.exists(path):
                continue
            seg = np.array(open(path).read().split(), dtype=np.float64)
            seg = orient_peaks_up(seg - np.median(seg))
            piece = _trim_foot_to_foot(seg, fs)
            if piece is not None and len(piece) > 0.5 * fs:
                pieces.append(piece)
        if not pieces:
            continue

        # Whole-beat pieces joined foot-to-foot, repeated to one 25 s scan length
        cycle = np.concatenate(pieces)
        reps = int(np.ceil(WINDOW_SEC * fs / len(cycle)))
        sig = np.tile(cycle, reps)[: int(WINDOW_SEC * fs)]
        sig30 = resample_poly(sig, 3, 100)  # 1 kHz -> 30 Hz

        feats = window_features(sig30)
        if feats:
            rows.append({**feats, "subject": f"liang_{sid}", "sbp": sbp, "dbp": dbp})
    return rows


# --------------------------------------------------------------------------- #
# Training utilities
# --------------------------------------------------------------------------- #
def pick_device() -> str:
    """Use LightGBM GPU build if present; otherwise CPU (these models train in seconds)."""
    try:
        X = np.random.rand(64, 3)
        y = np.random.rand(64)
        lgb.train({"device_type": "gpu", "verbose": -1}, lgb.Dataset(X, y), num_boost_round=1)
        return "gpu"
    except Exception:
        return "cpu"


def lgb_params(device: str) -> dict:
    return {
        "objective": "regression_l1",  # robust to cuff-label noise
        "learning_rate": 0.03,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 8,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "device_type": device,
        "seed": SEED,
        "verbose": -1,
    }


NUM_ROUNDS = 300


def subject_weights(groups: np.ndarray) -> np.ndarray:
    """Each subject contributes equal total weight regardless of window count."""
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def train_pair(X, y_sbp, y_dbp, groups, device):
    w = subject_weights(groups)
    params = lgb_params(device)
    sbp_model = lgb.train(params, lgb.Dataset(X, y_sbp, weight=w, feature_name=FEATURES), NUM_ROUNDS)
    dbp_model = lgb.train(params, lgb.Dataset(X, y_dbp, weight=w, feature_name=FEATURES), NUM_ROUNDS)
    return sbp_model, dbp_model


def group_split(groups: np.ndarray, frac: float, rng: np.random.Generator):
    subjects = np.unique(groups)
    rng.shuffle(subjects)
    n_val = max(1, int(round(frac * len(subjects))))
    val_subj = set(subjects[:n_val])
    val_mask = np.array([g in val_subj for g in groups])
    return ~val_mask, val_mask


def report(name, y_s, p_s, y_d, p_d, b_s, b_d):
    print(f"  {name}")
    print(f"    SBP  MAE {mae(y_s, p_s):6.2f}  RMSE {rmse(y_s, p_s):6.2f}   "
          f"(mean-baseline MAE {mae(y_s, b_s):6.2f}  RMSE {rmse(y_s, b_s):6.2f})")
    print(f"    DBP  MAE {mae(y_d, p_d):6.2f}  RMSE {rmse(y_d, p_d):6.2f}   "
          f"(mean-baseline MAE {mae(y_d, b_d):6.2f}  RMSE {rmse(y_d, b_d):6.2f})")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    print("Extracting features with the production analyze_signal() pipeline @ 30 Hz ...")
    gh_rows = load_github_dataset()
    liang_rows = load_liang_dataset()
    rows = gh_rows + liang_rows

    n_gh = len({r["subject"] for r in gh_rows})
    n_li = len({r["subject"] for r in liang_rows})
    print(f"  GitHub PPG-BP assessment : {len(gh_rows):4d} windows from {n_gh} subjects")
    print(f"  Liang PPG-BP Database    : {len(liang_rows):4d} windows from {n_li} subjects")
    print(f"  Total                    : {len(rows):4d} windows from {n_gh + n_li} subjects "
          f"({time.time() - t0:.1f}s)")

    X = np.array([[r[f] for f in FEATURES] for r in rows], dtype=np.float64)
    y_sbp = np.array([r["sbp"] for r in rows])
    y_dbp = np.array([r["dbp"] for r in rows])
    groups = np.array([r["subject"] for r in rows])

    device = pick_device()
    print(f"\nLightGBM device: {device.upper()}")

    # ---- 1) Subject-level hold-out validation (20% of subjects, zero leakage) ----
    rng = np.random.default_rng(SEED)
    tr, va = group_split(groups, 0.2, rng)
    assert not (set(groups[tr]) & set(groups[va])), "subject leakage!"
    sbp_m, dbp_m = train_pair(X[tr], y_sbp[tr], y_dbp[tr], groups[tr], device)
    p_s, p_d = sbp_m.predict(X[va]), dbp_m.predict(X[va])
    b_s = np.full(va.sum(), np.median(y_sbp[tr]))
    b_d = np.full(va.sum(), np.median(y_dbp[tr]))

    print(f"\nValidation results ({len(set(groups[va]))} unseen subjects, {va.sum()} windows):")
    report("Hold-out split", y_sbp[va], p_s, y_dbp[va], p_d, b_s, b_d)
    holdout = {
        "sbp_mae": mae(y_sbp[va], p_s), "sbp_rmse": rmse(y_sbp[va], p_s),
        "dbp_mae": mae(y_dbp[va], p_d), "dbp_rmse": rmse(y_dbp[va], p_d),
        "baseline_sbp_mae": mae(y_sbp[va], b_s), "baseline_dbp_mae": mae(y_dbp[va], b_d),
        "n_subjects": int(len(set(groups[va]))), "n_windows": int(va.sum()),
    }

    # ---- 2) 5-fold subject-grouped cross-validation (more stable estimate) ----
    subjects = np.unique(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(subjects)
    folds = np.array_split(subjects, 5)
    oof_s = np.zeros(len(y_sbp))
    oof_d = np.zeros(len(y_dbp))
    oof_bs = np.zeros(len(y_sbp))
    oof_bd = np.zeros(len(y_dbp))
    for fold_subj in folds:
        va_m = np.isin(groups, fold_subj)
        tr_m = ~va_m
        s_m, d_m = train_pair(X[tr_m], y_sbp[tr_m], y_dbp[tr_m], groups[tr_m], device)
        oof_s[va_m] = s_m.predict(X[va_m])
        oof_d[va_m] = d_m.predict(X[va_m])
        oof_bs[va_m] = np.median(y_sbp[tr_m])
        oof_bd[va_m] = np.median(y_dbp[tr_m])
    report("5-fold GroupKFold CV (all subjects)", y_sbp, oof_s, y_dbp, oof_d, oof_bs, oof_bd)
    cv = {
        "sbp_mae": mae(y_sbp, oof_s), "sbp_rmse": rmse(y_sbp, oof_s),
        "dbp_mae": mae(y_dbp, oof_d), "dbp_rmse": rmse(y_dbp, oof_d),
        "baseline_sbp_mae": mae(y_sbp, oof_bs), "baseline_dbp_mae": mae(y_dbp, oof_bd),
    }

    # ---- 3) Final models on all subjects -> bp_model.joblib ----
    final_sbp, final_dbp = train_pair(X, y_sbp, y_dbp, groups, device)
    importance = dict(zip(FEATURES, final_sbp.feature_importance("gain").round(1).tolist()))

    bundle = {
        "version": "1.0",
        "sbp_model": final_sbp,
        "dbp_model": final_dbp,
        "features": FEATURES,
        "fps": TARGET_FPS,
        "window_sec": WINDOW_SEC,
        "label_range": {
            "sbp": [float(y_sbp.min()), float(y_sbp.max())],
            "dbp": [float(y_dbp.min()), float(y_dbp.max())],
        },
        "metrics": {"holdout": holdout, "group_cv_5fold": cv},
        "sbp_feature_importance_gain": importance,
        "training_data": {
            "datasets": [
                "PPG-based BP assessment (Vasquez Salazar et al., 2024) - GitHub sanvsquezsz",
                "PPG-BP Database (Liang et al., Sci Data 2018) - Figshare 5459299",
            ],
            "n_subjects": int(len(np.unique(groups))),
            "n_windows": int(len(rows)),
        },
    }
    joblib.dump(bundle, OUT_PATH, compress=3)
    size_kb = os.path.getsize(OUT_PATH) / 1024
    print(f"\nSaved {OUT_PATH} ({size_kb:.1f} KB)")
    print("Top SBP features (gain):",
          sorted(importance.items(), key=lambda kv: -kv[1])[:5])
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
