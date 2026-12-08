"""Audit otomatis reproducibility: cek 6 CSV, preprocessor.joblib, zero training-serving skew, dan predictor."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    EDA_FIGURES_DIR,
    PREPROCESSOR_PATH,
    PROCESSED_SCALED_DIR,
    PROCESSED_UNSCALED_DIR,
    RAW_DATA_PATH,
    TARGET_COL,
)
from src.predictor import CreditRiskPredictor
from src.preprocessing import CreditPreprocessor


def check_processed_csvs(prep: CreditPreprocessor) -> None:
    expected = {
        PROCESSED_SCALED_DIR / "train.csv": (104572, 19),
        PROCESSED_SCALED_DIR / "val.csv": (22409, 19),
        PROCESSED_SCALED_DIR / "test.csv": (22409, 19),
        PROCESSED_UNSCALED_DIR / "train_unscaled.csv": (104572, 19),
        PROCESSED_UNSCALED_DIR / "val_unscaled.csv": (22409, 19),
        PROCESSED_UNSCALED_DIR / "test_unscaled.csv": (22409, 19),
    }
    expected_header = prep.feature_cols + [TARGET_COL]

    for path, exp_shape in expected.items():
        assert path.exists(), f"File tidak ditemukan: {path}"
        with open(path, encoding="utf-8") as f:
            hdr = next(csv.reader(f))
        assert hdr == expected_header, f"Header tidak cocok pada {path.name}"
        df = pd.read_csv(path)
        assert df.shape == exp_shape, f"Shape {path.name} = {df.shape}, ekspektasi {exp_shape}"
        assert int(df.isna().sum().sum()) == 0, f"Terdapat NaN pada {path.name}"
    print("[PASS] 6 CSV split valid (18 fitur unik + target, 0 NaN, shape konsisten).")


def check_capping_and_scaler(prep: CreditPreprocessor) -> None:
    tr_u = pd.read_csv(PROCESSED_UNSCALED_DIR / "train_unscaled.csv")
    tr_s = pd.read_csv(PROCESSED_SCALED_DIR / "train.csv")

    lo_age, hi_age = prep.cap_bounds["age"]
    assert tr_u["age"].min() == lo_age and tr_u["age"].max() == hi_age, (
        f"Age tidak ter-cap sesuai cap_bounds ({lo_age}, {hi_age})"
    )

    mean_diff = np.max(np.abs(tr_u[prep.scale_cols].mean().to_numpy() - prep.scaler.mean_))
    assert mean_diff < 1e-10, f"Scaler mean tidak konsisten: diff={mean_diff}"

    scaled_mean = tr_s[prep.scale_cols].mean().abs().max()
    scaled_std_err = (tr_s[prep.scale_cols].std(ddof=0) - 1.0).abs().max()
    assert scaled_mean < 1e-10 and scaled_std_err < 1e-10, "Scaling train belum ~N(0, 1)."
    print("[PASS] Capping age [24, 87] & StandardScaler konsisten hingga presisi mesin.")


def check_zero_training_serving_skew(prep: CreditPreprocessor) -> None:
    """Buktikan src/preprocessing.py menghasilkan angka identik dengan test_unscaled.csv & test.csv."""
    raw = pd.read_excel(RAW_DATA_PATH)
    raw.columns = [TARGET_COL] + prep.num_cols
    raw = raw.drop_duplicates().reset_index(drop=True)
    raw = raw[raw["age"] > 0].reset_index(drop=True)

    X = raw.drop(columns=[TARGET_COL])
    y = raw[TARGET_COL]
    _, X_test_raw, _, _ = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

    # Uji 500 baris sampel test mentah lewat CreditPreprocessor
    sample_raw = X_test_raw.iloc[:500].reset_index(drop=True)
    served_unscaled = prep.transform(sample_raw, scaled=False)
    served_scaled = prep.transform(sample_raw, scaled=True)

    ref_unscaled = pd.read_csv(PROCESSED_UNSCALED_DIR / "test_unscaled.csv", nrows=500)[prep.feature_cols]
    ref_scaled = pd.read_csv(PROCESSED_SCALED_DIR / "test.csv", nrows=500)[prep.feature_cols]

    max_diff_u = np.max(np.abs(served_unscaled.to_numpy(dtype=float) - ref_unscaled.to_numpy(dtype=float)))
    max_diff_s = np.max(np.abs(served_scaled.to_numpy(dtype=float) - ref_scaled.to_numpy(dtype=float)))
    assert max_diff_u < 1e-9, f"Training-serving skew (unscaled): {max_diff_u}"
    assert max_diff_s < 1e-9, f"Training-serving skew (scaled): {max_diff_s}"
    print(f"[PASS] Zero training-serving skew terverifikasi (max diff unscaled={max_diff_u:.2e}, scaled={max_diff_s:.2e}).")


def check_predictor_and_assets() -> None:
    eda_pngs = list(EDA_FIGURES_DIR.glob("*.png"))
    assert len(eda_pngs) == 8, f"Ekspektasi 8 grafik EDA, ditemukan {len(eda_pngs)}"

    predictor = CreditRiskPredictor()
    sample = {
        "utilization": 0.75,
        "age": 35,
        "late_30_59": 2,
        "debt_ratio": 0.85,
        "monthly_income": None,
        "open_credit_lines": 9,
        "late_90": 1,
        "real_estate_loans": 1,
        "late_60_89": 0,
        "dependents": None,
    }
    for slot in ("baseline", "proposed"):
        res = predictor.predict(sample, slot=slot)
        assert not res.is_demo, f"Model '{slot}' masih berjalan pada Mode Demo!"
        assert 0.0 <= float(res.probabilities[0]) <= 1.0
        assert res.inference_ms >= 0.0
        print(
            f"[PASS] CreditRiskPredictor[{slot}] OK (model='{res.model_name}', prob={res.probabilities[0]:.4f}, "
            f"thr={res.threshold:.2f}, tier={res.risk_tiers[0]}, latency={res.inference_ms:.2f} ms)."
        )


def main() -> None:
    assert RAW_DATA_PATH.exists(), f"Dataset mentah tidak ditemukan: {RAW_DATA_PATH}"
    assert PREPROCESSOR_PATH.exists(), f"Preprocessor tidak ditemukan: {PREPROCESSOR_PATH}"

    prep = CreditPreprocessor.load(PREPROCESSOR_PATH)
    assert len(prep.feature_cols) == 18 and len(set(prep.feature_cols)) == 18
    print(f"[PASS] preprocessor.joblib valid ({len(prep.feature_cols)} fitur unik).")

    check_processed_csvs(prep)
    check_capping_and_scaler(prep)
    check_zero_training_serving_skew(prep)
    check_predictor_and_assets()
    print("\nSELURUH CEK REPRODUCIBILITY LOLOS 100%!")


if __name__ == "__main__":
    main()
