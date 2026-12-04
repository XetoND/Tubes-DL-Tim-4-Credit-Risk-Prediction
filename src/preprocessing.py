from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.config import EXCEL_TO_SHORT_COL, PREPROCESSOR_PATH, RAW_FEATURE_COLS


class CreditPreprocessor:
    """Pipeline preprocessing inference yang identik 100% dengan 01_eda_preprocessing.ipynb."""

    def __init__(self, artifact: dict[str, Any]):
        self.artifact = artifact
        self.num_cols: list[str] = list(artifact.get("num_cols", RAW_FEATURE_COLS))
        self.late_cols: list[str] = list(
            artifact.get("late_cols", ["late_30_59", "late_90", "late_60_89"])
        )
        self.cap_bounds: dict[str, tuple[float, float]] = artifact["cap_bounds"]
        self.medians: dict[str, float] = artifact["medians"]
        self.age_bins: list[float] = list(artifact.get("age_bins", [0, 25, 35, 45, 55, 65, 200]))
        self.age_labels: list[str] = list(
            artifact.get("age_labels", ["<=25", "26-35", "36-45", "46-55", "56-65", ">65"])
        )
        self.use_age_group: bool = bool(artifact.get("use_age_group", True))
        self.add_missing_flags: bool = bool(artifact.get("add_missing_flags", True))
        self.scaler = artifact["scaler"]
        self.scale_cols: list[str] = list(artifact["scale_cols"])
        self.feature_cols: list[str] = list(artifact["feature_cols"])

        if len(self.feature_cols) != len(set(self.feature_cols)):
            raise ValueError(
                "preprocessor.joblib mengandung kolom fitur duplikat. "
                "Jalankan ulang notebooks/01_eda_preprocessing.ipynb."
            )

    @classmethod
    def load(cls, path: Path | str = PREPROCESSOR_PATH) -> "CreditPreprocessor":
        artifact = joblib.load(path)
        return cls(artifact)

    def normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out = out.rename(columns={k: v for k, v in EXCEL_TO_SHORT_COL.items() if k in out.columns})
        missing = [c for c in self.num_cols if c not in out.columns]
        if missing:
            raise ValueError(f"Kolom input mentah belum lengkap: {missing}")
        return out[self.num_cols].copy()

    def transform(
        self,
        data: pd.DataFrame | Mapping[str, Any],
        scaled: bool = True,
    ) -> pd.DataFrame:
        """Ubah 10 fitur mentah menjadi 18 fitur siap model (scaled atau unscaled)."""
        if isinstance(data, Mapping):
            df = pd.DataFrame([dict(data)])
        else:
            df = data.copy()

        df = self.normalize_columns(df)
        for c in self.num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        # 1. Penanda anomali kode 96 / 98 pada kolom keterlambatan
        df["late_anomaly"] = df[self.late_cols].isin([96, 98]).any(axis=1).astype(int)
        for c in self.late_cols:
            df.loc[df[c].isin([96, 98]), c] = np.nan

        # 2. Penanda missing sebelum imputasi
        if self.add_missing_flags:
            df["income_missing"] = df["monthly_income"].isna().astype(int)
            df["dependents_missing"] = df["dependents"].isna().astype(int)

        # 3. Imputasi median (dari train) + capping persentil 1%-99% (dari train)
        for c in self.num_cols:
            df[c] = df[c].fillna(self.medians[c])
        for c, (lo, hi) in self.cap_bounds.items():
            df[c] = df[c].clip(lo, hi)

        # 4. One-hot encoding age_group (kategori acuan <=25 dibuang)
        if self.use_age_group:
            df["age_group"] = pd.cut(df["age"], bins=self.age_bins, labels=self.age_labels)
            df = pd.get_dummies(df, columns=["age_group"], prefix="age_group", dtype=int)

        # Pastikan urutan & jumlah tepat 18 fitur
        df = df.reindex(columns=self.feature_cols, fill_value=0)

        # 5. StandardScaler untuk model berbasis gradien (MLP / Logistic Regression)
        if scaled:
            df = df.copy()
            df[self.scale_cols] = self.scaler.transform(df[self.scale_cols])

        return df
