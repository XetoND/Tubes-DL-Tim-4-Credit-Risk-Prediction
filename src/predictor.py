from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_METADATA_PATH, MODELS_DIR, PREPROCESSOR_PATH
from src.preprocessing import CreditPreprocessor


@dataclass
class PredictionResult:
    probabilities: np.ndarray
    labels: np.ndarray
    risk_tiers: list[str]
    model_name: str
    is_demo: bool
    threshold: float
    inference_ms: float


def classify_risk_tier(prob: float) -> str:
    if prob < 0.25:
        return "Rendah"
    if prob < 0.55:
        return "Sedang"
    return "Tinggi"


def _heuristic_demo_proba(X_unscaled: pd.DataFrame) -> np.ndarray:
    """Skor demo sementara sebelum file model final dari Clara & Alvin tersedia."""
    logit = (
        -3.2
        + 1.45 * X_unscaled["utilization"].to_numpy(dtype=float)
        + 0.75 * X_unscaled["late_30_59"].to_numpy(dtype=float)
        + 1.15 * X_unscaled["late_60_89"].to_numpy(dtype=float)
        + 1.60 * X_unscaled["late_90"].to_numpy(dtype=float)
        + 2.10 * X_unscaled["late_anomaly"].to_numpy(dtype=float)
        - 0.025 * (X_unscaled["age"].to_numpy(dtype=float) - 45.0)
        + 0.12 * X_unscaled["dependents"].to_numpy(dtype=float)
        - 0.00005 * (X_unscaled["monthly_income"].to_numpy(dtype=float) - 5400.0)
    )
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))


class CreditRiskPredictor:
    """Loader plug-and-play untuk model Baseline (Clara) & MLP Usulan (Alvin)."""

    def __init__(
        self,
        models_dir: Path | str = MODELS_DIR,
        preprocessor_path: Path | str = PREPROCESSOR_PATH,
    ):
        self.models_dir = Path(models_dir)
        self.preprocessor = CreditPreprocessor.load(preprocessor_path)
        self.metadata = self._load_metadata()
        self._cache: dict[str, tuple[str, Any, bool]] = {}

    def _load_metadata(self) -> dict[str, Any]:
        meta_path = self.models_dir / MODEL_METADATA_PATH.name
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def available_models(self) -> dict[str, dict[str, Any]]:
        """Deteksi file model yang sudah tersedia di folder models/."""
        baseline_candidates = [
            self.models_dir / "baseline_model.joblib",
            self.models_dir / "baseline_model.pkl",
            self.models_dir / "baseline_model.json",
        ]
        mlp_candidates = [
            self.models_dir / "mlp_model.keras",
            self.models_dir / "mlp_model.h5",
            self.models_dir / "mlp_model.pt",
            self.models_dir / "mlp_model.joblib",
        ]
        baseline_file = next((p for p in baseline_candidates if p.exists()), None)
        mlp_file = next((p for p in mlp_candidates if p.exists()), None)

        return {
            "proposed": {
                "ready": mlp_file is not None,
                "path": mlp_file,
                "name": self.metadata.get("proposed", {}).get("name", "MLP (Model Usulan)"),
                "requires_scaling": bool(
                    self.metadata.get("proposed", {}).get("requires_scaling", True)
                ),
                "threshold": float(self.metadata.get("proposed", {}).get("threshold", 0.50)),
            },
            "baseline": {
                "ready": baseline_file is not None,
                "path": baseline_file,
                "name": self.metadata.get("baseline", {}).get("name", "Baseline (XGBoost / LogReg)"),
                "requires_scaling": bool(
                    self.metadata.get("baseline", {}).get(
                        "requires_scaling",
                        baseline_file is not None and baseline_file.suffix != ".json",
                    )
                ),
                "threshold": float(self.metadata.get("baseline", {}).get("threshold", 0.50)),
            },
        }

    def _load_model(self, slot: str) -> tuple[str, Any, bool]:
        if slot in self._cache:
            return self._cache[slot]

        info = self.available_models()[slot]
        path: Path | None = info["path"]
        if path is None:
            return ("demo", None, False)

        suffix = path.suffix.lower()
        if suffix in (".joblib", ".pkl"):
            model = joblib.load(path)
            # Deteksi otomatis apakah estimator berbasis tree (XGBoost) atau scaled
            cls_name = type(model).__name__.lower()
            default_scaled = "xgb" not in cls_name and "forest" not in cls_name and "tree" not in cls_name
            requires_scaling = bool(
                self.metadata.get(slot, {}).get("requires_scaling", default_scaled)
            )
            loaded = ("sklearn", model, requires_scaling)
        elif suffix == ".json":
            import xgboost as xgb

            booster = xgb.XGBClassifier()
            booster.load_model(str(path))
            loaded = ("xgb", booster, False)
        elif suffix in (".keras", ".h5"):
            import tensorflow as tf

            model = tf.keras.models.load_model(str(path))
            loaded = ("keras", model, True)
        elif suffix == ".pt":
            import torch

            model = torch.jit.load(str(path), map_location="cpu")
            model.eval()
            loaded = ("torch", model, True)
        else:
            raise ValueError(f"Format file model belum didukung: {path.name}")

        self._cache[slot] = loaded
        return loaded

    def predict(
        self,
        raw_input: pd.DataFrame | Mapping[str, Any],
        slot: str = "proposed",
        threshold: float | None = None,
    ) -> PredictionResult:
        """Prediksi probabilitas gagal bayar & ukur latensi inferensi (ms)."""
        info = self.available_models()[slot]
        th = float(info["threshold"] if threshold is None else threshold)
        kind, model, requires_scaling = self._load_model(slot)

        t0 = time.perf_counter()
        if kind == "demo":
            X = self.preprocessor.transform(raw_input, scaled=False)
            probs = _heuristic_demo_proba(X)
            model_name = f"{info['name']} [Mode Demo]"
            is_demo = True
        else:
            X = self.preprocessor.transform(raw_input, scaled=requires_scaling)
            if kind in ("sklearn", "xgb"):
                probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
            elif kind == "keras":
                raw_pred = model.predict(X.to_numpy(dtype=np.float32), verbose=0)
                probs = np.asarray(raw_pred, dtype=float).reshape(-1)
            elif kind == "torch":
                import torch

                with torch.no_grad():
                    tensor = torch.tensor(X.to_numpy(dtype=np.float32))
                    out = model(tensor)
                    if out.min() < 0.0 or out.max() > 1.0:
                        out = torch.sigmoid(out)
                    probs = out.cpu().numpy().reshape(-1).astype(float)
            else:
                raise RuntimeError(f"Tipe model tidak dikenal: {kind}")
            model_name = info["name"]
            is_demo = False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        labels = (probs >= th).astype(int)
        tiers = [classify_risk_tier(float(p)) for p in probs]
        return PredictionResult(
            probabilities=probs,
            labels=labels,
            risk_tiers=tiers,
            model_name=model_name,
            is_demo=is_demo,
            threshold=th,
            inference_ms=elapsed_ms,
        )
