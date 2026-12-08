from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.config import EVAL_SUMMARY_PATH, MODEL_METADATA_PATH, MODELS_DIR, PREPROCESSOR_PATH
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


def classify_risk_tier(prob: float, threshold: float = 0.50) -> str:
    """Klasifikasi risiko selaras dengan ambang kalibrasi tiap model."""
    caution_cut = threshold * 0.55
    if prob < caution_cut:
        return "Rendah"
    if prob < threshold:
        return "Sedang"
    return "Tinggi"


def credit_action_for_tier(tier: str) -> tuple[str, str]:
    if tier == "Rendah":
        return (
            "Layak Disetujui",
            "Probabilitas tunggakan berada di bawah ambang waspada. Lanjutkan verifikasi dokumen standar.",
        )
    if tier == "Sedang":
        return (
            "Tinjauan Manual Analis",
            "Profil risiko berada di area perbatasan. Periksa ulang kapasitas cicilan, riwayat tunggakan, atau syarat agunan.",
        )
    return (
        "Mitigasi Risiko atau Tolak",
        "Probabilitas mencapai atau melampaui ambang gagal bayar. Pertimbangkan penolakan, penurunan limit, atau agunan tambahan.",
    )


def extract_risk_signals(
    raw_input: Mapping[str, Any],
    medians: Mapping[str, float],
) -> list[tuple[str, str]]:
    """Susun daftar sinyal faktual dari input nasabah untuk membantu keputusan analis.

    Mengembalikan tuple (level, teks) dengan level 'high', 'med', atau 'low'.
    """
    signals: list[tuple[str, str]] = []

    late_90 = int(raw_input.get("late_90") or 0)
    late_60 = int(raw_input.get("late_60_89") or 0)
    late_30 = int(raw_input.get("late_30_59") or 0)
    util = float(raw_input.get("utilization") or 0.0)
    debt = float(raw_input.get("debt_ratio") or 0.0)
    age = int(raw_input.get("age") or 0)
    inc = raw_input.get("monthly_income")
    dep = raw_input.get("dependents")

    if late_90 >= 1:
        signals.append(("high", f"Tunggakan >= 90 hari tercatat {late_90} kali dalam 2 tahun terakhir."))
    if late_60 >= 1 or late_30 >= 2:
        signals.append(
            ("high", f"Riwayat keterlambatan berulang: {late_30}x (30-59 hari) dan {late_60}x (60-89 hari).")
        )
    elif late_30 == 1:
        signals.append(("med", "Tercatat 1 kali keterlambatan ringan (30-59 hari)."))
    else:
        if late_90 == 0:
            signals.append(("low", "Tidak ada riwayat keterlambatan pembayaran dalam 2 tahun terakhir."))

    if util >= 0.80:
        signals.append(("high", f"Pemakaian limit kredit tinggi ({util * 100:.1f}% dari total limit)."))
    elif util >= 0.45:
        signals.append(("med", f"Pemakaian limit kredit menengah ({util * 100:.1f}% dari total limit)."))
    else:
        signals.append(("low", f"Pemakaian limit kredit terkendali ({util * 100:.1f}% dari total limit)."))

    med_debt = float(medians.get("debt_ratio", 0.37))
    if debt >= 1.0:
        signals.append(("high", f"Rasio utang terhadap pendapatan tinggi ({debt:.2f} vs median {med_debt:.2f})."))
    elif debt > med_debt * 1.5:
        signals.append(("med", f"Rasio utang di atas median portofolio ({debt:.2f} vs median {med_debt:.2f})."))
    else:
        signals.append(("low", f"Rasio utang berada di kisaran sehat ({debt:.2f} vs median {med_debt:.2f})."))

    if inc is None:
        med_inc = float(medians.get("monthly_income", 5400.0))
        signals.append(("med", f"Pendapatan bulanan tidak dicantumkan (diimputasi median {med_inc:,.0f} USD)."))
    if dep is None:
        signals.append(("med", "Jumlah tanggungan tidak dicantumkan (diimputasi median 0)."))
    if age < 26:
        signals.append(("med", f"Kelompok usia muda ({age} tahun) memiliki tingkat gagal bayar historis lebih tinggi."))

    return signals[:4]


def load_evaluation_summary() -> dict[str, Any] | None:
    """Baca metrik evaluasi final dari reports/results/ atau models/ jika sudah tersedia."""
    for path in (EVAL_SUMMARY_PATH, MODEL_METADATA_PATH):
        if path.exists():
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data:
                return data
    return None


def _heuristic_demo_proba(X_unscaled: pd.DataFrame) -> np.ndarray:
    """Skor fallback sementara bila file model belum tersedia di folder models/."""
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
    """Loader plug-and-play untuk model Baseline (XGBoost) dan Model Usulan (PyTorch MLP)."""

    def __init__(
        self,
        models_dir: Path | str = MODELS_DIR,
        preprocessor_path: Path | str = PREPROCESSOR_PATH,
    ):
        self.models_dir = Path(models_dir)
        self.preprocessor = CreditPreprocessor.load(preprocessor_path)
        self.metadata = self._load_metadata()
        self._cache: dict[str, tuple[str, Any, bool, dict[str, Any]]] = {}

    def _load_metadata(self) -> dict[str, Any]:
        meta_path = self.models_dir / MODEL_METADATA_PATH.name
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _load_json_if_exists(self, filename: str) -> dict[str, Any]:
        p = self.models_dir / filename
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def available_models(self) -> dict[str, dict[str, Any]]:
        """Deteksi file model yang tersedia di folder models/ beserta threshold kalibrasinya."""
        baseline_candidates = [
            self.models_dir / "xgb_baseline.json",
            self.models_dir / "baseline_model.json",
            self.models_dir / "baseline_model.joblib",
            self.models_dir / "baseline_model.pkl",
        ]
        mlp_candidates = [
            self.models_dir / "mlp_model.pt",
            self.models_dir / "mlp_model.keras",
            self.models_dir / "mlp_model.h5",
            self.models_dir / "mlp_model.joblib",
        ]
        baseline_file = next((p for p in baseline_candidates if p.exists()), None)
        mlp_file = next((p for p in mlp_candidates if p.exists()), None)

        xgb_cfg = self._load_json_if_exists("xgb_baseline_config.json")
        mlp_cfg = self._load_json_if_exists("mlp_config.json")

        base_meta = self.metadata.get("baseline", {})
        mlp_meta = self.metadata.get("proposed", {})

        base_thr = float(base_meta.get("threshold", xgb_cfg.get("threshold", 0.50)))
        mlp_thr = float(mlp_meta.get("threshold", mlp_cfg.get("threshold", 0.50)))

        return {
            "proposed": {
                "ready": mlp_file is not None,
                "path": mlp_file,
                "name": mlp_meta.get("name", "MLP PyTorch (Model Usulan)"),
                "requires_scaling": bool(mlp_meta.get("requires_scaling", True)),
                "threshold": mlp_thr,
            },
            "baseline": {
                "ready": baseline_file is not None,
                "path": baseline_file,
                "name": base_meta.get("name", "XGBoost (Baseline)"),
                "requires_scaling": bool(
                    base_meta.get(
                        "requires_scaling",
                        baseline_file is not None and baseline_file.suffix != ".json",
                    )
                ),
                "threshold": base_thr,
            },
        }

    def default_threshold(self, slot: str) -> float:
        return float(self.available_models()[slot]["threshold"])

    def _load_model(self, slot: str) -> tuple[str, Any, bool, dict[str, Any]]:
        if slot in self._cache:
            return self._cache[slot]

        info = self.available_models()[slot]
        path: Path | None = info["path"]
        if path is None:
            return ("demo", None, False, {})

        suffix = path.suffix.lower()
        extra: dict[str, Any] = {}

        if suffix in (".joblib", ".pkl"):
            model = joblib.load(path)
            cls_name = type(model).__name__.lower()
            default_scaled = "xgb" not in cls_name and "forest" not in cls_name and "tree" not in cls_name
            requires_scaling = bool(
                self.metadata.get(slot, {}).get("requires_scaling", default_scaled)
            )
            loaded = ("sklearn", model, requires_scaling, extra)
        elif suffix == ".json":
            import xgboost as xgb

            booster = xgb.XGBClassifier()
            booster.load_model(str(path))
            xgb_cfg = self._load_json_if_exists("xgb_baseline_config.json")
            if "best_iteration" in xgb_cfg:
                extra["best_iteration"] = int(xgb_cfg["best_iteration"])
            loaded = ("xgb", booster, False, extra)
        elif suffix in (".keras", ".h5"):
            import tensorflow as tf

            model = tf.keras.models.load_model(str(path))
            loaded = ("keras", model, True, extra)
        elif suffix == ".pt":
            from src.mlp_model import load_mlp_checkpoint

            cfg_path = self.models_dir / "mlp_config.json"
            try:
                model = load_mlp_checkpoint(path, cfg_path if cfg_path.exists() else None)
            except Exception:
                import torch

                model = torch.jit.load(str(path), map_location="cpu")
                model.eval()
            loaded = ("torch", model, True, extra)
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
        """Prediksi probabilitas gagal bayar dan ukur latensi inferensi (ms)."""
        info = self.available_models()[slot]
        th = float(info["threshold"] if threshold is None else threshold)
        kind, model, requires_scaling, extra = self._load_model(slot)

        t0 = time.perf_counter()
        if kind == "demo":
            X = self.preprocessor.transform(raw_input, scaled=False)
            probs = _heuristic_demo_proba(X)
            model_name = f"{info['name']} [Mode Demo]"
            is_demo = True
        else:
            X = self.preprocessor.transform(raw_input, scaled=requires_scaling)
            if kind == "sklearn":
                probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
            elif kind == "xgb":
                # Pakai jumlah pohon sampai best_iteration agar konsisten dengan konfigurasi pelatihan
                if "best_iteration" in extra:
                    raw_p = model.predict_proba(
                        X, iteration_range=(0, extra["best_iteration"] + 1)
                    )[:, 1]
                else:
                    raw_p = model.predict_proba(X)[:, 1]
                probs = np.asarray(raw_p, dtype=float)
            elif kind == "keras":
                raw_pred = model.predict(X.to_numpy(dtype=np.float32), verbose=0)
                probs = np.asarray(raw_pred, dtype=float).reshape(-1)
            elif kind == "torch":
                import torch

                with torch.no_grad():
                    tensor = torch.tensor(X.to_numpy(dtype=np.float32))
                    logits = model(tensor)
                    probs_t = torch.sigmoid(logits)
                    probs = probs_t.cpu().numpy().reshape(-1).astype(float)
            else:
                raise RuntimeError(f"Tipe model tidak dikenal: {kind}")
            model_name = info["name"]
            is_demo = False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        labels = (probs >= th).astype(int)
        tiers = [classify_risk_tier(float(p), threshold=th) for p in probs]
        return PredictionResult(
            probabilities=probs,
            labels=labels,
            risk_tiers=tiers,
            model_name=model_name,
            is_demo=is_demo,
            threshold=th,
            inference_ms=elapsed_ms,
        )
