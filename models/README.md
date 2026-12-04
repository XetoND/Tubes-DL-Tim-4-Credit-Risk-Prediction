# Kontrak Artefak Model (`models/`)

Agar prototipe Streamlit (`app/streamlit_app.py`) dan modul inference (`src/predictor.py`) dapat langsung memuat model secara *plug-and-play* tanpa mengubah kode UI, simpan file hasil pelatihan dengan konvensi berikut:

## 1. Preprocessor (Sudah Tersedia)
- **File:** `models/preprocessor.joblib`
- **Isi:** dictionary berisi `cap_bounds`, `medians`, `age_bins`, `age_labels`, `scaler`, `scale_cols`, `feature_cols` (**18 fitur**), dan `random_state`.

## 2. Model Baseline — Clara (Model Engineer 1)
- **File:** `models/baseline_model.joblib` *(gunakan `joblib.dump(model, "../models/baseline_model.joblib")`)*
  - Alternatif khusus XGBoost native: `models/baseline_model.json` (`model.save_model(...)`)
- **Input yang diharapkan:**
  - Jika **XGBoost / Tree-based:** 18 fitur **unscaled** (`data/processed/unscaled/*.csv`)
  - Jika **Logistic Regression:** 18 fitur **scaled** (`data/processed/scaled/*.csv`)
- **Output:** mendukung `predict_proba(X)[:, 1]` (probabilitas gagal bayar kelas `1`).

## 3. Model Usulan (ANN / MLP) — Alvin (Model Engineer 2)
- **File (pilih salah satu sesuai framework):**
  - Keras / TensorFlow: `models/mlp_model.keras` *(disarankan, gunakan `model.save("../models/mlp_model.keras")`)*
  - PyTorch: `models/mlp_model.pt` *(simpan TorchScript `torch.jit.save` atau sertakan definisi arsitektur di `src/`)*
  - Scikit-learn `MLPClassifier`: `models/mlp_model.joblib`
- **Input yang diharapkan:** 18 fitur **scaled** (`data/processed/scaled/*.csv`), urutan kolom persis seperti `preprocessor.joblib["feature_cols"]`.
- **Output:** probabilitas gagal bayar rentang `[0.0, 1.0]`.

## 4. Metadata & Hasil Evaluasi (Opsional tapi Sangat Disarankan)
Simpan ringkasan konfigurasi & metrik final ke `models/model_metadata.json` (bisa dibuat oleh Clara, Alvin, atau Muti):

```json
{
  "baseline": {
    "name": "XGBoost",
    "requires_scaling": false,
    "threshold": 0.50,
    "metrics": {
      "accuracy": null,
      "precision": null,
      "recall": null,
      "f1_score": null,
      "roc_auc": null,
      "inference_ms": null
    }
  },
  "proposed": {
    "name": "MLP (Deep Learning)",
    "requires_scaling": true,
    "threshold": 0.50,
    "metrics": {
      "accuracy": null,
      "precision": null,
      "recall": null,
      "f1_score": null,
      "roc_auc": null,
      "inference_ms": null
    }
  }
}
```
