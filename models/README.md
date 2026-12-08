# Artefak Model Terintegrasi (`models/`)

Seluruh artefak preprocessing, model baseline, dan model usulan sudah terintegrasi dan dibaca otomatis oleh `src/predictor.py` serta `app/streamlit_app.py`.

## 1. Preprocessor (Ratu & Seto)
- **File:** `models/preprocessor.joblib`
- **Isi:** `cap_bounds`, `medians`, `age_bins`, `age_labels`, `scaler` (`StandardScaler`), `scale_cols`, `feature_cols` (**18 fitur unik**), dan `random_state = 42`.

## 2. Model Baseline: XGBoost (Clara)
- **File model:** `models/xgb_baseline.json` (XGBoost JSON, 592 pohon hingga `best_iteration = 591`, `max_depth = 3`, `learning_rate = 0.03`, `min_child_weight = 5`, `scale_pos_weight = 3.73`).
- **Konfigurasi:** `models/xgb_baseline_config.json` (threshold optimal validation set = **`0.48`**, 5 seed: `[42, 7, 123, 2024, 99]`).
- **Input:** 18 fitur **unscaled** (`data/processed/unscaled/*.csv`).

## 3. Model Usulan: MLP PyTorch (Alvin)
- **File bobot:** `models/mlp_model.pt` (PyTorch `state_dict` untuk arsitektur `CreditMLP` di `src/mlp_model.py`: `18 -> 64 -> 32 -> 1`, BatchNorm1d + ReLU + Dropout 0.3, 3.521 parameter).
- **Konfigurasi:** `models/mlp_config.json` (threshold optimal validation set = **`0.7896`**, `pos_weight = 13.9`, 5 seed: `[42, 123, 2024, 7, 99]`).
- **Input:** 18 fitur **scaled** (`data/processed/scaled/*.csv`).

## 4. Metadata & Ringkasan Evaluasi
- **File aktif:** `models/model_metadata.json` menyimpan metadata serving, threshold kalibrasi, serta ringkasan metrik 5-seed MLP (`tabel4_baris_mlp.csv`).
- **Integrasi Muti (Evaluator):** Setelah evaluasi akhir selesai di `notebooks/04_evaluation_error_analysis.ipynb`, simpan ringkasan gabungan Baseline + MLP ke `reports/results/evaluation_summary.json` (format identik dengan `models/model_metadata.json`) agar otomatis tampil pada halaman Evaluasi di Streamlit.
