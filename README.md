# Sistem Prediksi Risiko Gagal Bayar Kredit Berbasis Deep Learning (Give Me Some Credit)

Proyek Tugas Besar mata kuliah **Deep Learning** berupa perancangan, evaluasi, dan integrasi model Deep Learning untuk studi kasus bisnis **deteksi dini risiko gagal bayar kredit (*credit default risk*) dalam 2 tahun ke depan**.

- **Prototipe Web Live (Streamlit):** [https://kelompok4-tubesdl.streamlit.app/](https://kelompok4-tubesdl.streamlit.app/)
- **Repositori GitHub:** [https://github.com/XetoND/Tubes-DL-Tim-4-Credit-Risk-Prediction](https://github.com/XetoND/Tubes-DL-Tim-4-Credit-Risk-Prediction)

---

## 1. Deskripsi Masalah Bisnis & Dataset

- **Masalah Bisnis:** Lembaga pembiayaan menghadapi kerugian signifikan akibat debitur yang mengalami tunggakan berat (*serious delinquency* ≥ 90 hari). Sistem penilaian risiko dini diperlukan untuk membantu analis kredit mengambil keputusan persetujuan dan mitigasi risiko secara cepat dan terukur.
- **Dataset:** *Give Me Some Credit* ([`data/raw/give_me_some_credit.xlsx`](data/raw/give_me_some_credit.xlsx)), terdiri dari **150.000 baris** dengan **10 fitur input** dan **1 target biner** (`Serious Dlq in 2yrs`: `0` = aman, `1` = gagal bayar).
- **Karakteristik Data:**
  - *Class imbalance* tinggi: **93,32% aman** vs **6,68% gagal bayar** (rasio ~14 : 1).
  - Setelah *cleaning* (hapus 609 duplikat & 1 baris `age <= 0`): **149.390 baris**.
  - Split *stratified* (**70% / 15% / 15%**, `random_state=42`):
    - **Train:** 104.572 baris (6,70% gagal bayar)
    - **Validation:** 22.409 baris (6,70% gagal bayar)
    - **Test:** 22.409 baris (6,70% gagal bayar)
  - Total fitur akhir setelah *feature engineering* (flag anomali kode `96/98`, flag missing `monthly_income` & `dependents`, capping persentil 1%–99% dari train, imputasi median dari train, dan *one-hot encoding* `age_group`): **18 fitur**.

---

## 2. Pembagian Peran Tim

| No | Peran | Anggota | Ruang Lingkup Utama |
|---|---|---|---|
| 1 | Data Engineer | Ratu | EDA, cleaning, imputasi, capping, encoding, scaling, split train/val/test |
| 2 | Model Engineer 1 | Clara | Pengembangan model baseline (XGBoost, 5 seed, threshold kalibrasi 0,48) |
| 3 | Model Engineer 2 | Alvin | Pengembangan model usulan Deep Learning (MLP PyTorch 18-64-32-1, 5 seed, threshold kalibrasi 0,79) |
| 4 | Evaluator | Muti | Evaluasi metrik lintas 5 seed (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC), kurva ROC/PR, Confusion Matrix, & analisis galat |
| 5 | System Engineer | Seto | Struktur repositori GitHub, modul inference & cek reproducibility, prototipe web Streamlit, `README.md`, release `v1.0` |

---

## 3. Struktur Repositori

```text
Tubes-DL-Tim-4-Credit-Risk-Prediction/
├── .streamlit/config.toml                    # Tema Editorial Finansial bawaan Streamlit
├── data/
│   ├── raw/
│   │   └── give_me_some_credit.xlsx          # Dataset asli (150.000 baris)
│   ├── sample_batch_input.csv                # 20 baris sampel nyata dari test set untuk demo batch
│   └── processed/
│       ├── scaled/                           # train/val/test.csv (18 fitur scaled, utk MLP)
│       └── unscaled/                         # train/val/test_unscaled.csv (18 fitur unscaled, utk XGBoost)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb            # EDA & preprocessing reproducible (Ratu)
│   ├── 02_baseline_model.ipynb               # Pelatihan model baseline XGBoost (Clara)
│   ├── 03_proposed_mlp.ipynb                 # Pelatihan model usulan MLP PyTorch (Alvin)
│   └── 04_evaluation_error_analysis.ipynb    # Evaluasi 5 seed, kurva ROC/PR, CM & analisis galat (Muti)
├── src/
│   ├── config.py                             # Path, skema 10 fitur mentah & 18 fitur olahan
│   ├── preprocessing.py                      # Pipeline inference 100% identik dengan training
│   ├── mlp_model.py                          # Definisi arsitektur PyTorch CreditMLP (18-64-32-1)
│   └── predictor.py                          # Loader XGBoost & PyTorch MLP + kalibrasi ambang & latensi (ms)
├── models/
│   ├── preprocessor.joblib                   # Artefak cap_bounds, medians, StandardScaler, 18 feature_cols
│   ├── xgb_baseline.json                     # Model baseline XGBoost final (Clara)
│   ├── xgb_baseline_config.json              # Konfigurasi & threshold kalibrasi XGBoost (0,48)
│   ├── mlp_model.pt                          # Bobot model usulan MLP PyTorch final (Alvin)
│   ├── mlp_config.json                       # Konfigurasi & threshold kalibrasi MLP (0,7896)
│   ├── model_metadata.json                   # Metadata serving terpadu & ringkasan metrik
│   └── README.md                             # Dokumentasi artefak model
├── app/
│   └── streamlit_app.py                      # Prototipe aplikasi web Streamlit (Terang/Gelap, 4 tab)
├── reports/
│   ├── figures/
│   │   ├── eda/                              # 8 grafik hasil EDA (PNG)
│   │   ├── baseline/                         # 5 grafik training, arsitektur, threshold & feature importance XGBoost
│   │   └── evaluation/                       # Kurva ROC/PR & Confusion Matrix perbandingan XGBoost vs MLP
│   └── results/
│       ├── baseline/                         # Hasil tuning & prediksi test 5 seed XGBoost
│       ├── mlp/                              # Hasil per seed, prediksi test & Tabel 3-4 MLP
│       ├── evaluation/                       # tabel4_evaluasi_lengkap.csv (5 seed)
│       └── evaluation_summary.json           # Ringkasan evaluasi terstruktur yang dibaca otomatis oleh Streamlit
├── tests/
│   └── test_reproducibility.py               # Pengujian otomatis konsistensi data, scaler & inference
├── CONTRIBUTING.md                           # Alur kerja Git & panduan kolaborasi tim
├── requirements.txt                          # Dependensi runtime Streamlit (PyTorch CPU)
├── requirements-notebooks.txt                # Dependensi tambahan khusus notebook (EDA, SMOTE, SHAP)
└── README.md
```

---

## 4. Cara Menjalankan Proyek (Reproducibility)

### a. Setup Environment
Disarankan menggunakan **Python 3.11 / 3.12**:

```bash
git clone https://github.com/XetoND/Tubes-DL-Tim-4-Credit-Risk-Prediction.git
cd Tubes-DL-Tim-4-Credit-Risk-Prediction

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# Dependensi aplikasi Streamlit (ringan, memakai PyTorch CPU di Linux)
pip install -r requirements.txt

# (Opsional) Tambahkan dependensi khusus notebook (EDA, SMOTE, SHAP)
pip install -r requirements-notebooks.txt
```

### b. Verifikasi Reproducibility Data & Pipeline
Jalankan skrip audit otomatis untuk memastikan seluruh 6 CSV, `models/preprocessor.joblib`, dan `src/preprocessing.py` konsisten 100% (nol *training-serving skew*):

```bash
python tests/test_reproducibility.py
```

### c. Menjalankan Urutan Notebook
1. `notebooks/01_eda_preprocessing.ipynb`: menghasilkan `data/processed/*`, `models/preprocessor.joblib`, dan `reports/figures/eda/*.png`.
2. `notebooks/02_baseline_model.ipynb`: melatih model baseline XGBoost (5 seed) dan menyimpan artefak ke `models/` serta `reports/`.
3. `notebooks/03_proposed_mlp.ipynb`: melatih model usulan MLP PyTorch (5 seed) dan menyimpan artefak ke `models/` serta `reports/`.
4. `notebooks/04_evaluation_error_analysis.ipynb`: mengevaluasi perbandingan model pada `test` set lintas 5 seed, *Confusion Matrix*, kurva ROC/PR, dan analisis galat (*False Negative* / *False Positive*), serta mengekspor tabel metrik dan grafik evaluasi ke `reports/`.

### d. Menjalankan Prototipe Web (Streamlit)
```bash
streamlit run app/streamlit_app.py
```

---

## 5. Hasil Evaluasi Model

Protokol evaluasi: pengujian pada data `test` yang identik (22.409 sampel; 20.908 aman dan 1.501 gagal bayar), dilaporkan sebagai **rerata ± simpangan baku dari 5 random seed (`42, 7, 123, 2024, 99`)**.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Kompleksitas | Inferensi (ms) |
|---|---|---|---|---|---|---|---|---|
| Baseline: XGBoost *(Clara)* | `0.9162 ± 0.0031` | `0.4048 ± 0.0120` | `0.5288 ± 0.0162` | `0.4582 ± 0.0024` | `0.8664 ± 0.0001` | `0.4117 ± 0.0006` | 592 pohon / 4.688 daun | `2.911` |
| Model Usulan: MLP PyTorch *(Alvin)* | `0.9195 ± 0.0025` | `0.4163 ± 0.0106` | `0.4983 ± 0.0148` | `0.4534 ± 0.0019` | `0.8642 ± 0.0001` | `0.4014 ± 0.0010` | 3.521 param (0,0035 M) | `0.098` |

**Ringkasan perbandingan (seed 42 & lintas 5 seed):**
- **MLP PyTorch (Model Usulan)** unggul pada **Accuracy** (`0,9195` vs `0,9162`), **Precision** (`0,4163` vs `0,4048`, lebih sedikit *False Positive*: `952` vs `1.120`), ukuran bobot jauh lebih ringkas (`20 KB` vs `755 KB`), dan **waktu inferensi ~30x lebih cepat** (`0,098 ms` vs `2,911 ms`).
- **XGBoost (Baseline)** sedikit unggul pada **Recall** (`0,5288` vs `0,4983`, *True Positive* `787` vs `717`), **F1-Score** (`0,4582` vs `0,4534`), **ROC-AUC** (`0,8664` vs `0,8642`), dan **PR-AUC** (`0,4117` vs `0,4014`).

Detail evaluasi lengkap, kurva ROC/PR (`reports/figures/evaluation/kurva_roc_pr_perbandingan.png`), Confusion Matrix (`reports/figures/evaluation/confusion_matrix_perbandingan.png`), dan analisis galat *False Negative* / *False Positive* tersedia di `notebooks/04_evaluation_error_analysis.ipynb`.

---

## 6. Prototipe Sistem & Demo

- **Aplikasi Web Live (Streamlit Community Cloud):** [https://kelompok4-tubesdl.streamlit.app/](https://kelompok4-tubesdl.streamlit.app/)
- **Status saat ini:** Model baseline (`models/xgb_baseline.json`) dan model usulan (`models/mlp_model.pt`) sudah terintegrasi penuh dengan `models/preprocessor.joblib` pada antarmuka Streamlit (`app/streamlit_app.py`) dengan 4 tab (*Simulasi Nasabah*, *Analisis Portofolio*, *Evaluasi & Data*, serta *Detail Sistem*), ringkasan sinyal risiko profil input, dan toggle tema Terang/Gelap.
- **Video Demo Sistem:** *(Tautan akan ditambahkan pada release `v1.0`)*
- **Tangkapan Layar Prototipe:** *(Akan ditambahkan di `reports/figures/` pada finalisasi laporan)*
