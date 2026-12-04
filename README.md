# Sistem Prediksi Risiko Gagal Bayar Kredit Berbasis Deep Learning (Give Me Some Credit)

Proyek Tugas Besar mata kuliah **Deep Learning** berupa perancangan, evaluasi, dan integrasi model Deep Learning untuk studi kasus bisnis **deteksi dini risiko gagal bayar kredit (*credit default risk*) dalam 2 tahun ke depan**.

---

## 1. Deskripsi Masalah Bisnis & Dataset

- **Masalah Bisnis:** Lembaga pembiayaan menghadapi kerugian signifikan akibat debitur yang mengalami tunggakan berat (*serious delinquency* ≥ 90 hari). Sistem penilaian risiko dini diperlukan untuk membantu analis kredit mengambil keputusan persetujuan dan mitigasi risiko secara cepat dan terukur.
- **Dataset:** *Give Me Some Credit* ([`data/raw/give_me_some_credit.xlsx`](data/raw/give_me_some_credit.xlsx)) — **150.000 baris** dengan **10 fitur input** dan **1 target biner** (`Serious Dlq in 2yrs`: `0` = aman, `1` = gagal bayar).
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
| 2 | Model Engineer 1 | Clara | Pengembangan model baseline (XGBoost / Logistic Regression) |
| 3 | Model Engineer 2 | Alvin | Pengembangan model usulan Deep Learning (ANN / MLP) |
| 4 | Evaluator | Muti | Evaluasi metrik (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC), studi ablasi, analisis galat & explainability (SHAP) |
| 5 | System Engineer | Seto | Struktur repositori GitHub, modul inference & cek reproducibility, prototipe web Streamlit, `README.md`, release `v1.0` |

---

## 3. Struktur Repositori

```text
credit-risk-dl/
├── data/
│   ├── raw/
│   │   └── give_me_some_credit.xlsx          # Dataset asli
│   └── processed/
│       ├── scaled/                           # train/val/test.csv (18 fitur scaled, utk MLP / LogReg)
│       └── unscaled/                         # train/val/test_unscaled.csv (18 fitur unscaled, utk XGBoost)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb            # EDA & preprocessing reproducible (Ratu)
│   ├── 02_baseline_model.ipynb               # Pelatihan model baseline (Clara)
│   ├── 03_proposed_mlp.ipynb                 # Pelatihan model usulan MLP (Alvin)
│   └── 04_evaluation_error_analysis.ipynb    # Evaluasi, ablasi, & analisis galat (Muti)
├── src/
│   ├── config.py                             # Path, skema 10 fitur mentah & 18 fitur olahan
│   ├── preprocessing.py                      # Pipeline inference 100% identik dengan training
│   └── predictor.py                          # Loader model plug-and-play + pengukuran latensi (ms)
├── models/
│   ├── preprocessor.joblib                   # Artefak cap_bounds, medians, StandardScaler, feature_cols
│   └── README.md                             # Kontrak format & nama file model untuk tim
├── app/
│   └── streamlit_app.py                      # Prototipe aplikasi web Streamlit
├── reports/
│   ├── figures/eda/                          # 8 grafik hasil EDA (PNG)
│   └── results/                              # Ringkasan metrik evaluasi (JSON/CSV)
├── tests/
│   └── test_reproducibility.py               # Pengujian otomatis konsistensi data, scaler & inference
├── CONTRIBUTING.md                           # Alur kerja Git & panduan kolaborasi tim
├── requirements.txt                          # Daftar dependensi Python
└── README.md
```

---

## 4. Cara Menjalankan Proyek (Reproducibility)

### a. Setup Environment
Disarankan menggunakan **Python 3.11 / 3.12**:

```bash
git clone https://github.com/XetoND/Tubes-DL-Tim-4-Credit-Risk-Prediction.git
cd credit-risk-dl

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### b. Verifikasi Reproducibility Data & Pipeline
Jalankan skrip audit otomatis untuk memastikan seluruh 6 CSV, `models/preprocessor.joblib`, dan `src/preprocessing.py` konsisten 100% (nol *training-serving skew*):

```bash
python tests/test_reproducibility.py
```

### c. Menjalankan Urutan Notebook
1. `notebooks/01_eda_preprocessing.ipynb` — menghasilkan `data/processed/*`, `models/preprocessor.joblib`, dan `reports/figures/eda/*.png`.
2. `notebooks/02_baseline_model.ipynb` — melatih model baseline (≥ 3 seed) dan menyimpan artefak ke `models/`.
3. `notebooks/03_proposed_mlp.ipynb` — melatih model usulan MLP (≥ 3 seed) dan menyimpan artefak ke `models/`.
4. `notebooks/04_evaluation_error_analysis.ipynb` — mengevaluasi perbandingan model pada `test` set, studi ablasi, *confusion matrix*, dan SHAP, lalu menyimpan hasil ke `reports/results/`.

### d. Menjalankan Prototipe Web (Streamlit)
```bash
streamlit run app/streamlit_app.py
```

---

## 5. Hasil Evaluasi Model *(Akan Diperbarui Setelah Tahap Evaluasi Selesai)*

Protokol evaluasi: pengujian pada data `test` yang identik (22.409 sampel), dilaporkan sebagai **rerata ± simpangan baku dari ≥ 3 random seed (`42, 100, 2026`)**.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Parameter | Inferensi (ms) |
|---|---|---|---|---|---|---|---|
| Baseline *(Clara)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Model Usulan — MLP *(Alvin)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 6. Prototipe Sistem & Demo

- **Status saat ini:** Fondasi struktur repo, modul `src/preprocessing.py`, `src/predictor.py`, dan verifikasi reproducibility sudah aktif. Antarmuka prototipe Streamlit siap diintegrasikan secara *plug-and-play* begitu model baseline & MLP tersedia di folder `models/`.
- **Video Demo Sistem:** *(Tautan akan ditambahkan pada release `v1.0`)*
- **Tangkapan Layar Prototipe:** *(Akan ditambahkan di `reports/figures/` setelah integrasi model final)*
