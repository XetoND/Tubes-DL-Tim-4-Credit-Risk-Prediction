from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "give_me_some_credit.xlsx"
SAMPLE_BATCH_PATH = DATA_DIR / "sample_batch_input.csv"
PROCESSED_SCALED_DIR = DATA_DIR / "processed" / "scaled"
PROCESSED_UNSCALED_DIR = DATA_DIR / "processed" / "unscaled"

MODELS_DIR = ROOT_DIR / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = ROOT_DIR / "reports"
EDA_FIGURES_DIR = REPORTS_DIR / "figures" / "eda"
BASELINE_FIGURES_DIR = REPORTS_DIR / "figures" / "baseline"
EVAL_FIGURES_DIR = REPORTS_DIR / "figures" / "evaluation"
RESULTS_DIR = REPORTS_DIR / "results"
EVAL_SUMMARY_PATH = RESULTS_DIR / "evaluation_summary.json"

TARGET_COL = "target"
RANDOM_SEEDS = [42, 100, 2026]

# Pemetaan nama kolom asli Excel -> nama kolom internal
EXCEL_TO_SHORT_COL = {
    "Serious Dlq in 2yrs": "target",
    "Revolving Utilization Of Unsecured Lines": "utilization",
    "age": "age",
    "Number Of Time 30-59 Days Past Due Not Worse": "late_30_59",
    "Debt Ratio": "debt_ratio",
    "Monthly Income": "monthly_income",
    "Number Of Open Credit Lines And Loans": "open_credit_lines",
    "Number Of Times 90 Days Late": "late_90",
    "Number Real Estate Loans Or Lines": "real_estate_loans",
    "Number Of Time 60-89 Days Past Due Not Worse": "late_60_89",
    "Number Of Dependents": "dependents",
}

RAW_FEATURE_COLS = [
    "utilization",
    "age",
    "late_30_59",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "late_90",
    "real_estate_loans",
    "late_60_89",
    "dependents",
]

# Metadata UI untuk form Streamlit (bersumber dari sheet Keterangan Excel)
FEATURE_UI_SPEC = {
    "utilization": {
        "label": "Rasio Pemakaian Limit Kredit (Utilization)",
        "help": "Saldo kartu kredit & pinjaman tanpa agunan dibagi total limit (contoh: 0.35 = 35%).",
        "dtype": "float",
        "min": 0.0,
        "max": 5.0,
        "default": 0.15,
        "step": 0.01,
    },
    "age": {
        "label": "Usia Peminjam (Tahun)",
        "help": "Umur peminjam dalam tahun (minimal 18 tahun).",
        "dtype": "int",
        "min": 18,
        "max": 100,
        "default": 42,
        "step": 1,
    },
    "late_30_59": {
        "label": "Frekuensi Telat 30–59 Hari (2 Tahun Terakhir)",
        "help": "Berapa kali menunggak 30–59 hari (tidak lebih parah) dalam 2 tahun terakhir.",
        "dtype": "int",
        "min": 0,
        "max": 20,
        "default": 0,
        "step": 1,
    },
    "debt_ratio": {
        "label": "Rasio Utang terhadap Pendapatan (Debt Ratio)",
        "help": "Total cicilan bulanan & biaya hidup dibagi pendapatan kotor bulanan.",
        "dtype": "float",
        "min": 0.0,
        "max": 5000.0,
        "default": 0.35,
        "step": 0.05,
    },
    "monthly_income": {
        "label": "Pendapatan Bulanan (USD)",
        "help": "Pendapatan kotor bulanan; kosongkan (centang tidak diketahui) jika data tidak tersedia.",
        "dtype": "float",
        "min": 0.0,
        "max": 100000.0,
        "default": 5400.0,
        "step": 100.0,
    },
    "open_credit_lines": {
        "label": "Jumlah Kredit & Pinjaman Aktif",
        "help": "Total fasilitas pinjaman dan kartu kredit yang masih terbuka.",
        "dtype": "int",
        "min": 0,
        "max": 60,
        "default": 8,
        "step": 1,
    },
    "late_90": {
        "label": "Frekuensi Telat ≥ 90 Hari",
        "help": "Berapa kali menunggak 90 hari atau lebih.",
        "dtype": "int",
        "min": 0,
        "max": 20,
        "default": 0,
        "step": 1,
    },
    "real_estate_loans": {
        "label": "Jumlah Pinjaman Properti / KPR",
        "help": "Jumlah kredit pemilikan rumah (KPR) atau pinjaman beragun properti.",
        "dtype": "int",
        "min": 0,
        "max": 20,
        "default": 1,
        "step": 1,
    },
    "late_60_89": {
        "label": "Frekuensi Telat 60–89 Hari (2 Tahun Terakhir)",
        "help": "Berapa kali menunggak 60–89 hari (tidak lebih parah) dalam 2 tahun terakhir.",
        "dtype": "int",
        "min": 0,
        "max": 20,
        "default": 0,
        "step": 1,
    },
    "dependents": {
        "label": "Jumlah Tanggungan",
        "help": "Jumlah anggota keluarga yang menjadi tanggungan (tidak termasuk diri sendiri).",
        "dtype": "int",
        "min": 0,
        "max": 15,
        "default": 1,
        "step": 1,
    },
}

SAMPLE_PROFILES = {
    "Nasabah Risiko Rendah (Contoh)": {
        "utilization": 0.12,
        "age": 48,
        "late_30_59": 0,
        "debt_ratio": 0.25,
        "monthly_income": 8500.0,
        "open_credit_lines": 7,
        "late_90": 0,
        "real_estate_loans": 1,
        "late_60_89": 0,
        "dependents": 1,
    },
    "Nasabah Risiko Tinggi (Contoh)": {
        "utilization": 0.96,
        "age": 29,
        "late_30_59": 3,
        "debt_ratio": 1.45,
        "monthly_income": 2400.0,
        "open_credit_lines": 12,
        "late_90": 2,
        "real_estate_loans": 0,
        "late_60_89": 1,
        "dependents": 3,
    },
}

EDA_FIGURES_SPEC = [
    (
        "01_distribusi_target.png",
        "Ketimpangan kelas target (93,32% aman vs 6,68% gagal bayar)",
        "Dari 150.000 observasi awal, hanya 10.026 debitur mengalami tunggakan berat dalam 2 tahun (rasio 14:1).",
    ),
    (
        "02_histogram_fitur.png",
        "Distribusi 10 fitur numerik hingga persentil ke-99",
        "Sebagian besar fitur pemakaian kredit, rasio utang, dan riwayat tunggakan miring tajam ke kanan.",
    ),
    (
        "03_boxplot_outlier.png",
        "Sebaran nilai ekstrem pada utilization, debt_ratio, dan monthly_income",
        "Skala symlog memperlihatkan ekor outlier tinggi yang memengaruhi model berbasis gradien jika tidak dibatasi.",
    ),
    (
        "04_korelasi.png",
        "Matriks korelasi Pearson antarvariabel mentah",
        "Tiga kolom tunggakan berkorelasi sangat tinggi (0,984 sampai 0,993) terutama karena kode anomali 96 dan 98.",
    ),
    (
        "05_gagal_bayar_per_umur.png",
        "Persentase gagal bayar berdasarkan kelompok usia",
        "Kelompok usia muda menunjukkan proporsi gagal bayar lebih tinggi dibandingkan kelompok usia di atas 55 tahun.",
    ),
    (
        "06_gagal_bayar_vs_keterlambatan.png",
        "Hubungan frekuensi keterlambatan dengan tingkat gagal bayar",
        "Kenaikan jumlah tunggakan pada rentang 30-59, 60-89, dan >=90 hari diikuti lonjakan risiko gagal bayar.",
    ),
    (
        "07_gagal_bayar_per_income.png",
        "Tingkat gagal bayar per kuintil pendapatan bulanan",
        "Debitur pada kuintil pendapatan rendah mencatat risiko gagal bayar lebih tinggi; 19,82% baris tidak mencantumkan pendapatan.",
    ),
    (
        "08_sebelum_sesudah_capping.png",
        "Perbandingan distribusi utilization sebelum dan sesudah capping (persentil 1%-99%)",
        "Pembatasan outlier dihitung eksklusif dari data train (batas atas utilization 1,0952) untuk mencegah kebocoran data.",
    ),
]

BASELINE_FIGURES_SPEC = [
    (
        "feature_importance.png",
        "Peringkat kepentingan fitur pada model Baseline XGBoost",
        "Riwayat telat >= 90 hari (0,271), pemakaian limit kredit (0,214), dan telat 30-59 hari (0,165) menjadi fitur paling dominan.",
    ),
    (
        "learning_curve_model_final.png",
        "Kurva PR-AUC pelatihan vs validasi pada XGBoost final",
        "Early stopping berhenti di iterasi terbaik ke-591 (592 pohon) untuk mencegah overfitting pada data latih.",
    ),
    (
        "pemilihan_threshold.png",
        "Kalibrasi ambang klasifikasi pada validation set (XGBoost)",
        "Ambang 0,48 dipilih karena menghasilkan F1-Score validasi tertinggi (0,4533) pada distribusi kelas tidak seimbang.",
    ),
    (
        "arsitektur_baseline.png",
        "Skema arsitektur ensemble XGBoost (592 pohon, max_depth 3)",
        "Setiap pohon memperbaiki residual log-odds pohon sebelumnya sebelum diubah ke probabilitas melalui fungsi sigmoid.",
    ),
    (
        "learning_curve_model_awal.png",
        "Kurva PR-AUC model awal XGBoost sebelum tuning",
        "Konfigurasi awal mencapai PR-AUC validasi 0,4104 pada iterasi ke-205 sebelum ditingkatkan ke 0,4114 lewat grid search.",
    ),
]

EVAL_FIGURES_SPEC = [
    (
        "kurva_roc_pr_perbandingan.png",
        "Kurva ROC dan Precision-Recall perbandingan XGBoost vs MLP pada data uji",
        "Pada seed 42 (22.409 sampel uji), XGBoost mencatat ROC-AUC 0,8664 (PR-AUC 0,4113) dan MLP mencatat ROC-AUC 0,8641 (PR-AUC 0,4011).",
    ),
    (
        "confusion_matrix_perbandingan.png",
        "Confusion Matrix perbandingan XGBoost vs MLP pada data uji (seed 42)",
        "MLP menghasilkan False Positive lebih rendah (952 vs 1.120, Precision lebih tinggi), sedangkan XGBoost menangkap True Positive lebih banyak (787 vs 717, Recall lebih tinggi).",
    ),
]

