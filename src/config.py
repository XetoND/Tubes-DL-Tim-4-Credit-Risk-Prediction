from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "give_me_some_credit.xlsx"
PROCESSED_SCALED_DIR = DATA_DIR / "processed" / "scaled"
PROCESSED_UNSCALED_DIR = DATA_DIR / "processed" / "unscaled"

MODELS_DIR = ROOT_DIR / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = ROOT_DIR / "reports"
EDA_FIGURES_DIR = REPORTS_DIR / "figures" / "eda"
RESULTS_DIR = REPORTS_DIR / "results"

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
