import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import SAMPLE_PROFILES
from src.predictor import CreditRiskPredictor

st.set_page_config(
    page_title="Credit Default Risk — Prototype",
    page_icon="💳",
    layout="wide",
)

st.title("Sistem Deteksi Dini Risiko Gagal Bayar Kredit")
st.caption("Kerangka prototipe Streamlit (System Engineer — Seto). Siap integrasi model Baseline & MLP.")

predictor = CreditRiskPredictor()
models_status = predictor.available_models()

col1, col2, col3 = st.columns(3)
col1.metric("Preprocessor", "Aktif (18 fitur)")
col2.metric("Model Baseline", "Siap" if models_status["baseline"]["ready"] else "Menunggu Clara")
col3.metric("Model Usulan (MLP)", "Siap" if models_status["proposed"]["ready"] else "Menunggu Alvin")

st.info(
    "Halaman ini adalah kerangka awal untuk memverifikasi jalannya environment & modul `src/`. "
    "Antarmuka lengkap (Form Nasabah, Batch CSV, Dashboard Evaluasi) dapat dibangun di file ini."
)

sample_name = st.selectbox("Uji cepat profil contoh:", list(SAMPLE_PROFILES.keys()))
res = predictor.predict(SAMPLE_PROFILES[sample_name], slot="proposed")
st.write(
    {
        "model": res.model_name,
        "probabilitas_gagal_bayar": round(float(res.probabilities[0]), 4),
        "kategori_risiko": res.risk_tiers[0],
        "waktu_inferensi_ms": round(res.inference_ms, 2),
    }
)
