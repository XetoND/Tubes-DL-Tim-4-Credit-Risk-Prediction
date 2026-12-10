from __future__ import annotations

import base64
import html
import io
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    BASELINE_FIGURES_DIR,
    BASELINE_FIGURES_SPEC,
    EDA_FIGURES_DIR,
    EDA_FIGURES_SPEC,
    EVAL_FIGURES_DIR,
    EVAL_FIGURES_SPEC,
    EVAL_SUMMARY_PATH,
    FEATURE_UI_SPEC,
    MODEL_METADATA_PATH,
    PREPROCESSOR_PATH,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    SAMPLE_BATCH_PATH,
    SAMPLE_PROFILES,
)
from src.predictor import (
    CreditRiskPredictor,
    PredictionResult,
    credit_action_for_tier,
    extract_risk_signals,
    load_evaluation_summary,
)

st.set_page_config(
    page_title="Penilaian Risiko Kredit",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Seluruh pasangan warna sudah diverifikasi >= 4.5:1 (teks) dan >= 3:1 (non-teks) di kedua tema.
PALETTES = {
    "Terang": {
        "bg": "#FAF8F4",
        "surface": "#FFFFFF",
        "surface_alt": "#F2EFE9",
        "ink": "#18181B",
        "ink_muted": "#52525B",
        "border": "#D4CEC3",
        "border_strong": "#716B60",
        "accent": "#0F5132",
        "accent_hover": "#0B3D26",
        "accent_ink": "#FFFFFF",
        "accent_text": "#0F5132",
        "focus": "#0F5132",
        "shadow": "0 2px 10px rgba(24, 24, 27, 0.06)",
        "low_fg": "#0F5132",
        "low_bg": "#E7F4EC",
        "low_bd": "#0F5132",
        "med_fg": "#7C4700",
        "med_bg": "#FEF3DB",
        "med_bd": "#8F5300",
        "high_fg": "#991B1B",
        "high_bg": "#FDECEC",
        "high_bd": "#991B1B",
        "bar_track": "#E4DFD5",
    },
    "Gelap": {
        "bg": "#121413",
        "surface": "#1A1E1C",
        "surface_alt": "#232926",
        "ink": "#F4F2EC",
        "ink_muted": "#B5B0A6",
        "border": "#343C38",
        "border_strong": "#85918A",
        "accent": "#13653F",
        "accent_hover": "#198050",
        "accent_ink": "#FFFFFF",
        "accent_text": "#5DD39E",
        "focus": "#5DD39E",
        "shadow": "0 2px 12px rgba(0, 0, 0, 0.35)",
        "low_fg": "#86EFAC",
        "low_bg": "#0E291C",
        "low_bd": "#34A874",
        "med_fg": "#FCD34D",
        "med_bg": "#2E2108",
        "med_bd": "#D97706",
        "high_fg": "#FCA5A5",
        "high_bg": "#331212",
        "high_bd": "#DC2626",
        "bar_track": "#2F3733",
    },
}

MODEL_OPTIONS = ["Model Usulan: MLP PyTorch", "Model Baseline: XGBoost"]
PRESET_OPTIONS = [
    "Contoh: Risiko Rendah",
    "Contoh: Risiko Tinggi",
    "Nilai Median Data Latih",
]


@st.cache_resource
def get_predictor() -> CreditRiskPredictor:
    return CreditRiskPredictor()


@st.cache_data
def encode_png_with_dimensions(path_str: str) -> tuple[str, int, int]:
    raw = Path(path_str).read_bytes()
    width, height = 800, 500
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", raw[16:24])
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}", int(width), int(height)


def inject_styles(theme_name: str) -> None:
    p = PALETTES[theme_name]
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {{
        --bg: {p["bg"]};
        --surface: {p["surface"]};
        --surface-alt: {p["surface_alt"]};
        --ink: {p["ink"]};
        --ink-muted: {p["ink_muted"]};
        --border: {p["border"]};
        --border-strong: {p["border_strong"]};
        --accent: {p["accent"]};
        --accent-hover: {p["accent_hover"]};
        --accent-ink: {p["accent_ink"]};
        --accent-text: {p["accent_text"]};
        --focus: {p["focus"]};
        --shadow: {p["shadow"]};
        --low-fg: {p["low_fg"]};
        --low-bg: {p["low_bg"]};
        --low-bd: {p["low_bd"]};
        --med-fg: {p["med_fg"]};
        --med-bg: {p["med_bg"]};
        --med-bd: {p["med_bd"]};
        --high-fg: {p["high_fg"]};
        --high-bg: {p["high_bg"]};
        --high-bd: {p["high_bd"]};
        --bar-track: {p["bar_track"]};
        --font-display: 'Newsreader', Georgia, 'Times New Roman', serif;
        --font-sans: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif;
        --font-mono: 'IBM Plex Mono', ui-monospace, Consolas, monospace;
    }}

    *, *::before, *::after {{
        box-sizing: border-box;
    }}

    html, body, .stApp {{
        background-color: var(--bg) !important;
        color: var(--ink) !important;
        font-family: var(--font-sans) !important;
        overflow-x: clip;
    }}

    [data-testid="stHeader"] {{
        background-color: var(--bg) !important;
        border-bottom: 1px solid var(--border);
        height: 3.25rem !important;
    }}

    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] a {{
        color: var(--ink) !important;
    }}

    .block-container,
    [data-testid="stMainBlockContainer"] {{
        max-width: 1220px;
        padding-top: 4.2rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }}

    h1, h2, h3, .ed-title, .ed-decision-title {{
        font-family: var(--font-display) !important;
        color: var(--ink) !important;
        letter-spacing: -0.01em;
    }}

    p, li, label, span, .stMarkdown, .stMarkdown p {{
        color: var(--ink);
    }}

    code, .stMarkdown code, .ed-notice code, .ed-empty-desc code {{
        background-color: var(--surface) !important;
        color: var(--accent-text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 3px !important;
        padding: 0.1rem 0.32rem !important;
        font-family: var(--font-mono) !important;
        font-size: 0.84em !important;
    }}

    [data-testid="stTooltipIcon"] svg,
    [data-testid="stTooltipHoverTarget"] svg {{
        stroke: var(--ink-muted) !important;
        color: var(--ink-muted) !important;
    }}

    a[href], button, summary, select, input[type="checkbox"], input[type="radio"],
    [role="tab"], [data-baseweb="select"] > div, label[data-baseweb="checkbox"],
    label[data-baseweb="radio"] {{
        cursor: pointer !important;
    }}

    button:disabled, input:disabled, select:disabled {{
        cursor: not-allowed !important;
        opacity: 0.6;
    }}

    button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible,
    summary:focus-visible, [role="tab"]:focus-visible, [tabindex]:focus-visible {{
        outline: 2px solid var(--focus) !important;
        outline-offset: 2px !important;
    }}

    .ed-topbar {{
        border-bottom: 2px solid var(--ink);
        padding-bottom: 0.65rem;
        margin-bottom: 0.75rem;
    }}

    .ed-title {{
        font-size: clamp(1.5rem, 2.2vw, 2.0rem) !important;
        font-weight: 600 !important;
        line-height: 1.15 !important;
        margin: 0 0 0.2rem 0 !important;
    }}

    .ed-subtitle {{
        font-size: 0.88rem !important;
        color: var(--ink-muted) !important;
        margin: 0 !important;
        line-height: 1.4 !important;
    }}

    .ed-notice {{
        background: var(--surface-alt);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent-text);
        border-radius: 4px;
        padding: 0.7rem 0.95rem;
        margin-bottom: 0.95rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: var(--ink) !important;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.3rem;
        border-bottom: 1px solid var(--border);
        background: transparent !important;
        flex-wrap: wrap;
        padding-bottom: 0;
        margin-bottom: 1rem;
    }}

    .stTabs [data-baseweb="tab"] {{
        min-height: 44px !important;
        padding: 0.5rem 0.9rem !important;
        background: transparent !important;
        color: var(--ink-muted) !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 4px 4px 0 0 !important;
        white-space: nowrap;
    }}

    .stTabs [data-baseweb="tab"]:hover {{
        color: var(--ink) !important;
        background: var(--surface-alt) !important;
    }}

    .stTabs [aria-selected="true"] {{
        color: var(--accent-text) !important;
        border-bottom: 2px solid var(--accent-text) !important;
        background: transparent !important;
    }}

    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {{
        display: none !important;
    }}

    /* Streamlit 1.45 memberi kind='primaryFormSubmit' pada tombol submit form */
    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {{
        min-height: 44px !important;
        border-radius: 4px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.5rem 0.9rem !important;
        transition: background-color 0.12s ease, border-color 0.12s ease;
    }}

    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primaryFormSubmit"],
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primaryFormSubmit"] {{
        background-color: var(--accent) !important;
        border: 1px solid var(--accent) !important;
        color: var(--accent-ink) !important;
    }}

    .stButton > button[kind="primary"] *,
    .stDownloadButton > button[kind="primary"] *,
    .stFormSubmitButton > button[kind="primary"] *,
    .stFormSubmitButton > button[kind="primaryFormSubmit"] *,
    button[data-testid="stBaseButton-primary"] *,
    button[data-testid="stBaseButton-primaryFormSubmit"] * {{
        color: var(--accent-ink) !important;
    }}

    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
    button[data-testid="stBaseButton-primary"]:hover,
    button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }}

    .stButton > button[kind="secondary"],
    .stDownloadButton > button[kind="secondary"],
    .stFormSubmitButton > button[kind="secondary"],
    .stFormSubmitButton > button[kind="secondaryFormSubmit"],
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="stBaseButton-secondaryFormSubmit"] {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--ink) !important;
    }}

    .stButton > button[kind="secondary"] *,
    .stDownloadButton > button[kind="secondary"] *,
    .stFormSubmitButton > button[kind="secondary"] *,
    .stFormSubmitButton > button[kind="secondaryFormSubmit"] *,
    button[data-testid="stBaseButton-secondary"] *,
    button[data-testid="stBaseButton-secondaryFormSubmit"] * {{
        color: var(--ink) !important;
    }}

    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button[kind="secondary"]:hover,
    .stFormSubmitButton > button[kind="secondary"]:hover,
    .stFormSubmitButton > button[kind="secondaryFormSubmit"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover,
    button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {{
        background-color: var(--surface-alt) !important;
        border-color: var(--accent-text) !important;
    }}

    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {{
        color: var(--ink) !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
    }}

    [data-baseweb="input"],
    [data-baseweb="base-input"] {{
        background-color: var(--surface) !important;
        border-color: var(--border-strong) !important;
        border-radius: 4px !important;
    }}

    [data-baseweb="input"] input,
    [data-baseweb="base-input"] input {{
        color: var(--ink) !important;
        background-color: var(--surface) !important;
        font-family: var(--font-mono) !important;
        min-height: 44px !important;
    }}

    [data-baseweb="input"] input::placeholder,
    [data-baseweb="base-input"] input::placeholder {{
        color: var(--ink-muted) !important;
        opacity: 0.85 !important;
    }}

    /* Sembunyikan teks bantu bahasa Inggris bawaan Streamlit pada kotak input */
    [data-testid="InputInstructions"] {{
        display: none !important;
    }}

    [data-testid="stNumberInput"] button {{
        background-color: var(--surface-alt) !important;
        color: var(--ink) !important;
        border-left: 1px solid var(--border) !important;
        min-width: 44px !important;
        min-height: 44px !important;
    }}

    [data-testid="stNumberInput"] button svg {{
        fill: var(--ink) !important;
    }}

    [data-baseweb="select"] > div {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 4px !important;
        color: var(--ink) !important;
        min-height: 44px !important;
    }}

    [data-baseweb="select"] span,
    [data-baseweb="select"] svg {{
        color: var(--ink) !important;
        fill: var(--ink) !important;
    }}

    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] ul {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
    }}

    [data-baseweb="popover"] [role="option"],
    [data-baseweb="popover"] li {{
        background-color: var(--surface) !important;
        color: var(--ink) !important;
    }}

    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] li:hover,
    [data-baseweb="popover"] [aria-selected="true"] {{
        background-color: var(--surface-alt) !important;
        color: var(--ink) !important;
    }}

    [data-testid="stRadio"] > div {{
        gap: 0.65rem;
    }}

    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label {{
        min-height: 44px;
        display: flex;
        align-items: center;
    }}

    [data-testid="stRadio"] label p,
    [data-testid="stCheckbox"] label p {{
        color: var(--ink) !important;
        font-size: 0.86rem !important;
    }}

    [data-testid="stFileUploaderDropzone"] {{
        background-color: var(--surface) !important;
        border: 1px dashed var(--border-strong) !important;
        border-radius: 4px !important;
        padding: 0.9rem !important;
    }}

    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] p {{
        color: var(--ink) !important;
    }}

    [data-testid="stFileUploaderDropzone"] button {{
        background-color: var(--surface-alt) !important;
        color: var(--ink) !important;
        border: 1px solid var(--border-strong) !important;
        min-height: 44px !important;
    }}

    [data-testid="stExpander"] {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 4px !important;
    }}

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {{
        color: var(--ink) !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        min-height: 44px;
    }}

    [data-testid="stExpander"] svg {{
        fill: var(--ink) !important;
        color: var(--ink) !important;
    }}

    [data-testid="stCaptionContainer"] p {{
        color: var(--ink-muted) !important;
        font-size: 0.83rem !important;
    }}

    [data-testid="stSliderThumbValue"] {{
        color: var(--accent-text) !important;
        font-family: var(--font-mono) !important;
        font-weight: 600 !important;
    }}

    [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"] {{
        color: var(--ink-muted) !important;
    }}

    .ed-group-label {{
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        color: var(--ink-muted) !important;
        border-bottom: 1px solid var(--border);
        padding-bottom: 0.25rem;
        margin: 0.65rem 0 0.55rem 0 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}

    .ed-verdict-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-top: 3px solid var(--accent-text);
        border-radius: 4px;
        padding: 1.2rem 1.25rem;
        box-shadow: var(--shadow);
        margin-bottom: 1rem;
    }}

    .ed-verdict-card.tier-low {{ border-top-color: var(--low-bd); }}
    .ed-verdict-card.tier-med {{ border-top-color: var(--med-bd); }}
    .ed-verdict-card.tier-high {{ border-top-color: var(--high-bd); }}

    .ed-verdict-head {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-bottom: 0.6rem;
    }}

    .ed-decision-title {{
        font-size: clamp(1.2rem, 1.8vw, 1.45rem) !important;
        font-weight: 600 !important;
        line-height: 1.2 !important;
        margin: 0 !important;
    }}

    .ed-prob-row {{
        display: flex;
        align-items: baseline;
        gap: 0.85rem;
        flex-wrap: wrap;
        margin: 0.35rem 0 0.55rem 0;
    }}

    .ed-prob-value {{
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums !important;
        font-size: clamp(2.15rem, 3.4vw, 2.85rem) !important;
        font-weight: 600 !important;
        line-height: 1.05 !important;
        color: var(--ink) !important;
        margin: 0 !important;
    }}

    .ed-prob-meta {{
        font-size: 0.82rem !important;
        color: var(--ink-muted) !important;
        margin: 0 !important;
    }}

    .ed-tier-tag {{
        display: inline-block;
        padding: 0.25rem 0.55rem;
        border-radius: 3px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid currentColor;
        line-height: 1.2;
        white-space: nowrap;
    }}

    .ed-tier-tag.tier-low {{ color: var(--low-fg) !important; background: var(--low-bg); border-color: var(--low-bd); }}
    .ed-tier-tag.tier-med {{ color: var(--med-fg) !important; background: var(--med-bg); border-color: var(--med-bd); }}
    .ed-tier-tag.tier-high {{ color: var(--high-fg) !important; background: var(--high-bg); border-color: var(--high-bd); }}

    .ed-bar-wrap {{
        position: relative;
        height: 11px;
        background: var(--bar-track);
        border-radius: 2px;
        margin: 0.5rem 0 0.4rem 0;
        overflow: visible;
    }}

    .ed-bar-fill {{
        height: 100%;
        border-radius: 2px;
    }}

    .ed-bar-fill.tier-low {{ background: var(--low-bd); }}
    .ed-bar-fill.tier-med {{ background: var(--med-bd); }}
    .ed-bar-fill.tier-high {{ background: var(--high-bd); }}

    .ed-bar-threshold {{
        position: absolute;
        top: -4px;
        bottom: -4px;
        width: 2px;
        background: var(--ink);
    }}

    .ed-bar-legend {{
        display: flex;
        justify-content: space-between;
        font-family: var(--font-mono);
        font-size: 0.76rem;
        color: var(--ink-muted) !important;
        margin-bottom: 0.85rem;
    }}

    .ed-action-desc {{
        font-size: 0.86rem !important;
        color: var(--ink-muted) !important;
        margin: 0 0 0.85rem 0 !important;
        line-height: 1.48 !important;
    }}

    .ed-signal-box {{
        background: var(--surface-alt);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 0.75rem 0.9rem;
    }}

    .ed-signal-heading {{
        font-size: 0.76rem !important;
        font-weight: 700 !important;
        color: var(--ink-muted) !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 0 0 0.5rem 0 !important;
    }}

    .ed-signal-list {{
        list-style: none;
        padding: 0;
        margin: 0;
        display: flex;
        flex-direction: column;
        gap: 0.42rem;
    }}

    .ed-signal-item {{
        display: flex;
        align-items: flex-start;
        gap: 0.5rem;
        font-size: 0.84rem;
        line-height: 1.42;
        color: var(--ink) !important;
    }}

    .ed-signal-pill {{
        flex-shrink: 0;
        font-family: var(--font-mono);
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.1rem 0.38rem;
        border-radius: 2px;
        border: 1px solid currentColor;
        margin-top: 0.08rem;
    }}

    .ed-signal-pill.sig-low {{ color: var(--low-fg) !important; background: var(--low-bg); border-color: var(--low-bd); }}
    .ed-signal-pill.sig-med {{ color: var(--med-fg) !important; background: var(--med-bg); border-color: var(--med-bd); }}
    .ed-signal-pill.sig-high {{ color: var(--high-fg) !important; background: var(--high-bg); border-color: var(--high-bd); }}

    .ed-empty-panel {{
        background: var(--surface);
        border: 1px dashed var(--border-strong);
        border-radius: 4px;
        padding: 1.3rem 1.25rem;
        margin: 0.65rem 0 1.1rem 0;
    }}

    .ed-empty-title {{
        font-family: var(--font-display) !important;
        font-size: 1.15rem !important;
        font-weight: 600 !important;
        color: var(--ink) !important;
        margin: 0 0 0.35rem 0 !important;
    }}

    .ed-empty-desc {{
        font-size: 0.89rem !important;
        color: var(--ink-muted) !important;
        margin: 0 !important;
        line-height: 1.48 !important;
    }}

    .ed-kpi-strip {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.7rem;
        margin: 0.6rem 0 1.1rem 0;
    }}

    .ed-kpi-cell {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 0.75rem 0.9rem;
        min-width: 0;
    }}

    .ed-kpi-label {{
        font-size: 0.78rem !important;
        color: var(--ink-muted) !important;
        margin: 0 0 0.22rem 0 !important;
    }}

    .ed-kpi-val {{
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums !important;
        font-size: 1.18rem !important;
        font-weight: 600 !important;
        color: var(--ink) !important;
        margin: 0 !important;
        overflow-wrap: anywhere;
    }}

    .ed-table-wrap {{
        width: 100%;
        max-width: 100%;
        overflow-x: auto;
        border: 1px solid var(--border);
        border-radius: 4px;
        background: var(--surface);
        margin: 0.4rem 0 0.95rem 0;
    }}

    .ed-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.82rem;
        text-align: left;
    }}

    .ed-table th {{
        background: var(--surface-alt);
        color: var(--ink) !important;
        font-weight: 600;
        padding: 0.5rem 0.58rem;
        border-bottom: 1px solid var(--border);
        white-space: nowrap;
    }}

    .ed-table td {{
        color: var(--ink) !important;
        padding: 0.48rem 0.58rem;
        border-bottom: 1px solid var(--border);
        vertical-align: top;
        word-break: break-word;
    }}

    .ed-table tr:last-child td {{
        border-bottom: none;
    }}

    .ed-num {{
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        text-align: right;
        white-space: nowrap;
    }}

    .ed-pipeline {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.8rem;
        margin: 0.65rem 0 1.25rem 0;
    }}

    .ed-stage {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-top: 2px solid var(--accent-text);
        border-radius: 4px;
        padding: 0.9rem 0.95rem;
        min-width: 0;
    }}

    .ed-stage-num {{
        font-family: var(--font-mono) !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        color: var(--accent-text) !important;
        margin: 0 0 0.25rem 0 !important;
    }}

    .ed-stage-title {{
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        color: var(--ink) !important;
        margin: 0 0 0.3rem 0 !important;
    }}

    .ed-stage-body {{
        font-size: 0.83rem !important;
        color: var(--ink-muted) !important;
        line-height: 1.45 !important;
        margin: 0 !important;
    }}

    .ed-dist-list {{
        display: flex;
        flex-direction: column;
        gap: 0.6rem;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 0.9rem 1rem;
        margin: 0.45rem 0 1.1rem 0;
    }}

    .ed-dist-row {{
        display: grid;
        grid-template-columns: 115px 1fr 95px;
        align-items: center;
        gap: 0.7rem;
        font-size: 0.85rem;
    }}

    .ed-dist-track {{
        height: 13px;
        background: var(--bar-track);
        border-radius: 2px;
        overflow: hidden;
    }}

    .ed-dist-fill {{
        height: 100%;
    }}

    .ed-fig-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 0.85rem 0.95rem;
        margin: 0 0 0.95rem 0;
    }}

    .ed-fig-title {{
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: var(--ink) !important;
        margin: 0 0 0.45rem 0 !important;
    }}

    .ed-fig-img {{
        width: 100%;
        height: auto;
        display: block;
        border-radius: 2px;
        background: #FFFFFF;
    }}

    .ed-fig-caption {{
        font-size: 0.82rem !important;
        color: var(--ink-muted) !important;
        margin: 0.45rem 0 0 0 !important;
        line-height: 1.44 !important;
    }}

    /* Susun kolom bertingkat pada tablet agar tabel di kolom kanan tidak terpotong */
    @media (max-width: 960px) {{
        .ed-pipeline {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-top: 4.2rem !important;
            padding-left: 1.05rem !important;
            padding-right: 1.05rem !important;
        }}
        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }}
    }}

    @media (max-width: 640px) {{
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-top: 4.15rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }}
        .ed-pipeline {{
            grid-template-columns: 1fr;
        }}
        .ed-dist-row {{
            grid-template-columns: 90px 1fr 78px;
            gap: 0.5rem;
            font-size: 0.81rem;
        }}
        .ed-verdict-card {{
            padding: 0.95rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            padding: 0.48rem 0.65rem !important;
            font-size: 0.83rem !important;
        }}
    }}

    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
            transition: none !important;
            animation: none !important;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def tier_css_class(tier: str) -> str:
    if tier == "Rendah":
        return "tier-low"
    if tier == "Sedang":
        return "tier-med"
    return "tier-high"


def apply_profile_to_state(profile: dict[str, Any]) -> None:
    """Konversi ke tipe primitif Python (bool/int/float) agar kompatibel dengan protobuf Streamlit."""
    for col in RAW_FEATURE_COLS:
        val = profile.get(col)
        spec = FEATURE_UI_SPEC[col]
        is_miss = bool(val is None or pd.isna(val))
        if col == "monthly_income":
            st.session_state["inp_income_missing"] = bool(is_miss)
            st.session_state[f"inp_{col}"] = float(spec["default"] if is_miss else float(val))
        elif col == "dependents":
            st.session_state["inp_dependents_missing"] = bool(is_miss)
            st.session_state[f"inp_{col}"] = int(spec["default"] if is_miss else round(float(val)))
        elif spec["dtype"] == "int":
            st.session_state[f"inp_{col}"] = int(round(float(val)))
        else:
            st.session_state[f"inp_{col}"] = float(val)


def handle_preset_change(predictor: CreditRiskPredictor) -> None:
    choice = st.session_state.get("single_preset_select")
    if choice == "Contoh: Risiko Rendah":
        apply_profile_to_state(SAMPLE_PROFILES["Nasabah Risiko Rendah (Contoh)"])
    elif choice == "Contoh: Risiko Tinggi":
        apply_profile_to_state(SAMPLE_PROFILES["Nasabah Risiko Tinggi (Contoh)"])
    elif choice == "Nilai Median Data Latih":
        meds = {c: float(predictor.preprocessor.medians[c]) for c in RAW_FEATURE_COLS}
        apply_profile_to_state(meds)


def sync_threshold_for_select(select_key: str, threshold_key: str, predictor: CreditRiskPredictor) -> None:
    label = str(st.session_state.get(select_key, ""))
    slot = "proposed" if "MLP" in label else "baseline"
    st.session_state[threshold_key] = round(predictor.default_threshold(slot), 2)


def init_form_state(predictor: CreditRiskPredictor) -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Terang"
    if "form_initialized" not in st.session_state:
        apply_profile_to_state(SAMPLE_PROFILES["Nasabah Risiko Rendah (Contoh)"])
        st.session_state["form_initialized"] = True
    if st.session_state.get("single_model_slot") not in MODEL_OPTIONS:
        st.session_state["single_model_slot"] = MODEL_OPTIONS[0]
    if st.session_state.get("single_preset_select") not in PRESET_OPTIONS:
        st.session_state["single_preset_select"] = PRESET_OPTIONS[0]
    if "single_threshold" not in st.session_state:
        slot = "proposed" if "MLP" in st.session_state["single_model_slot"] else "baseline"
        st.session_state["single_threshold"] = round(predictor.default_threshold(slot), 2)
    if "batch_df_raw" not in st.session_state:
        st.session_state["batch_df_raw"] = None
        st.session_state["batch_source_label"] = ""
    if "integrity_report" not in st.session_state:
        st.session_state["integrity_report"] = None


def render_html_table(headers: list[str], rows: list[list[str]], numeric_cols: set[int] | None = None) -> str:
    num_cols = numeric_cols or set()
    th_html = "".join(
        f'<th class="{"ed-num" if i in num_cols else ""}">{html.escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_rows = []
    for row in rows:
        tds = []
        for i, cell in enumerate(row):
            cls = ' class="ed-num"' if i in num_cols else ""
            if cell.startswith('<span class="ed-tier-tag'):
                tds.append(f"<td{cls}>{cell}</td>")
            else:
                tds.append(f"<td{cls}>{html.escape(str(cell))}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")
    return (
        '<div class="ed-table-wrap">'
        f'<table class="ed-table"><thead><tr>{th_html}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody></table></div>'
    )


def render_topbar(predictor: CreditRiskPredictor) -> None:
    status = predictor.available_models()
    top_left, top_right = st.columns([3.8, 1.1], vertical_alignment="bottom")

    with top_right:
        chosen_theme = st.radio(
            "Tema",
            options=["Terang", "Gelap"],
            horizontal=True,
            key="theme_mode",
        )
        inject_styles(chosen_theme)

    with top_left:
        st.markdown(
            """
            <div class="ed-topbar">
                <h1 class="ed-title">Penilaian Risiko Kredit</h1>
                <p class="ed-subtitle">
                    Deteksi dini risiko tunggakan 90 hari atau lebih dalam 2 tahun ke depan.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not (status["baseline"]["ready"] and status["proposed"]["ready"]):
        st.markdown(
            """
            <div class="ed-notice">
                <strong>Mode Demo Aktif:</strong> File model final (<code>models/xgb_baseline.json</code> atau
                <code>models/mlp_model.pt</code>) belum lengkap, sehingga prediksi menggunakan skor simulasi sementara.
            </div>
            """,
            unsafe_allow_html=True,
        )


def collect_single_input_dict() -> tuple[dict[str, Any] | None, list[str]]:
    """Kumpulkan 10 input form; kembalikan daftar kolom wajib yang masih kosong."""
    required_labels = {
        "age": "Usia (tahun)",
        "utilization": "Pemakaian limit",
        "debt_ratio": "Rasio utang",
        "open_credit_lines": "Jumlah kredit aktif",
        "real_estate_loans": "Pinjaman properti / KPR",
        "late_30_59": "Telat 30-59 hari",
        "late_60_89": "Telat 60-89 hari",
        "late_90": "Telat >= 90 hari",
    }
    missing_req = [
        label for key, label in required_labels.items() if st.session_state.get(f"inp_{key}") is None
    ]
    if missing_req:
        return None, missing_req

    inc_val = st.session_state.get("inp_monthly_income")
    dep_val = st.session_state.get("inp_dependents")
    return (
        {
            "utilization": float(st.session_state["inp_utilization"]),
            "age": int(st.session_state["inp_age"]),
            "late_30_59": int(st.session_state["inp_late_30_59"]),
            "debt_ratio": float(st.session_state["inp_debt_ratio"]),
            "monthly_income": (
                None if bool(st.session_state["inp_income_missing"]) or inc_val is None else float(inc_val)
            ),
            "open_credit_lines": int(st.session_state["inp_open_credit_lines"]),
            "late_90": int(st.session_state["inp_late_90"]),
            "real_estate_loans": int(st.session_state["inp_real_estate_loans"]),
            "late_60_89": int(st.session_state["inp_late_60_89"]),
            "dependents": (
                None if bool(st.session_state["inp_dependents_missing"]) or dep_val is None else int(dep_val)
            ),
        },
        [],
    )


def render_tab_single(predictor: CreditRiskPredictor) -> None:
    col_left, col_right = st.columns([1.2, 1.0], gap="large")

    with col_left:
        ctl_model, ctl_preset = st.columns([1.15, 1.0])
        with ctl_model:
            slot_label = st.selectbox(
                "Model aktif",
                options=MODEL_OPTIONS,
                key="single_model_slot",
                on_change=sync_threshold_for_select,
                args=("single_model_slot", "single_threshold", predictor),
            )
            primary_slot = "proposed" if "MLP" in slot_label else "baseline"
        with ctl_preset:
            st.selectbox(
                "Isi cepat profil nasabah",
                options=PRESET_OPTIONS,
                key="single_preset_select",
                on_change=handle_preset_change,
                args=(predictor,),
            )

        cal_thr = predictor.default_threshold(primary_slot)
        if "single_threshold" not in st.session_state:
            st.session_state["single_threshold"] = round(cal_thr, 2)

        with st.expander(f"Kalibrasi Ambang Keputusan (Aktif: {st.session_state['single_threshold']:.2f})", expanded=False):
            threshold = st.slider(
                "Ambang klasifikasi gagal bayar (threshold)",
                min_value=0.10,
                max_value=0.95,
                step=0.01,
                key="single_threshold",
                help=f"Ambang optimal F1 pada validation set: {cal_thr:.2f}.",
            )
            if primary_slot == "proposed":
                st.caption(f"Ambang kalibrasi MLP PyTorch = {cal_thr:.2f} (pelatihan memakai pos_weight = 13,9).")
            else:
                st.caption(f"Ambang kalibrasi XGBoost = {cal_thr:.2f} (pelatihan memakai scale_pos_weight = 3,73).")

        with st.form("single_scoring_form", clear_on_submit=False, enter_to_submit=False):
            st.markdown('<div class="ed-group-label">1. Profil &amp; Pendapatan</div>', unsafe_allow_html=True)
            r1_a, r1_b, r1_c = st.columns(3)
            with r1_a:
                spec_age = FEATURE_UI_SPEC["age"]
                st.number_input(
                    "Usia (tahun)",
                    min_value=spec_age["min"],
                    max_value=spec_age["max"],
                    step=1,
                    placeholder="18 - 100",
                    help=spec_age["help"],
                    key="inp_age",
                )
            with r1_b:
                spec_dep = FEATURE_UI_SPEC["dependents"]
                st.number_input(
                    "Tanggungan",
                    min_value=spec_dep["min"],
                    max_value=spec_dep["max"],
                    step=1,
                    placeholder="0 - 15",
                    help=spec_dep["help"],
                    key="inp_dependents",
                )
            with r1_c:
                spec_inc = FEATURE_UI_SPEC["monthly_income"]
                st.number_input(
                    "Pendapatan/bln (USD)",
                    min_value=spec_inc["min"],
                    max_value=spec_inc["max"],
                    step=spec_inc["step"],
                    format="%.2f",
                    placeholder="Misal: 5400",
                    help=spec_inc["help"],
                    key="inp_monthly_income",
                )

            m_a, m_b = st.columns(2)
            with m_a:
                st.checkbox(
                    "Pendapatan tidak dicantumkan",
                    key="inp_income_missing",
                    help="Mengaktifkan imputasi median train (5.400 USD) dan penanda income_missing.",
                )
            with m_b:
                st.checkbox(
                    "Tanggungan tidak dicantumkan",
                    key="inp_dependents_missing",
                    help="Mengaktifkan imputasi median train (0) dan penanda dependents_missing.",
                )

            st.markdown('<div class="ed-group-label">2. Pemanfaatan Limit &amp; Utang</div>', unsafe_allow_html=True)
            r2_a, r2_b = st.columns(2)
            with r2_a:
                spec_u = FEATURE_UI_SPEC["utilization"]
                st.number_input(
                    "Pemakaian limit (rasio)",
                    min_value=spec_u["min"],
                    max_value=spec_u["max"],
                    step=spec_u["step"],
                    format="%.3f",
                    placeholder="0.00 - 1.00",
                    help=spec_u["help"],
                    key="inp_utilization",
                )
            with r2_b:
                spec_d = FEATURE_UI_SPEC["debt_ratio"]
                st.number_input(
                    "Rasio utang (Debt Ratio)",
                    min_value=spec_d["min"],
                    max_value=spec_d["max"],
                    step=spec_d["step"],
                    format="%.3f",
                    placeholder="Misal: 0.35",
                    help=spec_d["help"],
                    key="inp_debt_ratio",
                )

            r3_a, r3_b = st.columns(2)
            with r3_a:
                spec_oc = FEATURE_UI_SPEC["open_credit_lines"]
                st.number_input(
                    "Jumlah kredit aktif",
                    min_value=spec_oc["min"],
                    max_value=spec_oc["max"],
                    step=1,
                    placeholder="Jumlah fasilitas",
                    help=spec_oc["help"],
                    key="inp_open_credit_lines",
                )
            with r3_b:
                spec_re = FEATURE_UI_SPEC["real_estate_loans"]
                st.number_input(
                    "Pinjaman properti / KPR",
                    min_value=spec_re["min"],
                    max_value=spec_re["max"],
                    step=1,
                    placeholder="Jumlah KPR",
                    help=spec_re["help"],
                    key="inp_real_estate_loans",
                )

            st.markdown('<div class="ed-group-label">3. Riwayat Keterlambatan (2 Tahun)</div>', unsafe_allow_html=True)
            r4_a, r4_b, r4_c = st.columns(3)
            with r4_a:
                spec_l1 = FEATURE_UI_SPEC["late_30_59"]
                st.number_input(
                    "Telat 30-59 hari",
                    min_value=spec_l1["min"],
                    max_value=spec_l1["max"],
                    step=1,
                    placeholder="0",
                    help=spec_l1["help"],
                    key="inp_late_30_59",
                )
            with r4_b:
                spec_l2 = FEATURE_UI_SPEC["late_60_89"]
                st.number_input(
                    "Telat 60-89 hari",
                    min_value=spec_l2["min"],
                    max_value=spec_l2["max"],
                    step=1,
                    placeholder="0",
                    help=spec_l2["help"],
                    key="inp_late_60_89",
                )
            with r4_c:
                spec_l3 = FEATURE_UI_SPEC["late_90"]
                st.number_input(
                    "Telat >= 90 hari",
                    min_value=spec_l3["min"],
                    max_value=spec_l3["max"],
                    step=1,
                    placeholder="0",
                    help=spec_l3["help"],
                    key="inp_late_90",
                )

            st.form_submit_button(
                "Hitung Skor Risiko",
                type="primary",
                use_container_width=True,
            )

    with col_right:
        raw_record, missing_req = collect_single_input_dict()

        if missing_req or raw_record is None:
            st.error(
                f"Kolom berikut wajib diisi sebelum menghitung skor: {', '.join(missing_req)}."
            )
            return

        if raw_record["age"] < 18:
            st.error("Usia peminjam harus minimal 18 tahun sebelum penilaian risiko dapat dijalankan.")
            return

        with st.spinner("Menghitung probabilitas risiko gagal bayar..."):
            try:
                thr_proposed = threshold if primary_slot == "proposed" else predictor.default_threshold("proposed")
                thr_baseline = threshold if primary_slot == "baseline" else predictor.default_threshold("baseline")
                res_proposed: PredictionResult = predictor.predict(
                    raw_record, slot="proposed", threshold=thr_proposed
                )
                res_baseline: PredictionResult = predictor.predict(
                    raw_record, slot="baseline", threshold=thr_baseline
                )
                primary = res_proposed if primary_slot == "proposed" else res_baseline
                x_unscaled = predictor.preprocessor.transform(raw_record, scaled=False)
                x_scaled = predictor.preprocessor.transform(raw_record, scaled=True)
            except Exception as exc:
                st.error(
                    f"Gagal menjalankan inferensi pada input ini: {exc}. "
                    "Periksa kembali kolom angka lalu tekan Hitung Skor Risiko."
                )
                return

        prob = float(primary.probabilities[0])
        tier = primary.risk_tiers[0]
        t_cls = tier_css_class(tier)
        action_title, action_desc = credit_action_for_tier(tier)
        bar_pct = min(max(prob * 100.0, 1.5), 100.0)
        th_pct = min(max(threshold * 100.0, 0.0), 100.0)

        sig_labels = {"high": "Tinggi", "med": "Waspada", "low": "Aman"}
        signals = extract_risk_signals(raw_record, predictor.preprocessor.medians)
        sig_items_html = "".join(
            f'<li class="ed-signal-item">'
            f'<span class="ed-signal-pill sig-{lvl}">{sig_labels[lvl]}</span>'
            f'<span>{html.escape(text)}</span>'
            f"</li>"
            for lvl, text in signals
        )

        st.markdown(
            f"""
            <div class="ed-verdict-card {t_cls}">
                <div class="ed-verdict-head">
                    <h2 class="ed-decision-title">{html.escape(action_title)}</h2>
                    <span class="ed-tier-tag {t_cls}">Risiko {html.escape(tier)}</span>
                </div>
                <div class="ed-prob-row">
                    <p class="ed-prob-value">{prob * 100:.1f}%</p>
                    <p class="ed-prob-meta">
                        Probabilitas gagal bayar 2 tahun &middot; {html.escape(primary.model_name)} &middot; {primary.inference_ms:.1f} ms
                    </p>
                </div>
                <div class="ed-bar-wrap" role="img" aria-label="Probabilitas gagal bayar {prob * 100:.1f} persen">
                    <div class="ed-bar-fill {t_cls}" style="width: {bar_pct:.1f}%;"></div>
                    <div class="ed-bar-threshold" style="left: {th_pct:.1f}%;"></div>
                </div>
                <div class="ed-bar-legend">
                    <span>0%</span>
                    <span>Ambang {threshold * 100:.0f}%</span>
                    <span>100%</span>
                </div>
                <p class="ed-action-desc">{html.escape(action_desc)}</p>
                <div class="ed-signal-box">
                    <p class="ed-signal-heading">Sinyal Risiko Utama dari Profil Input</p>
                    <ul class="ed-signal-list">{sig_items_html}</ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Perbandingan Baseline vs Model Usulan")
        cmp_rows = [
            [
                "Baseline (Mode Demo)" if res_baseline.is_demo else "XGBoost (Baseline)",
                f"{float(res_baseline.probabilities[0]) * 100:.1f}%",
                f"{res_baseline.threshold * 100:.0f}%",
                f'<span class="ed-tier-tag {tier_css_class(res_baseline.risk_tiers[0])}">{html.escape(res_baseline.risk_tiers[0])}</span>',
                f"{res_baseline.inference_ms:.1f} ms",
            ],
            [
                "MLP Usulan (Mode Demo)" if res_proposed.is_demo else "MLP PyTorch (Usulan)",
                f"{float(res_proposed.probabilities[0]) * 100:.1f}%",
                f"{res_proposed.threshold * 100:.0f}%",
                f'<span class="ed-tier-tag {tier_css_class(res_proposed.risk_tiers[0])}">{html.escape(res_proposed.risk_tiers[0])}</span>',
                f"{res_proposed.inference_ms:.1f} ms",
            ],
        ]
        st.markdown(
            render_html_table(
                ["Model", "Prob.", "Ambang", "Risiko", "Latensi"],
                cmp_rows,
                numeric_cols={1, 2, 4},
            ),
            unsafe_allow_html=True,
        )

        with st.expander("Rincian 18 Fitur Hasil Preprocessing"):
            feat_rows = [
                [col, f"{float(x_unscaled.iloc[0][col]):.4f}", f"{float(x_scaled.iloc[0][col]):.4f}"]
                for col in predictor.preprocessor.feature_cols
            ]
            st.markdown(
                render_html_table(["Fitur", "Unscaled", "Scaled"], feat_rows, numeric_cols={1, 2}),
                unsafe_allow_html=True,
            )


def load_uploaded_dataframe(uploaded_file: Any) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Format berkas harus CSV (.csv) atau Excel (.xlsx).")


def render_tab_batch(predictor: CreditRiskPredictor) -> None:
    st.caption(
        "Unggah berkas CSV atau Excel berisi 10 kolom fitur nasabah (mendukung nama kolom pendek maupun nama kolom asli Give Me Some Credit)."
    )

    c_up, c_actions = st.columns([1.6, 1.0], gap="large")
    with c_up:
        uploaded = st.file_uploader(
            "Unggah data portofolio nasabah (.csv atau .xlsx)",
            type=["csv", "xlsx"],
            key="batch_file_uploader",
        )
        if uploaded is not None:
            try:
                with st.spinner("Membaca berkas yang diunggah..."):
                    df_up = load_uploaded_dataframe(uploaded)
                if df_up.empty:
                    st.error("Berkas yang diunggah tidak memiliki baris data. Tambahkan minimal 1 baris nasabah.")
                    return
                st.session_state["batch_df_raw"] = df_up
                st.session_state["batch_source_label"] = uploaded.name
            except Exception as exc:
                st.error(
                    f"Gagal membaca berkas '{uploaded.name}': {exc}. "
                    "Pastikan format file valid dan kolom mengikuti template."
                )
                return

    with c_actions:
        if SAMPLE_BATCH_PATH.exists():
            sample_bytes = SAMPLE_BATCH_PATH.read_bytes()
            st.download_button(
                "Unduh Template CSV (20 Sampel Nyata)",
                data=sample_bytes,
                file_name="template_batch_give_me_some_credit.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_template",
            )
            if st.button(
                "Muat 20 Sampel Uji Nyata",
                type="primary",
                use_container_width=True,
                key="btn_load_sample_batch",
            ):
                st.session_state["batch_df_raw"] = pd.read_csv(SAMPLE_BATCH_PATH)
                st.session_state["batch_source_label"] = "data/sample_batch_input.csv (20 baris test set)"
        else:
            st.warning("Berkas contoh data/sample_batch_input.csv belum tersedia.")

        if st.session_state["batch_df_raw"] is not None:
            if st.button("Bersihkan Hasil Batch", use_container_width=True, key="btn_clear_batch"):
                st.session_state["batch_df_raw"] = None
                st.session_state["batch_source_label"] = ""
                st.rerun()

    df_raw: pd.DataFrame | None = st.session_state["batch_df_raw"]
    if df_raw is None:
        st.markdown(
            """
            <div class="ed-empty-panel">
                <p class="ed-empty-title">Belum ada portofolio yang dinilai</p>
                <p class="ed-empty-desc">
                    Unggah berkas CSV/Excel pada kotak di atas, atau tekan <strong>Muat 20 Sampel Uji Nyata</strong>
                    untuk melihat ringkasan distribusi risiko dan daftar prioritas tinjauan analis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if st.session_state.get("batch_model_slot") not in MODEL_OPTIONS:
        st.session_state["batch_model_slot"] = MODEL_OPTIONS[0]

    b_col1, b_col2 = st.columns([1.2, 1.0])
    with b_col1:
        batch_slot_label = st.selectbox(
            "Model evaluasi portofolio",
            options=MODEL_OPTIONS,
            key="batch_model_slot",
            on_change=sync_threshold_for_select,
            args=("batch_model_slot", "batch_threshold", predictor),
        )
        batch_slot = "proposed" if "MLP" in batch_slot_label else "baseline"
    with b_col2:
        if "batch_threshold" not in st.session_state:
            st.session_state["batch_threshold"] = round(predictor.default_threshold(batch_slot), 2)
        batch_th = st.slider(
            "Ambang klasifikasi batch",
            min_value=0.10,
            max_value=0.95,
            step=0.01,
            key="batch_threshold",
        )

    try:
        with st.spinner(f"Memproses {len(df_raw):,} baris data nasabah..."):
            res = predictor.predict(df_raw, slot=batch_slot, threshold=batch_th)
            norm_df = predictor.preprocessor.normalize_columns(df_raw)
    except ValueError as exc:
        st.error(
            f"Struktur kolom tidak cocok: {exc}. "
            "Unduh Template CSV untuk melihat 10 nama kolom yang diwajibkan."
        )
        return
    except Exception as exc:
        st.error(f"Terjadi kegagalan saat memproses batch: {exc}.")
        return

    out_df = norm_df.copy()
    out_df.insert(0, "probabilitas_gagal_bayar", np.round(res.probabilities, 4))
    out_df.insert(1, "kategori_risiko", res.risk_tiers)
    out_df.insert(2, "prediksi_kelas", res.labels)
    out_df.insert(3, "rekomendasi", [credit_action_for_tier(t)[0] for t in res.risk_tiers])
    out_df = out_df.sort_values("probabilitas_gagal_bayar", ascending=False).reset_index(drop=True)

    n_total = len(out_df)
    n_high = int((out_df["kategori_risiko"] == "Tinggi").sum())
    n_med = int((out_df["kategori_risiko"] == "Sedang").sum())
    n_low = int((out_df["kategori_risiko"] == "Rendah").sum())
    avg_prob = float(out_df["probabilitas_gagal_bayar"].mean()) * 100.0
    ms_per_row = res.inference_ms / max(n_total, 1)

    st.caption(f"Sumber: {st.session_state['batch_source_label']} | Model: {res.model_name} | Ambang: {batch_th:.2f}")
    st.markdown(
        f"""
        <div class="ed-kpi-strip">
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Total Nasabah</p>
                <p class="ed-kpi-val">{n_total:,}</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Risiko Tinggi</p>
                <p class="ed-kpi-val">{n_high:,} ({n_high / n_total * 100:.1f}%)</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Risiko Sedang</p>
                <p class="ed-kpi-val">{n_med:,} ({n_med / n_total * 100:.1f}%)</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Rata-rata Probabilitas</p>
                <p class="ed-kpi-val">{avg_prob:.1f}%</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Waktu Inferensi</p>
                <p class="ed-kpi-val">{res.inference_ms:.1f} ms ({ms_per_row:.2f} ms/baris)</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### Distribusi kategori risiko pada portofolio yang dinilai")
    dist_rows_html = []
    for label, cnt, cls in [("Tinggi", n_high, "tier-high"), ("Sedang", n_med, "tier-med"), ("Rendah", n_low, "tier-low")]:
        pct = cnt / n_total * 100.0
        fill_color = f"var(--{cls.replace('tier-', '')}-bd)"
        dist_rows_html.append(
            f'<div class="ed-dist-row">'
            f'<span><strong>Risiko {label}</strong></span>'
            f'<div class="ed-dist-track"><div class="ed-dist-fill" style="width: {pct:.1f}%; background: {fill_color};"></div></div>'
            f'<span class="ed-num">{cnt:,} ({pct:.1f}%)</span>'
            f"</div>"
        )
    st.markdown(f'<div class="ed-dist-list">{"".join(dist_rows_html)}</div>', unsafe_allow_html=True)

    f_col1, f_col2 = st.columns([1.4, 1.0], vertical_alignment="bottom")
    with f_col1:
        filter_tier = st.radio(
            "Saring daftar prioritas",
            options=["Semua", "Tinggi", "Sedang", "Rendah"],
            horizontal=True,
            key="batch_tier_filter",
        )
    with f_col2:
        csv_buf = io.StringIO()
        out_df.to_csv(csv_buf, index=False)
        st.download_button(
            "Unduh Hasil Penilaian (CSV)",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name="hasil_prediksi_risiko_kredit.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
            key="btn_dl_batch_results",
        )

    filtered = out_df if filter_tier == "Semua" else out_df[out_df["kategori_risiko"] == filter_tier]
    if filtered.empty:
        st.markdown(
            f"""
            <div class="ed-empty-panel">
                <p class="ed-empty-title">Tidak ada nasabah pada kategori Risiko {html.escape(filter_tier)}</p>
                <p class="ed-empty-desc">Pilih filter <strong>Semua</strong> atau turunkan ambang klasifikasi untuk melihat baris lainnya.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    shown = filtered.head(50)
    tbl_rows = []
    for idx, row in shown.iterrows():
        t_val = str(row["kategori_risiko"])
        inc_str = "Kosong" if pd.isna(row["monthly_income"]) else f"{float(row['monthly_income']):,.0f}"
        tbl_rows.append(
            [
                str(int(idx) + 1),
                f"{float(row['probabilitas_gagal_bayar']) * 100:.1f}%",
                f'<span class="ed-tier-tag {tier_css_class(t_val)}">{html.escape(t_val)}</span>',
                str(row["rekomendasi"]),
                f"{int(row['age'])}",
                f"{float(row['utilization']):.2f}",
                f"{float(row['debt_ratio']):.2f}",
                f"{int(row['late_90'])}",
                inc_str,
            ]
        )

    st.markdown(f"##### Daftar Prioritas Tinjauan ({len(shown)} dari {len(filtered)} baris, urut risiko tertinggi)")
    st.markdown(
        render_html_table(
            ["#", "Prob.", "Risiko", "Rekomendasi", "Usia", "Util.", "Debt Ratio", "Telat >=90", "Income"],
            tbl_rows,
            numeric_cols={0, 1, 4, 5, 6, 7, 8},
        ),
        unsafe_allow_html=True,
    )


def render_figure_gallery(base_dir: Path, specs: list[tuple[str, str, str]], source_hint: str) -> None:
    for i in range(0, len(specs), 2):
        pair = specs[i : i + 2]
        cols = st.columns(len(pair), gap="medium")
        for col, (filename, title, caption) in zip(cols, pair):
            with col:
                img_path = base_dir / filename
                if img_path.exists():
                    data_uri, img_w, img_h = encode_png_with_dimensions(str(img_path))
                    alt_text = f"Grafik: {title}. {caption}"
                    st.markdown(
                        f"""
                        <figure class="ed-fig-card">
                            <p class="ed-fig-title">{html.escape(title)}</p>
                            <img class="ed-fig-img" src="{data_uri}" width="{img_w}" height="{img_h}" alt="{html.escape(alt_text)}" />
                            <figcaption class="ed-fig-caption">{html.escape(caption)}</figcaption>
                        </figure>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.error(f"Berkas '{filename}' tidak ditemukan di {source_hint}.")


def render_tab_eda_eval() -> None:
    st.markdown("#### Perbandingan Kinerja Model (Data Uji: 22.409 Sampel, 5 Seed)")

    eval_data = load_evaluation_summary()
    if eval_data is None:
        st.markdown(
            """
            <div class="ed-empty-panel">
                <p class="ed-empty-title">Hasil evaluasi model belum tersedia</p>
                <p class="ed-empty-desc">
                    Simpan hasil evaluasi akhir ke <code>reports/results/evaluation_summary.json</code> agar tabel perbandingan tampil otomatis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        rows = []
        has_missing_eval = False
        for slot_key, fallback_name in [("baseline", "XGBoost (Baseline)"), ("proposed", "MLP PyTorch (Model Usulan)")]:
            entry = eval_data.get(slot_key, {})
            metrics = entry.get("metrics", {}) if isinstance(entry, dict) else {}

            def fmt_metric(key: str) -> str:
                nonlocal has_missing_eval
                val = metrics.get(key)
                if val is None:
                    has_missing_eval = True
                    return "Menunggu evaluasi"
                if isinstance(val, (int, float)):
                    return f"{val:.3f}" if key == "inference_ms" else f"{val:.4f}"
                return str(val)

            rows.append(
                [
                    str(entry.get("name", fallback_name)),
                    fmt_metric("accuracy"),
                    fmt_metric("precision"),
                    fmt_metric("recall"),
                    fmt_metric("f1_score"),
                    fmt_metric("roc_auc"),
                    fmt_metric("pr_auc"),
                    fmt_metric("inference_ms"),
                ]
            )
        st.markdown(
            render_html_table(
                ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "Inferensi (ms)"],
                rows,
                numeric_cols={1, 2, 3, 4, 5, 6, 7},
            ),
            unsafe_allow_html=True,
        )
        if has_missing_eval:
            st.caption(
                "Sebagian metrik evaluasi belum tersedia pada reports/results/evaluation_summary.json."
            )
        else:
            st.caption(
                "MLP PyTorch unggul pada Accuracy (0,9195 vs 0,9162), Precision (0,4163 vs 0,4048), dan kecepatan inferensi "
                "(0,098 ms vs 2,911 ms), sementara XGBoost sedikit lebih tinggi pada Recall (0,5288 vs 0,4983), F1-Score (0,4582 vs 0,4534), "
                "ROC-AUC (0,8664 vs 0,8642), dan PR-AUC (0,4117 vs 0,4014)."
            )

    st.markdown(
        """
        <div class="ed-kpi-strip">
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Observasi Mentah</p>
                <p class="ed-kpi-val">150.000</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Pasca-Cleaning</p>
                <p class="ed-kpi-val">149.390</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Split Train / Val / Test</p>
                <p class="ed-kpi-val">70% / 15% / 15%</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Rasio Gagal Bayar</p>
                <p class="ed-kpi-val">6,70%</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Fitur Siap Model</p>
                <p class="ed-kpi-val">18 Fitur</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Galeri Evaluasi, Pelatihan, & Eksplorasi Data")
    gallery_options = [
        "Evaluasi Perbandingan Model (2 Grafik)",
        "Faktor Risiko Gagal Bayar (3 Grafik EDA)",
        "Hasil Pelatihan Baseline XGBoost (5 Grafik)",
        "Distribusi & Capping Data (3 Grafik EDA)",
        "Outlier & Korelasi (2 Grafik EDA)",
        "Semua Grafik EDA (8 Grafik)",
    ]
    if st.session_state.get("eval_gallery_select") not in gallery_options:
        st.session_state["eval_gallery_select"] = gallery_options[0]

    gallery_choice = st.selectbox(
        "Pilih kelompok grafik",
        options=gallery_options,
        key="eval_gallery_select",
    )

    if gallery_choice == "Evaluasi Perbandingan Model (2 Grafik)":
        render_figure_gallery(EVAL_FIGURES_DIR, EVAL_FIGURES_SPEC, "reports/figures/evaluation/")
    elif gallery_choice == "Hasil Pelatihan Baseline XGBoost (5 Grafik)":
        render_figure_gallery(BASELINE_FIGURES_DIR, BASELINE_FIGURES_SPEC, "reports/figures/baseline/")
    else:
        eda_map = {
            "Faktor Risiko Gagal Bayar (3 Grafik EDA)": [4, 5, 6],
            "Distribusi & Capping Data (3 Grafik EDA)": [0, 1, 7],
            "Outlier & Korelasi (2 Grafik EDA)": [2, 3],
            "Semua Grafik EDA (8 Grafik)": [0, 1, 2, 3, 4, 5, 6, 7],
        }
        selected = [EDA_FIGURES_SPEC[i] for i in eda_map[gallery_choice]]
        render_figure_gallery(EDA_FIGURES_DIR, selected, "reports/figures/eda/")


def render_tab_system(predictor: CreditRiskPredictor) -> None:
    models_info = predictor.available_models()
    both_ready = models_info["baseline"]["ready"] and models_info["proposed"]["ready"]

    st.markdown(
        f"""
        <div class="ed-kpi-strip">
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Preprocessor</p>
                <p class="ed-kpi-val">Aktif (18 fitur)</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Model Serving</p>
                <p class="ed-kpi-val">{"XGBoost + MLP PyTorch" if both_ready else "Mode Demo"}</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Protokol Seed</p>
                <p class="ed-kpi-val">5 Seed (42, 7, 123, 2024, 99)</p>
            </div>
            <div class="ed-kpi-cell">
                <p class="ed-kpi-label">Dataset &amp; Tim</p>
                <p class="ed-kpi-val">Give Me Some Credit · Tim 4</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Arsitektur Pipeline Integrasi Sistem")
    st.markdown(
        """
        <div class="ed-pipeline">
            <div class="ed-stage">
                <p class="ed-stage-num">TAHAP 01</p>
                <p class="ed-stage-title">Masukan Data Nasabah</p>
                <p class="ed-stage-body">10 fitur mentah melalui form tunggal atau berkas CSV/Excel dengan validasi tipe dan rentang nilai.</p>
            </div>
            <div class="ed-stage">
                <p class="ed-stage-num">TAHAP 02</p>
                <p class="ed-stage-title">CreditPreprocessor</p>
                <p class="ed-stage-body">Deteksi anomali 96/98, flag missing, imputasi median train, capping 1%-99%, one-hot age_group (18 fitur), dan StandardScaler.</p>
            </div>
            <div class="ed-stage">
                <p class="ed-stage-num">TAHAP 03</p>
                <p class="ed-stage-title">Model Serving</p>
                <p class="ed-stage-body">CreditRiskPredictor memuat XGBoost (unscaled, 592 pohon) dan MLP PyTorch (scaled, 3.521 parameter) dengan kalibrasi ambang masing-masing.</p>
            </div>
            <div class="ed-stage">
                <p class="ed-stage-num">TAHAP 04</p>
                <p class="ed-stage-title">Keputusan &amp; Latensi</p>
                <p class="ed-stage-body">Menghasilkan probabilitas gagal bayar, kategori risiko, sinyal profil utama, rekomendasi analis, dan waktu inferensi (ms).</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Status Kesiapan Artefak Repositori")

    def file_size_str(path: Path | None) -> str:
        if path is None or not path.exists():
            return "-"
        kb = path.stat().st_size / 1024.0
        return f"{kb / 1024.0:.2f} MB" if kb >= 1024.0 else f"{kb:.1f} KB"

    artifact_rows = [
        [
            "Dataset mentah",
            "data/raw/give_me_some_credit.xlsx",
            "Tersedia" if RAW_DATA_PATH.exists() else "Tidak ditemukan",
            file_size_str(RAW_DATA_PATH),
        ],
        [
            "Preprocessor (18 fitur)",
            "models/preprocessor.joblib",
            "Aktif" if PREPROCESSOR_PATH.exists() else "Tidak ditemukan",
            file_size_str(PREPROCESSOR_PATH),
        ],
        [
            "Model Baseline (XGBoost)",
            str(models_info["baseline"]["path"].relative_to(ROOT_DIR)) if models_info["baseline"]["path"] else "models/xgb_baseline.json",
            f"Aktif (ambang {models_info['baseline']['threshold']:.2f})" if models_info["baseline"]["ready"] else "Menunggu file model",
            file_size_str(models_info["baseline"]["path"]),
        ],
        [
            "Model Usulan (MLP PyTorch)",
            str(models_info["proposed"]["path"].relative_to(ROOT_DIR)) if models_info["proposed"]["path"] else "models/mlp_model.pt",
            f"Aktif (ambang {models_info['proposed']['threshold']:.2f})" if models_info["proposed"]["ready"] else "Menunggu file model",
            file_size_str(models_info["proposed"]["path"]),
        ],
        [
            "Ringkasan Evaluasi",
            "reports/results/evaluation_summary.json",
            "Aktif" if EVAL_SUMMARY_PATH.exists() else "Sebagian dari model_metadata.json (menunggu evaluasi akhir)",
            file_size_str(EVAL_SUMMARY_PATH if EVAL_SUMMARY_PATH.exists() else MODEL_METADATA_PATH),
        ],
    ]
    st.markdown(
        render_html_table(["Komponen", "Lokasi Berkas", "Status", "Ukuran"], artifact_rows, numeric_cols={3}),
        unsafe_allow_html=True,
    )

    st.markdown("#### Uji Cepat Integritas Pipeline")
    if st.button("Jalankan Cek Integritas Pipeline", type="primary", key="btn_run_integrity"):
        with st.spinner("Menguji transformasi 18 fitur, XGBoost Baseline, dan MLP PyTorch..."):
            prep = predictor.preprocessor
            test_sample = SAMPLE_PROFILES["Nasabah Risiko Tinggi (Contoh)"].copy()
            test_sample["monthly_income"] = None
            x_u = prep.transform(test_sample, scaled=False)
            x_s = prep.transform(test_sample, scaled=True)
            res_base = predictor.predict(test_sample, slot="baseline")
            res_mlp = predictor.predict(test_sample, slot="proposed")

            st.session_state["integrity_report"] = {
                "n_features": int(x_u.shape[1]),
                "unique_features": len(set(x_u.columns)),
                "nan_count": int(x_u.isna().sum().sum() + x_s.isna().sum().sum()),
                "income_missing_flag": int(x_u["income_missing"].iloc[0]),
                "age_capped_ok": bool(24.0 <= float(x_u["age"].iloc[0]) <= 87.0),
                "base_name": res_base.model_name,
                "base_prob": float(res_base.probabilities[0]),
                "base_ms": float(res_base.inference_ms),
                "base_demo": res_base.is_demo,
                "mlp_name": res_mlp.model_name,
                "mlp_prob": float(res_mlp.probabilities[0]),
                "mlp_ms": float(res_mlp.inference_ms),
                "mlp_demo": res_mlp.is_demo,
            }

    rep = st.session_state["integrity_report"]
    if rep is None:
        st.caption(
            "Tekan tombol di atas untuk menguji alur CreditPreprocessor -> XGBoost Baseline & MLP PyTorch pada sampel dengan missing value."
        )
    else:
        checks = [
            ["Jumlah fitur unik", f"{rep['n_features']} fitur ({rep['unique_features']} unik)", "LOLOS" if rep["n_features"] == 18 and rep["unique_features"] == 18 else "GAGAL"],
            ["Nilai kosong (NaN) pasca-imputasi", f"{rep['nan_count']} NaN", "LOLOS" if rep["nan_count"] == 0 else "GAGAL"],
            ["Deteksi flag income_missing", f"income_missing = {rep['income_missing_flag']}", "LOLOS" if rep["income_missing_flag"] == 1 else "GAGAL"],
            ["Rentang capping usia [24, 87]", "Sesuai cap_bounds" if rep["age_capped_ok"] else "Di luar batas", "LOLOS" if rep["age_capped_ok"] else "GAGAL"],
            ["Inferensi Baseline", f"{rep['base_name']} | prob={rep['base_prob'] * 100:.1f}% | {rep['base_ms']:.2f} ms", "LOLOS (Demo)" if rep["base_demo"] else "LOLOS"],
            ["Inferensi Model Usulan", f"{rep['mlp_name']} | prob={rep['mlp_prob'] * 100:.1f}% | {rep['mlp_ms']:.2f} ms", "LOLOS (Demo)" if rep["mlp_demo"] else "LOLOS"],
        ]
        st.markdown(render_html_table(["Pengujian", "Hasil Terukur", "Verdict"], checks), unsafe_allow_html=True)


def main() -> None:
    try:
        predictor = get_predictor()
    except Exception as exc:
        st.error(
            f"Gagal memuat models/preprocessor.joblib: {exc}. "
            "Pastikan notebooks/01_eda_preprocessing.ipynb sudah dijalankan."
        )
        return

    init_form_state(predictor)
    render_topbar(predictor)

    tab_single, tab_batch, tab_eval, tab_sys = st.tabs(
        [
            "Simulasi Nasabah",
            "Analisis Portofolio",
            "Evaluasi & Data",
            "Detail Sistem",
        ]
    )

    with tab_single:
        render_tab_single(predictor)
    with tab_batch:
        render_tab_batch(predictor)
    with tab_eval:
        render_tab_eda_eval()
    with tab_sys:
        render_tab_system(predictor)


if __name__ == "__main__":
    main()
