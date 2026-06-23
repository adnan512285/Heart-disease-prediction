# =============================================================================
# ❤️ HEART DISEASE DETECTION — ENTERPRISE STREAMLIT DASHBOARD
# =============================================================================
# Author  : ML Engineer Dashboard
# Version : 2.0.0  |  Production-Ready
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings, io, base64, pickle, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import joblib

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="❤️ Heart Disease AI Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# PREMIUM CSS — DARK GLASSMORPHISM THEME
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ═══════════════════════════════════════════════
   BASE — solid dark background, ALL text bright
═══════════════════════════════════════════════ */
*, *::before, *::after {
    box-sizing: border-box;
    text-shadow: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

html, body {
    font-family: 'Inter', sans-serif !important;
    background: #0d1117 !important;
    color: #f0f4f8 !important;
}

.main, .main .block-container,
section[data-testid="stMain"],
section[data-testid="stMain"] > div {
    background: #0d1117 !important;
    color: #f0f4f8 !important;
}

.main .block-container {
    padding: 1.5rem 2rem 3rem !important;
    max-width: 1400px !important;
}

/* ═══════════════════════════════════════════════
   GLOBAL TEXT — every single element bright
═══════════════════════════════════════════════ */
p, span, div, li, td, th, label,
h1, h2, h3, h4, h5, h6,
strong, b, em, i, small, a,
[class*="css"], [class*="st-"],
[data-testid] > *, [data-baseweb] > * {
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
    opacity: 1 !important;
    text-shadow: none !important;
}

/* Headings — pure white */
h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6 {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 700 !important;
    opacity: 1 !important;
    text-shadow: none !important;
    background: none !important;
    -webkit-background-clip: unset !important;
}

/* Paragraphs */
p, [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   SIDEBAR
═══════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #1e293b !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem !important;
}
[data-testid="stSidebar"] *,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    opacity: 1 !important;
}

/* Sidebar logo */
.sidebar-logo {
    text-align: center;
    padding: 1.2rem 0.5rem 1.6rem;
    border-bottom: 1px solid #1e293b;
    margin-bottom: 1.2rem;
}
.sidebar-logo h1 {
    font-size: 1.35rem !important;
    font-weight: 800 !important;
    color: #f43f5e !important;
    -webkit-text-fill-color: #f43f5e !important;
    margin: 0.3rem 0 0.2rem;
    background: none !important;
    -webkit-background-clip: unset !important;
}
.sidebar-logo p {
    font-size: 0.72rem !important;
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
    margin: 0;
}

/* ═══════════════════════════════════════════════
   NAV BUTTONS
═══════════════════════════════════════════════ */
div[data-testid="stButton"] > button {
    width: 100%;
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #cbd5e1 !important;
    -webkit-text-fill-color: #cbd5e1 !important;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    font-size: 0.88rem;
    font-weight: 600 !important;
    text-align: left;
    transition: all 0.2s ease;
    margin-bottom: 0.35rem;
    opacity: 1 !important;
}
div[data-testid="stButton"] > button:hover {
    background: #2d3f5a !important;
    border-color: #f43f5e !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    transform: translateX(4px);
}

/* ═══════════════════════════════════════════════
   PAGE HEADER — solid, no blur, text clear
═══════════════════════════════════════════════ */
.page-header {
    background: #161b2e !important;
    border: 1px solid #2d3f5a !important;
    border-left: 4px solid #f43f5e !important;
    border-radius: 14px;
    padding: 1.8rem 2.2rem;
    margin-bottom: 2rem;
    position: relative;
}
.page-header h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    background: none !important;
    -webkit-background-clip: unset !important;
    margin: 0 0 0.4rem;
    opacity: 1 !important;
    text-shadow: none !important;
}
.page-header p {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    margin: 0;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   METRIC CARDS — solid, text always visible
═══════════════════════════════════════════════ */
.metric-card {
    background: #161b2e !important;
    border: 1px solid #2d3f5a !important;
    border-top: 3px solid #f43f5e !important;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    position: relative;
}
.metric-card:hover {
    border-color: #f43f5e !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(244,63,94,0.2);
}
.metric-card .icon {
    font-size: 2rem;
    display: block;
    margin-bottom: 0.6rem;
}
.metric-card .value {
    font-size: 2.1rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    line-height: 1;
    margin-bottom: 0.25rem;
    opacity: 1 !important;
    text-shadow: none !important;
}
.metric-card .label {
    font-size: 0.78rem !important;
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600 !important;
    opacity: 1 !important;
}
.metric-card .sub {
    font-size: 0.82rem !important;
    color: #34d399 !important;
    -webkit-text-fill-color: #34d399 !important;
    margin-top: 0.4rem;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   GLASS BOX — solid background
═══════════════════════════════════════════════ */
.glass-box {
    background: #161b2e !important;
    border: 1px solid #2d3f5a !important;
    border-radius: 14px;
    padding: 1.6rem;
    margin-bottom: 1.5rem;
}
.glass-box h3, .glass-box h4 {
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    margin: 0 0 1rem;
    opacity: 1 !important;
}
.glass-box p, .glass-box span, .glass-box li {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   SECTION TITLES
═══════════════════════════════════════════════ */
.section-title,
[data-testid="stMarkdownContainer"] .section-title,
[data-testid="stMarkdownContainer"] p.section-title {
    font-size: 1.2rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    margin: 1.8rem 0 1rem !important;
    padding-left: 0.9rem !important;
    border-left: 3px solid #f43f5e !important;
    opacity: 1 !important;
    text-shadow: none !important;
    background: transparent !important;
    filter: none !important;
    display: block !important;
}

/* Force all markdown container text bright — prevents dim subheadings */
[data-testid="stMarkdownContainer"] > div,
[data-testid="stMarkdownContainer"] > p,
[data-testid="stMarkdownContainer"] > div > p,
[data-testid="stMarkdownContainer"] div[class*="section"],
[data-testid="stMarkdownContainer"] p[class*="section"] {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
    filter: none !important;
}

/* ═══════════════════════════════════════════════
   PREDICTION RESULT BOXES
═══════════════════════════════════════════════ */
.pred-positive {
    background: #1c1010 !important;
    border: 2px solid #ef4444 !important;
    border-radius: 14px;
    padding: 2rem 2.5rem;
    text-align: center;
}
.pred-negative {
    background: #0d1c12 !important;
    border: 2px solid #22c55e !important;
    border-radius: 14px;
    padding: 2rem 2.5rem;
    text-align: center;
}
.pred-positive h2 {
    color: #f87171 !important;
    -webkit-text-fill-color: #f87171 !important;
    font-size: 1.7rem; margin: 0 0 0.4rem;
    opacity: 1 !important;
}
.pred-negative h2 {
    color: #4ade80 !important;
    -webkit-text-fill-color: #4ade80 !important;
    font-size: 1.7rem; margin: 0 0 0.4rem;
    opacity: 1 !important;
}
.pred-positive p, .pred-negative p {
    color: #cbd5e1 !important;
    -webkit-text-fill-color: #cbd5e1 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   WIDGET LABELS — input/select/slider labels
═══════════════════════════════════════════════ */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] span,
label[data-testid="stWidgetLabel"],
.stSelectbox label, .stNumberInput label,
.stSlider label, .stFileUploader label,
.stMultiSelect label, .stRadio label,
.stCheckbox label, .stTextInput label {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   INPUT FIELDS
═══════════════════════════════════════════════ */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div > input,
[data-testid="stTextInput"] > div > div > input {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] span,
[data-testid="stSelectbox"] div[data-baseweb="select"] div,
[data-testid="stNumberInput"] input {
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   DROPDOWN POPOVER — fixes white overlay on open
═══════════════════════════════════════════════ */

/* The popover/dropdown container itself */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-baseweb="menu"] > div,
ul[data-baseweb="menu"],
[role="listbox"],
[role="listbox"] > div,
[role="option"],
[data-baseweb="select"] [role="listbox"],
div[data-baseweb="base-input"],
div[data-baseweb="input"] {
    background: #1e293b !important;
    background-color: #1e293b !important;
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

/* Each dropdown option item */
[role="option"],
li[role="option"],
[data-baseweb="menu"] li,
ul[data-baseweb="menu"] li {
    background: #1e293b !important;
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
    opacity: 1 !important;
}

/* Hovered option */
[role="option"]:hover,
li[role="option"]:hover,
[data-baseweb="menu"] li:hover,
[aria-selected="true"][role="option"] {
    background: #2d3f5a !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Text inside dropdown options */
[role="option"] span,
[role="option"] div,
[role="option"] p,
[data-baseweb="menu"] li span,
[data-baseweb="menu"] li div {
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
    opacity: 1 !important;
    background: transparent !important;
}

/* Number input stepper buttons */
[data-testid="stNumberInput"] button {
    background: #2d3f5a !important;
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
    border: none !important;
    opacity: 1 !important;
}
[data-testid="stNumberInput"] button:hover {
    background: #f43f5e !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Kill any white overlay/backdrop that appears under open dropdowns */
body > div[data-baseweb],
body > div[class*="Popover"],
div[class*="popover"],
div[class*="Overlay"],
div[class*="overlay"] {
    background: #1e293b !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

/* Streamlit multiselect / selectbox open state */
[data-testid="stSelectbox"] [data-baseweb="popover"] > div,
[data-testid="stMultiSelect"] [data-baseweb="popover"] > div {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.6) !important;
}

/* Fix the number input white background flash */
[data-testid="stNumberInput"] > div {
    background: transparent !important;
}
[data-testid="stNumberInput"] > div > div {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}
[data-testid="stNumberInput"] input {
    background: #1e293b !important;
    color: #f0f4f8 !important;
    -webkit-text-fill-color: #f0f4f8 !important;
}

/* ═══════════════════════════════════════════════
   TABS
═══════════════════════════════════════════════ */
[data-baseweb="tab-list"] {
    background: #161b2e !important;
    border-radius: 12px;
    gap: 4px;
    padding: 5px;
    border-bottom: none !important;
}
[data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 9px !important;
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.1rem !important;
    border: none !important;
    opacity: 1 !important;
    transition: all 0.2s;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: #f43f5e !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
[data-baseweb="tab"] p,
[data-baseweb="tab"] span,
[data-baseweb="tab"] div {
    color: inherit !important;
    -webkit-text-fill-color: inherit !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   DATAFRAME
═══════════════════════════════════════════════ */
.stDataFrame { border-radius: 12px; overflow: hidden; }
[data-testid="stDataFrameResizable"] {
    background: #161b2e !important;
    border: 1px solid #2d3f5a !important;
    border-radius: 12px;
}
[data-testid="stDataFrameResizable"] td {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    background: #161b2e !important;
}
[data-testid="stDataFrameResizable"] th {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 700 !important;
    background: #1e293b !important;
}

/* ═══════════════════════════════════════════════
   DOWNLOAD BUTTON
═══════════════════════════════════════════════ */
[data-testid="stDownloadButton"] > button {
    background: #f43f5e !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.6rem 1.5rem !important;
    opacity: 1 !important;
    transition: all 0.2s;
}
[data-testid="stDownloadButton"] > button:hover {
    background: #e02d4a !important;
    transform: translateY(-2px);
}

/* ═══════════════════════════════════════════════
   ALERTS / INFO / WARNING
═══════════════════════════════════════════════ */
.stAlert { border-radius: 12px !important; }
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #f1f5f9 !important;
    -webkit-text-fill-color: #f1f5f9 !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   EXPANDER
═══════════════════════════════════════════════ */
details[data-testid="stExpander"] {
    background: #161b2e !important;
    border: 1px solid #2d3f5a !important;
    border-radius: 12px !important;
}
details[data-testid="stExpander"] summary span {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   FILE UPLOADER
═══════════════════════════════════════════════ */
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   SLIDER / CAPTION / SPINNER
═══════════════════════════════════════════════ */
.stSlider > div > div { background: #2d3f5a !important; }
.stSlider [data-testid="stThumbValue"],
[data-testid="stSlider"] span,
[data-testid="stSlider"] p {
    color: #f43f5e !important;
    -webkit-text-fill-color: #f43f5e !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}
[data-testid="stCaptionContainer"] p {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
    opacity: 1 !important;
}
[data-testid="stSpinner"] p,
[data-testid="stSpinner"] span {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    opacity: 1 !important;
}

/* ═══════════════════════════════════════════════
   PROGRESS / SCROLLBAR / HR
═══════════════════════════════════════════════ */
.stProgress > div > div > div {
    background: #f43f5e !important;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb {
    background: #f43f5e;
    border-radius: 99px;
}
hr { border-color: #1e293b !important; margin: 1.5rem 0; }

/* ═══════════════════════════════════════════════
   PLOTLY CHARTS
═══════════════════════════════════════════════ */
.js-plotly-plot .plotly .main-svg { background: transparent !important; }

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS & COLOUR PALETTE
# ─────────────────────────────────────────────
PALETTE = ["#f43f5e", "#a855f7", "#6366f1", "#06b6d4", "#10b981",
           "#f59e0b", "#3b82f6", "#ec4899", "#14b8a6", "#8b5cf6"]

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8", size=12),
    title_font=dict(family="Inter", color="#f1f5f9", size=16),
    legend=dict(
        bgcolor="rgba(15,23,42,0.8)",
        bordercolor="rgba(99,102,241,0.3)",
        borderwidth=1,
        font=dict(color="#e2e8f0"),
    ),
    xaxis=dict(
        gridcolor="rgba(99,102,241,0.1)",
        zerolinecolor="rgba(99,102,241,0.2)",
        tickfont=dict(color="#64748b"),
        title_font=dict(color="#94a3b8"),
    ),
    yaxis=dict(
        gridcolor="rgba(99,102,241,0.1)",
        zerolinecolor="rgba(99,102,241,0.2)",
        tickfont=dict(color="#64748b"),
        title_font=dict(color="#94a3b8"),
    ),
    hoverlabel=dict(
        bgcolor="rgba(15,23,42,0.95)",
        bordercolor="rgba(99,102,241,0.4)",
        font=dict(color="#e2e8f0"),
    ),
    margin=dict(l=50, r=30, t=50, b=50),
)

FEATURE_LABELS = {
    "age": "Age (years)",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type (0–3)",
    "trestbps": "Resting BP (mm Hg)",
    "chol": "Serum Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar > 120 mg/dl",
    "restecg": "Resting ECG Results (0–2)",
    "thalach": "Max Heart Rate Achieved",
    "exang": "Exercise Induced Angina (1=Yes)",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "Slope of Peak ST Segment (0–2)",
    "ca": "Major Vessels Colored by Fluoroscopy (0–4)",
    "thal": "Thal (0=Normal, 1=Fixed Defect, 2=Reversible Defect, 3=Other)",
}

# ─────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "🏠 Home"
if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "df" not in st.session_state:
    st.session_state.df = None
if "trained" not in st.session_state:
    st.session_state.trained = False

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


def train_models(df: pd.DataFrame):
    """Train all models and return best model + scaler + metrics."""
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc  = sc.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=42),
        "Naïve Bayes": GaussianNB(),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Support Vector Machine": SVC(probability=True),
    }

    scaled_models = {"K-Nearest Neighbors", "Logistic Regression", "Support Vector Machine"}
    results = {}

    for name, m in models.items():
        xt = X_train_sc if name in scaled_models else X_train
        xe = X_test_sc  if name in scaled_models else X_test
        m.fit(xt, y_train)
        y_pred = m.predict(xe)
        y_prob = m.predict_proba(xe)[:, 1] if hasattr(m, "predict_proba") else None

        results[name] = {
            "model": m,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "auc":       roc_auc_score(y_test, y_prob) if y_prob is not None else None,
            "y_pred":    y_pred,
            "y_test":    y_test.values,
            "y_prob":    y_prob,
            "scaled":    name in scaled_models,
        }

    best_name = max(results, key=lambda n: results[n]["auc"] or 0)
    best_res  = results[best_name]

    return best_name, best_res["model"], sc, results, X_train, X_test, y_train, y_test, X


def card(icon, value, label, sub="", accent="#f43f5e"):
    return f"""
    <div class="metric-card" style="border-top:3px solid {accent};">
        <span class="icon" style="font-size:2rem;display:block;margin-bottom:0.6rem;">{icon}</span>
        <div class="value" style="font-size:2.1rem;font-weight:800;color:#ffffff;-webkit-text-fill-color:#ffffff;line-height:1;margin-bottom:0.25rem;opacity:1;text-shadow:none;">{value}</div>
        <div class="label" style="font-size:0.78rem;color:#64748b;-webkit-text-fill-color:#64748b;text-transform:uppercase;letter-spacing:0.08em;font-weight:600;opacity:1;">{label}</div>
        {'<div class="sub" style="font-size:0.82rem;color:#34d399;-webkit-text-fill-color:#34d399;margin-top:0.4rem;font-weight:600;opacity:1;">'+sub+'</div>' if sub else ''}
    </div>
    """

def apply_plot(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(**PLOT_LAYOUT, title=title, height=height)
    return fig


def section(title: str):
    st.markdown(
        f'<p class="section-title" style="font-size:1.2rem !important;font-weight:700 !important;'
        f'color:#ffffff !important;-webkit-text-fill-color:#ffffff !important;'
        f'margin:1.8rem 0 1rem !important;border-left:3px solid #f43f5e;padding-left:0.9rem;'
        f'opacity:1 !important;text-shadow:none !important;display:block !important;'
        f'background:transparent !important;filter:none !important;">{title}</p>',
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:2.8rem">❤️</div>
        <h1>HeartAI Pro</h1>
        <p>Enterprise Detection Suite v2.0</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload Section ──────────────────────────
    st.markdown("#### 📂 Data & Model Upload")
    uploaded_csv = st.file_uploader("Upload Dataset (CSV)", type=["csv"], key="csv_up")
    uploaded_model = st.file_uploader("Upload model.pkl", type=["pkl"], key="model_up")

    # ── Load CSV (only once, avoid duplicate messages) ──
    if uploaded_csv:
        file_bytes = uploaded_csv.read()
        file_id = hash(file_bytes)
        if st.session_state.get("csv_file_id") != file_id:
            st.session_state.df = load_csv(file_bytes)
            st.session_state.csv_file_id = file_id
            st.session_state.trained = False   # retrain if new file

    if st.session_state.df is not None:
        st.markdown(
            f'<div style="background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);'
            f'border-radius:8px;padding:0.5rem 0.8rem;font-size:0.8rem;color:#4ade80;margin-bottom:0.3rem;">'
            f'📊 Dataset: <b>{st.session_state.df.shape[0]:,} rows × {st.session_state.df.shape[1]} cols</b></div>',
            unsafe_allow_html=True,
        )

    # ── Load Model ──
    if uploaded_model:
        model_bytes = uploaded_model.read()
        model_id = hash(model_bytes)
        if st.session_state.get("model_file_id") != model_id:
            st.session_state.model = pickle.load(io.BytesIO(model_bytes))
            st.session_state.model_file_id = model_id

    if st.session_state.model is not None:
        st.markdown(
            '<div style="background:rgba(99,102,241,0.1);border:1px solid rgba(99,102,241,0.3);'
            'border-radius:8px;padding:0.5rem 0.8rem;font-size:0.8rem;color:#818cf8;margin-bottom:0.3rem;">'
            '🤖 <b>model.pkl loaded</b></div>',
            unsafe_allow_html=True,
        )

    # ── Auto-train ──
    if st.session_state.df is not None and not st.session_state.trained:
        with st.spinner("⚙️ Training models…"):
            (
                st.session_state.best_name,
                st.session_state.best_model,
                st.session_state.best_scaler,
                st.session_state.all_results,
                st.session_state.X_train,
                st.session_state.X_test,
                st.session_state.y_train,
                st.session_state.y_test,
                st.session_state.X_cols,
            ) = train_models(st.session_state.df)
            st.session_state.trained = True
            if st.session_state.model is None:
                st.session_state.model  = st.session_state.best_model
                st.session_state.scaler = st.session_state.best_scaler

    st.markdown("---")
    st.markdown("#### 🧭 Navigation")
    pages = [
        "🏠 Home",
        "📊 Data Analysis",
        "📈 Visualizations",
        "🔮 Prediction",
        "⚡ Model Performance",
        "🔬 Advanced Analytics",
        "📥 Export",
    ]
    for p in pages:
        if st.button(p, key=f"nav_{p}"):
            st.session_state.page = p

    st.markdown("---")
    if st.session_state.trained:
        st.markdown(f"""
        <div style="background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.3);
                    border-radius:10px;padding:0.8rem 1rem;font-size:0.8rem;">
            <b style="color:#4ade80;">🏆 Models Trained</b><br>
            <span style="color:#94a3b8;">Best: <b style="color:#e2e8f0">{st.session_state.best_name}</b></span><br>
            <span style="color:#94a3b8;">Accuracy: <b style="color:#e2e8f0">{st.session_state.all_results[st.session_state.best_name]["accuracy"]:.1%}</b></span>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA GUARD
# ─────────────────────────────────────────────
def require_data():
    if st.session_state.df is None:
        st.markdown("""
        <div style="background:rgba(99,102,241,0.1);border:1px solid rgba(99,102,241,0.35);
                    border-radius:18px;padding:3rem;text-align:center;">
            <div style="font-size:4rem">📂</div>
            <h3 style="color:#818cf8;font-weight:700;margin:1rem 0 0.5rem;-webkit-text-fill-color:#818cf8;opacity:1;">No Dataset Loaded</h3>
            <p style="color:#94a3b8;-webkit-text-fill-color:#94a3b8;opacity:1;">Upload your <b style="color:#e2e8f0;-webkit-text-fill-color:#e2e8f0;">heart.csv</b> file in the sidebar to begin.</p>
        </div>
        """, unsafe_allow_html=True)
        return False
    return True

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 1 — HOME
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
if st.session_state.page == "🏠 Home":
    st.markdown("""
    <div class="page-header">
        <h1>❤️ Heart Disease AI Detection</h1>
        <p>Enterprise-Grade Machine Learning Dashboard for Cardiovascular Risk Assessment</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.df is not None:
        df = st.session_state.df

        # ── KPI Cards ──────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        pos = int(df["target"].sum())
        neg = len(df) - pos
        with c1:
            st.markdown(card("🗂️", f"{len(df):,}", "Total Records", "Complete dataset",
                             "#6366f1"), unsafe_allow_html=True)
        with c2:
            st.markdown(card("📋", f"{df.shape[1]}", "Features", "Including target",
                             "#06b6d4"), unsafe_allow_html=True)
        with c3:
            st.markdown(card("🔴", f"{pos:,}", "Heart Disease", f"{pos/len(df):.1%} of dataset",
                             "#f43f5e"), unsafe_allow_html=True)
        with c4:
            st.markdown(card("💚", f"{neg:,}", "No Disease", f"{neg/len(df):.1%} of dataset",
                             "#10b981"), unsafe_allow_html=True)

        if st.session_state.trained:
            st.markdown("<br>", unsafe_allow_html=True)
            best = st.session_state.all_results[st.session_state.best_name]
            c5, c6, c7, c8 = st.columns(4)
            with c5:
                st.markdown(card("🎯", f"{best['accuracy']:.1%}", "Best Accuracy",
                                 st.session_state.best_name, "#f59e0b"), unsafe_allow_html=True)
            with c6:
                st.markdown(card("📡", f"{best['recall']:.1%}", "Recall (Sensitivity)", "Disease Detection"), unsafe_allow_html=True)
            with c7:
                st.markdown(card("🧬", f"{best['precision']:.1%}", "Precision", "Positive Predictive"), unsafe_allow_html=True)
            with c8:
                st.markdown(card("🏅", f"{best['auc']:.3f}", "AUC-ROC Score", "Discriminative Power",
                                 "#a855f7"), unsafe_allow_html=True)

        # ── Target Distribution ─────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        col_l, col_r = st.columns([1, 1])

        with col_l:
            section("🎯 Target Distribution")
            tc = df["target"].value_counts().reset_index()
            tc.columns = ["target", "count"]
            tc["label"] = tc["target"].map({0: "No Disease 💚", 1: "Heart Disease ❤️"})
            fig = px.pie(tc, values="count", names="label",
                         color_discrete_sequence=["#10b981", "#f43f5e"],
                         hole=0.55)
            fig.update_traces(textposition="outside", textinfo="percent+label",
                              textfont=dict(color="#e2e8f0", size=13),
                              marker=dict(line=dict(color="#0a0e1a", width=3)))
            fig = apply_plot(fig, "Class Balance", 360)
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            section("🔬 Feature Quick Stats")
            stats = df.describe().T.reset_index().rename(columns={"index": "Feature"})
            stats = stats[["Feature", "count", "mean", "std", "min", "max"]]
            stats["mean"] = stats["mean"].round(2)
            stats["std"]  = stats["std"].round(2)
            stats = stats.round(2)
            st.dataframe(stats, use_container_width=True, hide_index=True, height=340)

        # ── Model Info ──────────────────────────────
        if st.session_state.trained:
            section("🤖 All Trained Models — Performance Overview")
            rows = []
            for name, r in st.session_state.all_results.items():
                rows.append({
                    "Model": name,
                    "Accuracy": f"{r['accuracy']:.1%}",
                    "Precision": f"{r['precision']:.1%}",
                    "Recall": f"{r['recall']:.1%}",
                    "F1-Score": f"{r['f1']:.1%}",
                    "AUC-ROC": f"{r['auc']:.3f}" if r['auc'] else "—",
                    "🏆": "✅ Best" if name == st.session_state.best_name else "",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        # Welcome screen
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;">
            <div style="font-size:5rem;margin-bottom:1rem">❤️‍🔬</div>
            <h2 style="color:#ffffff;font-size:2rem;font-weight:800;margin-bottom:0.5rem;text-shadow:none;-webkit-text-fill-color:#ffffff;opacity:1;">
                Welcome to HeartAI Pro
            </h2>
            <p style="color:#94a3b8;font-size:1.05rem;max-width:520px;margin:0 auto 2rem;-webkit-text-fill-color:#94a3b8;opacity:1;">
                Upload your <b>heart.csv</b> dataset via the sidebar to unlock all
                dashboard features — data analysis, model training, interactive
                visualizations, and real-time prediction.
            </p>
        </div>
        """, unsafe_allow_html=True)
        ca, cb, cc = st.columns(3)
        for col, icon, title, desc in [
            (ca, "📊", "Data Analysis", "Explore dataset statistics, correlations, and feature distributions."),
            (cb, "🔮", "AI Prediction", "Enter patient vitals and get an instant heart disease risk assessment."),
            (cc, "⚡", "Performance", "Compare 6 ML models with ROC curves, confusion matrices, and more."),
        ]:
            with col:
                st.markdown(f"""
                <div class="glass-box" style="text-align:center;padding:2rem 1.5rem;">
                    <div style="font-size:2.5rem;margin-bottom:0.8rem">{icon}</div>
                    <h4 style="color:#ffffff;font-weight:700;margin:0 0 0.5rem;-webkit-text-fill-color:#ffffff;opacity:1;">{title}</h4>
                    <p style="color:#94a3b8;font-size:0.88rem;margin:0;-webkit-text-fill-color:#94a3b8;opacity:1;">{desc}</p>
                </div>
                """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 2 — DATA ANALYSIS
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
elif st.session_state.page == "📊 Data Analysis":
    st.markdown("""
    <div class="page-header">
        <h1>📊 Data Analysis</h1>
        <p>In-depth exploration of the heart disease dataset</p>
    </div>
    """, unsafe_allow_html=True)

    if not require_data():
        st.stop()

    df = st.session_state.df

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🗃️ Dataset Preview", "🧹 Data Quality", "📐 Statistics", "🔗 Correlation"]
    )

    # ── Tab 1 ─────────────────────────────────
    with tab1:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown(card("📋", f"{df.shape[0]:,}", "Rows"), unsafe_allow_html=True)
        with col_b:
            st.markdown(card("🧮", f"{df.shape[1]}", "Columns"), unsafe_allow_html=True)
        with col_c:
            st.markdown(card("💾", f"{df.memory_usage(deep=True).sum()/1024:.1f} KB", "Memory"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        n_preview = st.slider("Rows to preview", 5, 50, 10)
        st.dataframe(df.head(n_preview), use_container_width=True)

        # Data types
        section("📦 Column Data Types")
        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.astype(str).values,
            "Non-Null": df.count().values,
            "Null": df.isnull().sum().values,
            "Unique": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    # ── Tab 2 ─────────────────────────────────
    with tab2:
        nulls = df.isnull().sum()
        dups  = df.duplicated().sum()

        c1, c3 = st.columns(2)
        with c1:
            st.markdown(card("✅", f"{int(nulls.sum())}", "Missing Values",
                             "All columns clean" if nulls.sum() == 0 else "⚠️ Check below"), unsafe_allow_html=True)
        with c3:
            completeness = (1 - df.isnull().sum().sum() / df.size) * 100
            st.markdown(card("💯", f"{completeness:.1f}%", "Data Completeness"), unsafe_allow_html=True)

        section("🔍 Missing Values Heatmap")
        null_df = pd.DataFrame({
            "Feature": df.columns,
            "Missing": df.isnull().sum().values,
            "% Missing": (df.isnull().mean() * 100).values.round(2),
        })
        fig = px.bar(null_df, x="Feature", y="Missing",
                     color="% Missing",
                     color_continuous_scale=["#10b981", "#f59e0b", "#f43f5e"],
                     text="Missing")
        fig.update_traces(textposition="outside")
        fig = apply_plot(fig, "Missing Values per Feature")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3 ─────────────────────────────────
    with tab3:
        section("📐 Statistical Summary")
        desc = df.describe().T.round(3).reset_index().rename(columns={"index": "Feature"})
        st.dataframe(desc, use_container_width=True, hide_index=True)

        section("📊 Feature-wise Box Plot")
        feat = st.selectbox("Select feature", [c for c in df.columns if c != "target"], key="box_feat")
        fig = px.box(df, y=feat, color="target",
                     color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                     category_orders={"target": [0, 1]},
                     labels={"target": "Target (0=No, 1=Yes)"},
                     points="outliers")
        fig = apply_plot(fig, f"{feat} Distribution by Target")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 4 ─────────────────────────────────
    with tab4:
        section("🔗 Correlation Matrix")
        corr = df.corr(numeric_only=True).round(2)
        fig = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale=[[0, "#0f172a"], [0.5, "#6366f1"], [1, "#f43f5e"]],
            zmid=0,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont=dict(size=9, color="white"),
            hoverongaps=False,
            showscale=True,
        ))
        fig = apply_plot(fig, "Feature Correlation Heatmap", height=560)
        st.plotly_chart(fig, use_container_width=True)

        section("🎯 Correlation with Target")
        target_corr = df.corr(numeric_only=True)["target"].drop("target").sort_values()
        colors = ["#f43f5e" if v > 0 else "#10b981" for v in target_corr.values]
        fig = go.Figure(go.Bar(
            x=target_corr.values, y=target_corr.index,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0a0e1a", width=1)),
            text=target_corr.round(3).values,
            textposition="outside",
            textfont=dict(color="#e2e8f0"),
        ))
        fig = apply_plot(fig, "Correlation of Each Feature with Target (Heart Disease)", height=400)
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 3 — VISUALIZATIONS
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
elif st.session_state.page == "📈 Visualizations":
    st.markdown("""
    <div class="page-header">
        <h1>📈 Interactive Visualizations</h1>
        <p>Rich plotly charts for comprehensive data exploration</p>
    </div>
    """, unsafe_allow_html=True)

    if not require_data():
        st.stop()

    df = st.session_state.df
    num_cols = [c for c in df.columns if c != "target"]

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Distributions", "🔵 Scatter", "🎻 Box & Violin",
        "🌡️ Heatmaps", "✨ Feature Importance"
    ])

    # ── Tab 1 ─────────────────────────────────
    with tab1:
        section("📊 Histogram + KDE — All Features")
        n_col = st.slider("Columns per row", 2, 4, 3, key="hist_cols")
        fig = make_subplots(
            rows=(len(num_cols) + n_col - 1) // n_col,
            cols=n_col,
            subplot_titles=num_cols,
            vertical_spacing=0.08,
            horizontal_spacing=0.06,
        )
        for i, col in enumerate(num_cols):
            r, c = divmod(i, n_col)
            d0 = df[df["target"] == 0][col]
            d1 = df[df["target"] == 1][col]
            for d, clr, nm in [(d0, "#10b981", "No Disease"), (d1, "#f43f5e", "Disease")]:
                fig.add_trace(go.Histogram(
                    x=d, name=nm, marker_color=clr, opacity=0.7,
                    showlegend=(i == 0),
                    histnorm="probability density",
                ), row=r + 1, col=c + 1)
        fig.update_layout(**PLOT_LAYOUT, height=250 * ((len(num_cols) + n_col - 1) // n_col),
                          title="Feature Distributions by Target")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2 ─────────────────────────────────
    with tab2:
        section("🔵 Scatter Plot Explorer")
        c1, c2, c3 = st.columns(3)
        with c1: x_ax = st.selectbox("X Axis", num_cols, index=0, key="sc_x")
        with c2: y_ax = st.selectbox("Y Axis", num_cols, index=7, key="sc_y")
        with c3: sz_ax = st.selectbox("Size by", ["—"] + num_cols, index=0, key="sc_sz")

        sz = sz_ax if sz_ax != "—" else None
        fig = px.scatter(
            df, x=x_ax, y=y_ax, color="target",
            color_discrete_map={0: "#10b981", 1: "#f43f5e"},
            labels={"target": "Target"},
            size=sz, size_max=14,
            opacity=0.75,
        )
        fig = apply_plot(fig, f"{x_ax} vs {y_ax}", height=480)
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3 ─────────────────────────────────
    with tab3:
        c_l, c_r = st.columns(2)
        with c_l:
            section("📦 Box Plots")
            bp_feat = st.selectbox("Feature", num_cols, key="bp_feat")
            fig = px.box(df, y=bp_feat, color="target",
                         color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                         points="all", notched=True)
            fig = apply_plot(fig, f"{bp_feat} — Box Plot", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with c_r:
            section("🎻 Violin Plots")
            vp_feat = st.selectbox("Feature", num_cols, key="vp_feat")
            fig = px.violin(df, y=vp_feat, color="target",
                            color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                            box=True, points="all")
            fig = apply_plot(fig, f"{vp_feat} — Violin Plot", height=400)
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 4 ─────────────────────────────────
    with tab4:
        section("🌡️ Correlation Heatmap")
        corr = df.corr(numeric_only=True).round(2)
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns,
            colorscale="RdBu", zmid=0,
            text=corr.values.round(2), texttemplate="%{text}",
            textfont=dict(size=9),
        ))
        fig = apply_plot(fig, "Full Correlation Matrix", height=550)
        st.plotly_chart(fig, use_container_width=True)

        section("📊 Pair Plot (Selected Features)")
        pair_feats = st.multiselect("Choose features (3-6 recommended)",
                                    num_cols, default=num_cols[:5], key="pair")
        if len(pair_feats) >= 2:
            fig = px.scatter_matrix(df, dimensions=pair_feats, color="target",
                                    color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                                    opacity=0.6)
            fig.update_traces(diagonal_visible=False, showupperhalf=False)
            fig = apply_plot(fig, "Scatter Matrix", height=600)
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 5 ─────────────────────────────────
    with tab5:
        if st.session_state.trained:
            section("✨ Feature Importance — Best Model")
            best = st.session_state.best_model
            if hasattr(best, "feature_importances_"):
                fi = pd.Series(best.feature_importances_,
                               index=st.session_state.X_cols.columns).sort_values()
                clr = px.colors.sample_colorscale("RdPu", np.linspace(0.3, 1, len(fi)))
                fig = go.Figure(go.Bar(
                    x=fi.values, y=fi.index, orientation="h",
                    marker=dict(color=clr, line=dict(color="#0a0e1a", width=1)),
                    text=fi.round(4).values, textposition="outside",
                    textfont=dict(color="#e2e8f0"),
                ))
                fig = apply_plot(fig, f"Feature Importances ({st.session_state.best_name})", height=450)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Feature importance not available for this model type.")
        else:
            st.info("Upload data and allow training to see feature importances.")

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 4 — PREDICTION
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
elif st.session_state.page == "🔮 Prediction":
    st.markdown("""
    <div class="page-header">
        <h1>🔮 Heart Disease Prediction</h1>
        <p>Enter patient vitals to get an AI-powered cardiovascular risk assessment</p>
    </div>
    """, unsafe_allow_html=True)

    if not require_data():
        st.stop()

    if not st.session_state.trained:
        st.warning("⏳ Model is still training. Please wait a moment.")
        st.stop()

    df = st.session_state.df

    st.markdown('<div class="glass-box">', unsafe_allow_html=True)
    section("🩺 Patient Vitals Input")

    cols = [c for c in df.columns if c != "target"]
    input_vals = {}
    form_cols = st.columns(3)

    for i, col in enumerate(cols):
        mn, mx = float(df[col].min()), float(df[col].max())
        med = float(df[col].median())
        lbl = FEATURE_LABELS.get(col, col.replace("_", " ").title())
        step = 1.0 if df[col].dtype == int else 0.1

        with form_cols[i % 3]:
            if df[col].nunique() <= 5:
                opts = sorted(df[col].unique().tolist())
                val = st.selectbox(lbl, opts, index=opts.index(int(med)) if int(med) in opts else 0,
                                   key=f"inp_{col}")
            else:
                val = st.number_input(lbl, min_value=mn, max_value=mx,
                                      value=med, step=step, key=f"inp_{col}")
            input_vals[col] = val

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔮 Predict Risk", key="predict_btn"):
        input_df = pd.DataFrame([input_vals])
        model  = st.session_state.model  or st.session_state.best_model
        scaler = st.session_state.scaler or st.session_state.best_scaler

        try:
            inp_scaled = scaler.transform(input_df)
        except Exception:
            inp_scaled = input_df.values

        pred  = model.predict(inp_scaled)[0]
        prob  = model.predict_proba(inp_scaled)[0] if hasattr(model, "predict_proba") else [0.5, 0.5]
        risk_pct = prob[1] * 100

        if pred == 1:
            st.markdown(f"""
            <div class="pred-positive">
                <div style="font-size:3.5rem;margin-bottom:0.5rem">⚠️</div>
                <h2>Heart Disease Detected</h2>
                <p style="font-size:1.1rem;margin:0.5rem 0 0;">
                    Risk Probability: <b style="color:#fca5a5;font-size:1.3rem">{risk_pct:.1f}%</b>
                </p>
                <p style="margin-top:0.8rem">Please consult a cardiologist immediately for further evaluation.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-negative">
                <div style="font-size:3.5rem;margin-bottom:0.5rem">✅</div>
                <h2>No Heart Disease Detected</h2>
                <p style="font-size:1.1rem;margin:0.5rem 0 0;">
                    Risk Probability: <b style="color:#86efac;font-size:1.3rem">{risk_pct:.1f}%</b>
                </p>
                <p style="margin-top:0.8rem">Results look healthy. Maintain a balanced lifestyle.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        ca, cb, cc, cd = st.columns(4)
        with ca: st.markdown(card("🔴", f"{risk_pct:.1f}%", "Risk Score"), unsafe_allow_html=True)
        with cb: st.markdown(card("💚", f"{prob[0]*100:.1f}%", "Healthy Probability"), unsafe_allow_html=True)
        with cc: st.markdown(card("🔮", "Heart Disease" if pred else "No Disease", "Prediction"), unsafe_allow_html=True)
        with cd: st.markdown(card("🧠", type(model).__name__, "Model Used"), unsafe_allow_html=True)

        # ── Gauge chart ────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk_pct,
            number={"suffix": "%", "font": {"color": "#f1f5f9", "size": 32}},
            delta={"reference": 50, "increasing": {"color": "#f43f5e"},
                   "decreasing": {"color": "#10b981"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1,
                         "tickcolor": "#64748b", "tickfont": {"color": "#64748b"}},
                "bar": {"color": "#f43f5e" if pred else "#10b981", "thickness": 0.25},
                "bgcolor": "rgba(15,23,42,0.5)",
                "borderwidth": 2,
                "bordercolor": "rgba(99,102,241,0.3)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16,185,129,0.15)"},
                    {"range": [30, 65], "color": "rgba(245,158,11,0.15)"},
                    {"range": [65, 100], "color": "rgba(244,63,94,0.15)"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 4},
                    "thickness": 0.75, "value": 50,
                },
            },
            title={"text": "Cardiovascular Risk Score", "font": {"color": "#94a3b8", "size": 15}},
        ))
        fig.update_layout(**PLOT_LAYOUT, height=320)
        st.plotly_chart(fig, use_container_width=True)

        # ── Download Report ────────────────────
        report_lines = [
            "HEART DISEASE PREDICTION REPORT",
            "=" * 40,
            f"Prediction  : {'Heart Disease DETECTED' if pred else 'No Heart Disease'}",
            f"Risk Score  : {risk_pct:.2f}%",
            f"Model Used  : {type(model).__name__}",
            "",
            "PATIENT INPUT VALUES",
            "-" * 40,
        ] + [f"  {k:20s}: {v}" for k, v in input_vals.items()]
        report_str = "\n".join(report_lines)
        st.download_button(
            "📥 Download Prediction Report",
            data=report_str,
            file_name="heart_prediction_report.txt",
            mime="text/plain",
        )

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 5 — MODEL PERFORMANCE
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
elif st.session_state.page == "⚡ Model Performance":
    st.markdown("""
    <div class="page-header">
        <h1>⚡ Model Performance</h1>
        <p>Detailed evaluation metrics and diagnostic plots for all trained models</p>
    </div>
    """, unsafe_allow_html=True)

    if not require_data() or not st.session_state.trained:
        st.stop()

    results  = st.session_state.all_results
    best_nm  = st.session_state.best_name

    # ── Model selector ─────────────────────────
    model_sel = st.selectbox("Select model to inspect",
                             list(results.keys()), key="perf_model_sel")
    r = results[model_sel]

    # ── KPI row ────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    for col, icon, val, lbl, acc in [
        (k1, "🎯", f"{r['accuracy']:.1%}", "Accuracy", "#f59e0b"),
        (k2, "📡", f"{r['recall']:.1%}", "Recall", "#a855f7"),
        (k3, "🧬", f"{r['precision']:.1%}", "Precision", "#06b6d4"),
        (k4, "🏅", f"{r['f1']:.1%}", "F1-Score", "#10b981"),
        (k5, "🌟", f"{r['auc']:.3f}" if r['auc'] else "—", "AUC-ROC", "#f43f5e"),
    ]:
        with col:
            st.markdown(card(icon, val, lbl, accent=acc), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns(2)

    # ── Confusion Matrix ───────────────────────
    with left:
        section("🟥 Confusion Matrix")
        cm = confusion_matrix(r["y_test"], r["y_pred"])
        fig = px.imshow(
            cm, text_auto=True,
            labels=dict(x="Predicted", y="Actual"),
            x=["No Disease (0)", "Disease (1)"],
            y=["No Disease (0)", "Disease (1)"],
            color_continuous_scale=[[0, "#0f172a"], [0.5, "#6366f1"], [1, "#f43f5e"]],
        )
        fig.update_traces(textfont=dict(size=18, color="white"))
        fig = apply_plot(fig, "Confusion Matrix", height=360)
        st.plotly_chart(fig, use_container_width=True)

    # ── ROC Curve ──────────────────────────────
    with right:
        section("📈 ROC Curve")
        if r["y_prob"] is not None:
            fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line=dict(color="#475569", dash="dash", width=1.5),
                name="Random Classifier",
            ))
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", fill="tozeroy",
                fillcolor="rgba(244,63,94,0.12)",
                line=dict(color="#f43f5e", width=2.5),
                name=f"ROC (AUC = {r['auc']:.3f})",
            ))
            fig = apply_plot(fig, "ROC — Receiver Operating Characteristic", height=360)
            fig.update_xaxes(title_text="False Positive Rate")
            fig.update_yaxes(title_text="True Positive Rate")
            st.plotly_chart(fig, use_container_width=True)

    # ── All Models Comparison ──────────────────
    section("🏁 All Models — Side-by-Side Accuracy")
    cmp = pd.DataFrame([
        {"Model": n, "Accuracy": v["accuracy"], "Recall": v["recall"],
         "Precision": v["precision"], "F1": v["f1"], "AUC": v["auc"]}
        for n, v in results.items()
    ])
    fig = go.Figure()
    metrics_show = ["Accuracy", "Recall", "Precision", "F1", "AUC"]
    for i, m in enumerate(metrics_show):
        fig.add_trace(go.Bar(
            name=m, x=cmp["Model"], y=cmp[m],
            marker_color=PALETTE[i],
            text=cmp[m].round(3), textposition="outside",
            textfont=dict(color="#e2e8f0", size=9),
        ))
    fig.update_layout(**PLOT_LAYOUT, barmode="group",
                      title="Model Comparison — All Metrics", height=480)
    st.plotly_chart(fig, use_container_width=True)

    # ── ROC all models ─────────────────────────
    section("📈 ROC Curves — All Models")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color="#475569", dash="dash"), name="Random"))
    for i, (nm, rv) in enumerate(results.items()):
        if rv["y_prob"] is not None:
            fpr_, tpr_, _ = roc_curve(rv["y_test"], rv["y_prob"])
            fig.add_trace(go.Scatter(
                x=fpr_, y=tpr_, mode="lines",
                line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                name=f"{nm} (AUC={rv['auc']:.3f})",
            ))
    fig = apply_plot(fig, "ROC Curves — All Models", height=480)
    st.plotly_chart(fig, use_container_width=True)

    # ── Classification Report ──────────────────
    with st.expander("📋 Full Classification Report"):
        rpt = classification_report(r["y_test"], r["y_pred"],
                                    target_names=["No Disease", "Heart Disease"])
        st.code(rpt)

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 6 — ADVANCED ANALYTICS
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
elif st.session_state.page == "🔬 Advanced Analytics":
    st.markdown("""
    <div class="page-header">
        <h1>🔬 Advanced Analytics</h1>
        <p>Outlier detection, deep correlation explorer, and data insights</p>
    </div>
    """, unsafe_allow_html=True)

    if not require_data():
        st.stop()

    df = st.session_state.df
    num_cols = [c for c in df.columns if c != "target"]

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Outlier Detection", "🔗 Correlation Explorer",
        "💡 Data Insights", "📊 Age & Demographics"
    ])

    # ── Tab 1 — Outliers ──────────────────────
    with tab1:
        section("🔍 IQR-Based Outlier Detection")
        outlier_data = []
        for col in num_cols:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            n_out = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
            outlier_data.append({"Feature": col, "Outliers": n_out,
                                  "% Outliers": round(n_out / len(df) * 100, 2),
                                  "IQR": round(IQR, 3), "Q1": round(Q1, 3), "Q3": round(Q3, 3)})
        out_df = pd.DataFrame(outlier_data).sort_values("% Outliers", ascending=False)
        st.dataframe(out_df, use_container_width=True, hide_index=True)

        section("📦 Box Plot — Outlier Visualization")
        out_feat = st.selectbox("Feature to inspect", num_cols, key="out_feat")
        fig = px.box(df, y=out_feat, color="target",
                     color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                     points="all", notched=True,
                     labels={"target": "0=No Disease / 1=Disease"})
        fig = apply_plot(fig, f"Outlier View — {out_feat}", height=420)
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2 — Correlation Explorer ──────────
    with tab2:
        section("🔗 Pairwise Correlation Explorer")
        c1, c2 = st.columns(2)
        with c1: feat_a = st.selectbox("Feature A", num_cols, index=0, key="corr_a")
        with c2: feat_b = st.selectbox("Feature B", num_cols, index=7, key="corr_b")

        corr_val = df[[feat_a, feat_b]].corr().iloc[0, 1]
        st.markdown(f"""
        <div class="glass-box" style="text-align:center;padding:1rem 2rem;">
            <span style="font-size:1.1rem;color:#94a3b8;">Pearson Correlation:</span>
            <span style="font-size:2.2rem;font-weight:800;color:{'#f43f5e' if corr_val > 0 else '#10b981'};margin-left:0.5rem">
                {corr_val:.4f}
            </span>
        </div>
        """, unsafe_allow_html=True)

        fig = px.scatter(df, x=feat_a, y=feat_b, color="target",
                         color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                         opacity=0.7,
                         marginal_x="histogram", marginal_y="histogram")
        fig = apply_plot(fig, f"{feat_a} vs {feat_b} with Trend Lines", height=500)
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3 — Insights ──────────────────────
    with tab3:
        section("💡 Automated Data Insights")

        insights = []
        pos_rate = df["target"].mean()
        insights.append(f"📌 Overall heart disease prevalence: **{pos_rate:.1%}** of patients.")

        avg_age_pos = df[df["target"] == 1]["age"].mean()
        avg_age_neg = df[df["target"] == 0]["age"].mean()
        insights.append(f"🔴 Average age with disease: **{avg_age_pos:.1f}** vs **{avg_age_neg:.1f}** (no disease).")

        male_rate = df[df["sex"] == 1]["target"].mean()
        fem_rate  = df[df["sex"] == 0]["target"].mean()
        insights.append(f"👨 Males: **{male_rate:.1%}** disease rate | 👩 Females: **{fem_rate:.1%}** disease rate.")

        cp_rates = df.groupby("cp")["target"].mean()
        insights.append(f"💔 Chest pain type 2 has highest disease rate: **{cp_rates.max():.1%}**.")

        for insight in insights:
            st.markdown(f"""
            <div class="glass-box" style="padding:0.9rem 1.4rem;margin-bottom:0.7rem;">
                <p style="margin:0;color:#e2e8f0;-webkit-text-fill-color:#e2e8f0;opacity:1;">{insight}</p>
            </div>
            """, unsafe_allow_html=True)

        # Feature importance bar
        if st.session_state.trained:
            section("🏆 Top Influential Features")
            best = st.session_state.best_model
            if hasattr(best, "feature_importances_"):
                fi = pd.Series(best.feature_importances_,
                               index=st.session_state.X_cols.columns).sort_values(ascending=False)
                fig = go.Figure(go.Bar(
                    x=fi.index, y=fi.values,
                    marker=dict(
                        color=fi.values,
                        colorscale="RdPu",
                        showscale=False,
                        line=dict(color="#0a0e1a", width=1),
                    ),
                    text=fi.round(4).values,
                    textposition="outside",
                    textfont=dict(color="#e2e8f0"),
                ))
                fig = apply_plot(fig, "Top Feature Importances", height=380)
                st.plotly_chart(fig, use_container_width=True)

    # ── Tab 4 — Demographics ──────────────────
    with tab4:
        section("👥 Age & Sex Distribution")
        fig = px.histogram(df, x="age", color="target",
                           color_discrete_map={0: "#10b981", 1: "#f43f5e"},
                           nbins=20, barmode="overlay", opacity=0.75,
                           labels={"target": "0=No Disease / 1=Disease"})
        fig = apply_plot(fig, "Age Distribution by Heart Disease Status", height=400)
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            sex_target = df.groupby(["sex", "target"]).size().reset_index(name="count")
            sex_target["sex_label"]    = sex_target["sex"].map({1: "Male", 0: "Female"})
            sex_target["target_label"] = sex_target["target"].map({0: "No Disease", 1: "Disease"})
            fig = px.bar(sex_target, x="sex_label", y="count", color="target_label",
                         color_discrete_map={"No Disease": "#10b981", "Disease": "#f43f5e"},
                         barmode="group", labels={"sex_label": "Sex", "count": "Count"})
            fig = apply_plot(fig, "Disease Prevalence by Sex", height=380)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            df_cp = df.groupby("cp")["target"].value_counts(normalize=True).unstack().reset_index()
            df_cp.columns = ["cp", "No Disease", "Disease"]
            fig = px.bar(df_cp, x="cp", y=["No Disease", "Disease"],
                         barmode="stack",
                         color_discrete_map={"No Disease": "#10b981", "Disease": "#f43f5e"},
                         labels={"cp": "Chest Pain Type", "value": "Proportion"})
            fig = apply_plot(fig, "Disease Rate by Chest Pain Type", height=380)
            st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#  PAGE 7 — EXPORT
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
elif st.session_state.page == "📥 Export":
    st.markdown("""
    <div class="page-header">
        <h1>📥 Export Center</h1>
        <p>Download datasets, model results, and analytics reports</p>
    </div>
    """, unsafe_allow_html=True)

    if not require_data():
        st.stop()

    df = st.session_state.df

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    # ── Original Dataset ───────────────────────
    with c1:
        st.markdown("""
        <div class="glass-box" style="text-align:center;padding:2rem 1.5rem;">
            <div style="font-size:2.5rem;margin-bottom:0.8rem">📊</div>
            <h4 style="color:#ffffff;font-weight:700;-webkit-text-fill-color:#ffffff;margin:0 0 0.4rem;opacity:1;">Original Dataset</h4>
            <p style="color:#94a3b8;-webkit-text-fill-color:#94a3b8;font-size:0.85rem;margin:0 0 1.2rem;opacity:1;">Full heart.csv as uploaded</p>
        </div>
        """, unsafe_allow_html=True)
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button("⬇️ Download Dataset CSV", data=csv_bytes,
                           file_name="heart_dataset.csv", mime="text/csv")

    # ── Model Performance Report ───────────────
    with c2:
        st.markdown("""
        <div class="glass-box" style="text-align:center;padding:2rem 1.5rem;">
            <div style="font-size:2.5rem;margin-bottom:0.8rem">📋</div>
            <h4 style="color:#ffffff;font-weight:700;-webkit-text-fill-color:#ffffff;margin:0 0 0.4rem;opacity:1;">Performance Report</h4>
            <p style="color:#94a3b8;-webkit-text-fill-color:#94a3b8;font-size:0.85rem;margin:0 0 1.2rem;opacity:1;">All models — metrics summary</p>
        </div>
        """, unsafe_allow_html=True)
        if st.session_state.trained:
            perf_rows = []
            for nm, rv in st.session_state.all_results.items():
                perf_rows.append({
                    "Model": nm, "Accuracy": rv["accuracy"],
                    "Precision": rv["precision"], "Recall": rv["recall"],
                    "F1": rv["f1"], "AUC": rv["auc"],
                })
            perf_df = pd.DataFrame(perf_rows)
            st.download_button("⬇️ Download Performance CSV",
                               data=perf_df.to_csv(index=False).encode(),
                               file_name="model_performance.csv", mime="text/csv")
        else:
            st.info("Train models first.")

    # ── Statistical Summary ────────────────────
    with c3:
        st.markdown("""
        <div class="glass-box" style="text-align:center;padding:2rem 1.5rem;">
            <div style="font-size:2.5rem;margin-bottom:0.8rem">📐</div>
            <h4 style="color:#ffffff;font-weight:700;-webkit-text-fill-color:#ffffff;margin:0 0 0.4rem;opacity:1;">Statistical Summary</h4>
            <p style="color:#94a3b8;-webkit-text-fill-color:#94a3b8;font-size:0.85rem;margin:0 0 1.2rem;opacity:1;">Descriptive stats of all features</p>
        </div>
        """, unsafe_allow_html=True)
        stats_csv = df.describe().T.reset_index().rename(columns={"index": "Feature"})
        st.download_button("⬇️ Download Stats CSV",
                           data=stats_csv.to_csv(index=False).encode(),
                           file_name="statistical_summary.csv", mime="text/csv")

    # ── Predictions on Full Dataset ────────────
    if st.session_state.trained:
        section("🔮 Generate Predictions on Full Dataset")
        if st.button("🚀 Generate All Predictions", key="gen_preds"):
            X_full = df.drop("target", axis=1)
            model  = st.session_state.model  or st.session_state.best_model
            scaler = st.session_state.scaler or st.session_state.best_scaler
            try:
                X_sc = scaler.transform(X_full)
            except Exception:
                X_sc = X_full.values

            preds = model.predict(X_sc)
            probs = model.predict_proba(X_sc)[:, 1] if hasattr(model, "predict_proba") else np.full(len(X_full), 0.5)

            out_df = df.copy()
            out_df["Predicted"]     = preds
            out_df["Risk_Prob_%"]   = (probs * 100).round(2)
            out_df["Risk_Label"]    = out_df["Predicted"].map({0: "No Disease", 1: "Heart Disease"})

            st.dataframe(out_df.head(20), use_container_width=True)
            st.download_button("⬇️ Download Full Predictions CSV",
                               data=out_df.to_csv(index=False).encode(),
                               file_name="heart_disease_predictions.csv", mime="text/csv")

    # ── Full Text Report ───────────────────────
    section("📄 Full Project Report (Text)")
    if st.session_state.trained:
        best_r = st.session_state.all_results[st.session_state.best_name]
        report = f"""
HEART DISEASE DETECTION — FULL PROJECT REPORT
{"=" * 55}

DATASET SUMMARY
  Total Records   : {len(df):,}
  Total Features  : {df.shape[1]}
  Heart Disease   : {int(df['target'].sum()):,} ({df['target'].mean():.1%})
  No Disease      : {int((df['target'] == 0).sum()):,} ({(df['target'] == 0).mean():.1%})
  Missing Values  : {int(df.isnull().sum().sum())}
  Duplicate Rows  : {int(df.duplicated().sum())}

BEST MODEL
  Name            : {st.session_state.best_name}
  Accuracy        : {best_r['accuracy']:.4f}
  Precision       : {best_r['precision']:.4f}
  Recall          : {best_r['recall']:.4f}
  F1-Score        : {best_r['f1']:.4f}
  AUC-ROC         : {best_r['auc']:.4f}

ALL MODELS PERFORMANCE
{"-" * 55}
{"Model":<30} {"Acc":>6} {"Prec":>6} {"Rec":>6} {"F1":>6} {"AUC":>7}
{"-" * 55}
""" + "\n".join([
            f"{n:<30} {v['accuracy']:>6.3f} {v['precision']:>6.3f} "
            f"{v['recall']:>6.3f} {v['f1']:>6.3f} {str(round(v['auc'], 3)) if v['auc'] else 'N/A':>7}"
            for n, v in st.session_state.all_results.items()
        ]) + "\n\n[Report generated by HeartAI Pro Dashboard]"

        st.download_button("⬇️ Download Full Report (.txt)",
                           data=report.encode(),
                           file_name="heartai_full_report.txt", mime="text/plain")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<hr>
<div style="text-align:center;padding:1rem 0 0.5rem;color:#64748b;-webkit-text-fill-color:#64748b;font-size:0.78rem;opacity:1;">
    ❤️ <b style="color:#f43f5e;-webkit-text-fill-color:#f43f5e;">HeartAI Pro</b> — Enterprise Heart Disease Detection Dashboard &nbsp;|&nbsp;
    Built with Streamlit &amp; Plotly &nbsp;|&nbsp;
    <span style="color:#6366f1">v2.0.0</span>
</div>
""", unsafe_allow_html=True)
