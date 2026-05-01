import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import glob
from sklearn.linear_model import LogisticRegression
from app_pages import (
    page_home, page_analysis, page_predict,
    page_batch_predict, page_feature_guide,
)

# ── Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;color:#c9d1d9}
.stApp{background-color:#0e1117}
h1{font-size:28px!important;font-weight:700!important;color:#f0f2f5!important;margin-bottom:4px!important;padding-bottom:0!important}
h2{font-size:20px!important;font-weight:600!important;color:#f0f2f5!important;margin-top:32px!important;margin-bottom:16px!important}
h3{font-size:16px!important;font-weight:600!important;color:#f0f2f5!important;margin-top:24px!important;margin-bottom:16px!important;border-top:1px solid #2d3139;padding-top:16px}
p,span,div{font-size:14px;font-weight:400;color:#c9d1d9}
.subtitle{font-size:14px;color:#8b949e;margin-bottom:32px}
.card{background-color:#1a1d23;border:1px solid #2d3139;border-radius:8px;padding:20px;margin-bottom:24px}
.metric-card{background-color:#1a1d23;border:1px solid #2d3139;border-radius:8px;padding:20px;margin-bottom:24px;border-left:3px solid #4f8ff7}
.metric-label{font-size:11px;font-weight:500;color:#8b949e;text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px}
.metric-value{font-size:28px;font-weight:700;color:#f0f2f5}
.method-card{background-color:#1a1d23;border:1px solid #2d3139;border-radius:8px;padding:20px;margin-bottom:24px;display:flex;align-items:flex-start}
.method-circle{background-color:rgba(79,143,247,.1);color:#4f8ff7;border:1px solid #4f8ff7;width:24px;height:24px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;margin-right:16px;flex-shrink:0}
.method-title{font-size:16px;font-weight:600;color:#f0f2f5;margin-bottom:4px}
.method-desc{font-size:14px;color:#8b949e}
hr{border-color:#2d3139!important;border-width:1px!important;margin:24px 0!important}
.sidebar-title{font-size:18px;font-weight:600;color:#f0f2f5;margin-bottom:16px}
.sidebar-label{font-size:11px;font-weight:500;color:#8b949e;text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px;margin-top:16px}
.sidebar-value{font-size:14px;color:#c9d1d9}
.plot-caption{font-size:13px!important;color:#8b949e!important;margin-top:12px!important;text-align:center}
.result-card-pass{border-left:4px solid #22c55e!important}
.result-card-fail{border-left:4px solid #ef4444!important}
.result-text-pass{font-size:32px;font-weight:700;color:#22c55e}
.result-text-fail{font-size:32px;font-weight:700;color:#ef4444}
.confidence-text{font-size:16px;color:#8b949e}
.prob-label{font-size:12px;font-weight:500;color:#c9d1d9;margin-bottom:4px;display:flex;justify-content:space-between}
.prob-bar-bg{width:100%;background-color:#2d3139;border-radius:4px;height:8px;margin-bottom:16px;overflow:hidden}
.prob-bar-fill-fail{background-color:#ef4444;height:100%}
.prob-bar-fill-pass{background-color:#22c55e;height:100%}
.stButton>button{background-color:#4f8ff7;color:white;font-weight:600;border-radius:6px;border:none;padding:10px 24px;width:100%}
.stButton>button:hover{background-color:#3b76d6;color:white;border:none}
</style>
""", unsafe_allow_html=True)

# ── Load Core Artifacts ──────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        default_model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        label_encoders = joblib.load("label_encoders.pkl")
        with open("model_metadata.json", "r") as f:
            metadata = json.load(f)
        feature_columns = joblib.load("feature_columns.pkl")
        if isinstance(default_model, LogisticRegression) and not hasattr(default_model, "multi_class"):
            default_model.multi_class = "auto"
        return default_model, scaler, label_encoders, metadata, feature_columns
    except FileNotFoundError:
        return None, None, None, None, None
    except Exception:
        return None, None, None, None, None

default_model, scaler, label_encoders, metadata, feature_columns = load_artifacts()

if default_model is None:
    st.error("Model artifacts not found. Run the pipeline first.")
    st.stop()

# ── Discover Available Models ────────────────────────────────────────
@st.cache_resource
def discover_models(metadata_dict):
    """Return dict of {display_name: filepath} for all available models."""
    available = {}
    models_dir = "models"
    best_name = metadata_dict.get("model_name", "Best Model")
    all_results = metadata_dict.get("all_model_results", {})

    if os.path.isdir(models_dir):
        for pkl_path in sorted(glob.glob(os.path.join(models_dir, "*.pkl"))):
            basename = os.path.splitext(os.path.basename(pkl_path))[0]
            # Convert filename back to display name
            display = basename.replace("_", " ").title()
            # Try to find accuracy from metadata
            acc = None
            for mname, minfo in all_results.items():
                if mname.lower().replace(" ", "_") == basename:
                    acc = minfo.get("accuracy")
                    display = mname  # use exact metadata name
                    break
            if acc is not None:
                label = f"{display} ({acc:.1%})"
            else:
                label = display
            available[label] = pkl_path

    if not available:
        # Fallback: only default model
        acc = metadata_dict.get("accuracy", 0)
        available[f"Best Model - {best_name} ({acc:.1%})"] = "model.pkl"

    return available

available_models = discover_models(metadata)

# ── Sidebar ──────────────────────────────────────────────────────────
st.sidebar.markdown('<div class="sidebar-title">Student Performance Predictor</div>', unsafe_allow_html=True)
st.sidebar.markdown("<hr/>", unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", ["Home", "Analysis", "Predict", "Batch Predict", "Feature Guide"], label_visibility="collapsed")
st.sidebar.markdown("<hr/>", unsafe_allow_html=True)

# Model selector
st.sidebar.markdown('<div class="sidebar-label">MODEL SELECTION</div>', unsafe_allow_html=True)
model_options = list(available_models.keys())

# Default to best model
best_name = metadata.get("model_name", "")
default_idx = 0
for i, opt in enumerate(model_options):
    if best_name.lower() in opt.lower():
        default_idx = i
        break

selected_model_label = st.sidebar.selectbox(
    "Select model", model_options, index=default_idx, label_visibility="collapsed"
)

# Load the selected model
@st.cache_resource
def load_model_from_path(path):
    m = joblib.load(path)
    if isinstance(m, LogisticRegression) and not hasattr(m, "multi_class"):
        m.multi_class = "auto"
    return m

selected_path = available_models[selected_model_label]
try:
    active_model = load_model_from_path(selected_path)
except Exception:
    st.sidebar.warning("Failed to load selected model. Using default.")
    active_model = default_model

# Derive display name (strip accuracy percentage)
model_display_name = selected_model_label.rsplit(" (", 1)[0] if " (" in selected_model_label else selected_model_label

# Sidebar model info
st.sidebar.markdown("<hr/>", unsafe_allow_html=True)

# Look up accuracy/f1 for the selected model
all_results = metadata.get("all_model_results", {})
sel_acc = metadata.get("accuracy", 0)
sel_f1 = metadata.get("f1_score", 0)
for mname, minfo in all_results.items():
    if mname.lower() in model_display_name.lower() or model_display_name.lower() in mname.lower():
        sel_acc = minfo.get("accuracy", sel_acc)
        sel_f1 = minfo.get("f1_score", sel_f1)
        break

st.sidebar.markdown('<div class="sidebar-label">ACCURACY</div>', unsafe_allow_html=True)
st.sidebar.markdown(f'<div class="sidebar-value">{sel_acc:.1%}</div>', unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-label">F1 SCORE</div>', unsafe_allow_html=True)
st.sidebar.markdown(f'<div class="sidebar-value">{sel_f1:.3f}</div>', unsafe_allow_html=True)

train_date = metadata.get("training_date", "N/A")
if "T" in str(train_date):
    train_date = str(train_date).split("T")[0]
st.sidebar.markdown('<div class="sidebar-label">TRAINED ON</div>', unsafe_allow_html=True)
st.sidebar.markdown(f'<div class="sidebar-value">{train_date}</div>', unsafe_allow_html=True)

# ── Page Routing ─────────────────────────────────────────────────────
if page == "Home":
    page_home(metadata)
elif page == "Analysis":
    page_analysis()
elif page == "Predict":
    page_predict(active_model, feature_columns, label_encoders, scaler, metadata, model_display_name)
elif page == "Batch Predict":
    page_batch_predict(active_model, feature_columns, label_encoders, scaler, metadata, model_display_name)
elif page == "Feature Guide":
    page_feature_guide()
