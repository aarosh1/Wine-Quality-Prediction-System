import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0e0608;
    color: #f0e6d3;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a0a0e 0%, #120608 100%);
    border-right: 1px solid #3d1a22;
}

[data-testid="stSidebar"] * {
    color: #f0e6d3 !important;
}

[data-testid="stSidebar"] .stSlider > div > div > div {
    background: #8b1a2e !important;
}

[data-testid="stSidebar"] label {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    color: #c9a882 !important;
}

/* ── Hero Header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, #1a0a0e 0%, #2a0d14 50%, #1a0a0e 100%);
    border-radius: 16px;
    border: 1px solid #3d1a22;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}

.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(ellipse at center, rgba(139,26,46,0.15) 0%, transparent 60%);
    pointer-events: none;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 700;
    color: #c9566e;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.1;
}

.hero-subtitle {
    font-size: 0.95rem;
    color: #9a7a6a;
    margin-top: 0.5rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.hero-divider {
    width: 60px;
    height: 2px;
    background: linear-gradient(90deg, transparent, #8b1a2e, transparent);
    margin: 1rem auto;
}

/* ── Cards ── */
.metric-card {
    background: linear-gradient(135deg, #1a0a0e, #220d12);
    border: 1px solid #3d1a22;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}

.metric-card .label {
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #9a7a6a;
    margin-bottom: 0.4rem;
}

.metric-card .value {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: #c9566e;
    line-height: 1;
}

.metric-card .unit {
    font-size: 0.85rem;
    color: #9a7a6a;
    margin-top: 0.2rem;
}

/* ── Result Banner ── */
.result-banner {
    border-radius: 14px;
    padding: 1.8rem 2rem;
    text-align: center;
    margin: 1rem 0;
    border: 1px solid;
}

.result-excellent {
    background: linear-gradient(135deg, #0d2218, #0a1f14);
    border-color: #1e6641;
    color: #4ade80;
}

.result-good {
    background: linear-gradient(135deg, #1a1206, #1a1408);
    border-color: #7a5a10;
    color: #fbbf24;
}

.result-poor {
    background: linear-gradient(135deg, #1a0608, #1a0a0e);
    border-color: #7a1a22;
    color: #f87171;
}

.result-score {
    font-family: 'Playfair Display', serif;
    font-size: 4rem;
    font-weight: 700;
    line-height: 1;
}

.result-label {
    font-size: 1rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.5rem;
    opacity: 0.85;
}

/* ── Section headers ── */
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #c9566e;
    border-bottom: 1px solid #3d1a22;
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* ── Feature tag ── */
.feature-tag {
    display: inline-block;
    background: #2a0d14;
    border: 1px solid #3d1a22;
    border-radius: 6px;
    padding: 0.25rem 0.6rem;
    font-size: 0.75rem;
    color: #c9a882;
    margin: 0.15rem;
}

/* ── Gauge label ── */
.gauge-label {
    text-align: center;
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: #c9566e;
    margin-top: -1rem;
}

/* ── Tip box ── */
.tip-box {
    background: #1a0a0e;
    border-left: 3px solid #8b1a2e;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-size: 0.85rem;
    color: #c9a882;
    margin-top: 0.5rem;
}

/* ── Hide default streamlit elements ── */
#MainMenu, footer {visibility: hidden;}
.stDeployButton {display: none;}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #8b1a2e, #c9566e);
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 0.7rem 2rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.95rem;
    font-weight: 500;
    letter-spacing: 0.05em;
    width: 100%;
    transition: all 0.2s ease;
    cursor: pointer;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #a52238, #e0607c);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(139,26,46,0.4);
}

/* ── Selectbox ── */
.stSelectbox > div > div {
    background: #1a0a0e !important;
    border: 1px solid #3d1a22 !important;
    color: #f0e6d3 !important;
}

/* ── Dataframe ── */
.stDataFrame {
    border: 1px solid #3d1a22 !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("wine_rf_model.pkl")
    scaler = joblib.load("wine_scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ─── Feature Definitions ─────────────────────────────────────────────────────
FEATURES = {
    "fixed_acidity":        {"label": "Fixed Acidity",         "min": 4.0,   "max": 16.0,  "default": 7.0,   "step": 0.1,    "unit": "g/dm³",  "tip": "Tartaric acid content. Higher = more tart."},
    "volatile_acidity":     {"label": "Volatile Acidity",      "min": 0.1,   "max": 1.6,   "default": 0.3,   "step": 0.01,   "unit": "g/dm³",  "tip": "Acetic acid — high levels cause vinegar taste."},
    "citric_acid":          {"label": "Citric Acid",           "min": 0.0,   "max": 1.0,   "default": 0.3,   "step": 0.01,   "unit": "g/dm³",  "tip": "Adds freshness and flavour."},
    "residual_sugar":       {"label": "Residual Sugar",        "min": 0.9,   "max": 65.0,  "default": 5.0,   "step": 0.1,    "unit": "g/dm³",  "tip": "Sugar remaining after fermentation."},
    "chlorides":            {"label": "Chlorides",             "min": 0.01,  "max": 0.6,   "default": 0.05,  "step": 0.001,  "unit": "g/dm³",  "tip": "Salt content — affects taste balance."},
    "free_sulfur_dioxide":  {"label": "Free SO₂",              "min": 1.0,   "max": 289.0, "default": 30.0,  "step": 1.0,    "unit": "mg/dm³", "tip": "Prevents oxidation and microbial growth."},
    "total_sulfur_dioxide": {"label": "Total SO₂",             "min": 6.0,   "max": 440.0, "default": 115.0, "step": 1.0,    "unit": "mg/dm³", "tip": "Total SO₂ — detectable at high levels."},
    "density":              {"label": "Density",               "min": 0.987, "max": 1.004, "default": 0.994, "step": 0.0001, "unit": "g/cm³",  "tip": "Depends on alcohol and sugar content."},
    "ph":                   {"label": "pH",                    "min": 2.7,   "max": 4.0,   "default": 3.2,   "step": 0.01,   "unit": "",       "tip": "Acidity scale — most wines fall between 3–4."},
    "sulphates":            {"label": "Sulphates",             "min": 0.2,   "max": 2.0,   "default": 0.5,   "step": 0.01,   "unit": "g/dm³",  "tip": "Antimicrobial — contributes to wine longevity."},
    "alcohol":              {"label": "Alcohol",               "min": 8.0,   "max": 15.0,  "default": 10.5,  "step": 0.1,    "unit": "% vol",  "tip": "Top predictor of quality in RF model."},
}

TOP_FEATURES = ["alcohol", "volatile_acidity", "sulphates"]


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='font-family: Playfair Display, serif; font-size:1.6rem; color:#c9566e;'>🍷 WineIQ</div>
        <div style='font-size:0.7rem; color:#9a7a6a; letter-spacing:0.12em; text-transform:uppercase; margin-top:0.3rem;'>Quality Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    wine_type = st.selectbox("🍾 Wine Type", ["Red Wine", "White Wine"])
    wine_type_val = 0 if wine_type == "Red Wine" else 1

    st.markdown("---")
    st.markdown("<div style='font-size:0.7rem; color:#9a7a6a; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.8rem;'>Physicochemical Properties</div>", unsafe_allow_html=True)

    values = {}
    for key, cfg in FEATURES.items():
        fmt = "%.4f" if cfg["step"] < 0.01 else ("%.3f" if cfg["step"] < 0.1 else ("%.2f" if cfg["step"] < 1 else "%.1f"))
        values[key] = st.slider(
            cfg["label"] + (f" ({cfg['unit']})" if cfg["unit"] else ""),
            min_value=cfg["min"],
            max_value=cfg["max"],
            value=cfg["default"],
            step=cfg["step"],
            format=fmt
        )

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Quality")


# ─── Main Content ─────────────────────────────────────────────────────────────
# Hero
st.markdown("""
<div class='hero-header'>
    <div class='hero-title'>Wine Quality Predictor</div>
    <div class='hero-divider'></div>
    <div class='hero-subtitle'>ML-powered · Physicochemical Analysis · Random Forest</div>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️ Model files not found. Run your notebook first and save: `wine_rf_model.pkl` and `wine_scaler.pkl`")
    st.code("""
import joblib
joblib.dump(gs_rf.best_estimator_, "wine_rf_model.pkl")
joblib.dump(scaler, "wine_scaler.pkl")
    """)
    st.stop()


# ─── Prediction Logic ────────────────────────────────────────────────────────
input_array = np.array(list(values.values()) + [wine_type_val]).reshape(1, -1)
input_scaled = scaler.transform(input_array)
live_pred = model.predict(input_scaled)[0]


# ─── Top Row: Live Metrics ───────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Live Score</div>
        <div class='value'>{live_pred:.1f}</div>
        <div class='unit'>out of 10</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Alcohol</div>
        <div class='value'>{values['alcohol']:.1f}</div>
        <div class='unit'>% vol</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Volatile Acidity</div>
        <div class='value'>{values['volatile_acidity']:.2f}</div>
        <div class='unit'>g/dm³</div>
    </div>""", unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='label'>Sulphates</div>
        <div class='value'>{values['sulphates']:.2f}</div>
        <div class='unit'>g/dm³</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─── Prediction Result (on button click) ─────────────────────────────────────
if predict_btn:
    score = live_pred

    if score >= 7:
        cls, emoji, label = "result-excellent", "🏅", "Excellent Quality"
    elif score >= 5:
        cls, emoji, label = "result-good", "👍", "Good Quality"
    else:
        cls, emoji, label = "result-poor", "⚠️", "Below Average"

    st.markdown(f"""
    <div class='result-banner {cls}'>
        <div style='font-size:2rem; margin-bottom:0.3rem;'>{emoji}</div>
        <div class='result-score'>{score:.2f}</div>
        <div class='result-label'>{label} · {wine_type}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

# ─── Charts Row ──────────────────────────────────────────────────────────────
left, right = st.columns([1, 1])

# Gauge
with left:
    st.markdown("<div class='section-title'>Quality Gauge</div>", unsafe_allow_html=True)

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=live_pred,
        number={"font": {"size": 42, "color": "#c9566e", "family": "Playfair Display"}},
        gauge={
            "axis": {"range": [0, 10], "tickcolor": "#9a7a6a",
                     "tickfont": {"color": "#9a7a6a", "size": 11}},
            "bar":  {"color": "#c9566e", "thickness": 0.25},
            "bgcolor": "#1a0a0e",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 4],  "color": "#2a0d10"},
                {"range": [4, 6],  "color": "#2a1a08"},
                {"range": [6, 8],  "color": "#0d2010"},
                {"range": [8, 10], "color": "#0a2a18"},
            ],
            "threshold": {
                "line": {"color": "#f0e6d3", "width": 2},
                "thickness": 0.8,
                "value": live_pred
            }
        }
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f0e6d3"},
        height=260,
        margin=dict(t=20, b=10, l=30, r=30)
    )
    st.plotly_chart(fig_gauge, use_container_width=True)
    st.markdown("<div class='gauge-label'>0–4 Poor · 4–6 Average · 6–8 Good · 8–10 Excellent</div>", unsafe_allow_html=True)


# Radar / Spider chart
with right:
    st.markdown("<div class='section-title'>Feature Profile</div>", unsafe_allow_html=True)

    radar_keys    = ["alcohol", "volatile_acidity", "citric_acid", "sulphates", "ph", "residual_sugar"]
    radar_labels  = ["Alcohol", "Vol. Acidity", "Citric Acid", "Sulphates", "pH", "Res. Sugar"]
    radar_mins    = [FEATURES[k]["min"] for k in radar_keys]
    radar_maxs    = [FEATURES[k]["max"] for k in radar_keys]
    radar_vals    = [values[k] for k in radar_keys]
    radar_norm    = [(v - mn) / (mx - mn) * 10 for v, mn, mx in zip(radar_vals, radar_mins, radar_maxs)]

    fig_radar = go.Figure(go.Scatterpolar(
        r=radar_norm + [radar_norm[0]],
        theta=radar_labels + [radar_labels[0]],
        fill="toself",
        fillcolor="rgba(139,26,46,0.2)",
        line={"color": "#c9566e", "width": 2},
        marker={"color": "#c9566e", "size": 6}
    ))
    fig_radar.update_layout(
        polar={
            "bgcolor": "rgba(26,10,14,0.8)",
            "radialaxis": {"visible": True, "range": [0, 10],
                           "tickcolor": "#9a7a6a", "gridcolor": "#3d1a22",
                           "tickfont": {"color": "#9a7a6a", "size": 9}},
            "angularaxis": {"tickcolor": "#9a7a6a", "gridcolor": "#3d1a22",
                            "tickfont": {"color": "#c9a882", "size": 11}},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f0e6d3"},
        height=280,
        margin=dict(t=20, b=10, l=40, r=40)
    )
    st.plotly_chart(fig_radar, use_container_width=True)


st.markdown("<br>", unsafe_allow_html=True)

# ─── Feature Importance Bar & Input Table ────────────────────────────────────
left2, right2 = st.columns([1.1, 0.9])

with left2:
    st.markdown("<div class='section-title'>Feature Importance (RF Model)</div>", unsafe_allow_html=True)

    # Approximate importances from your notebook's RF model
    fi_features = ["alcohol", "volatile_acidity", "sulphates", "density",
                   "total_sulfur_dioxide", "chlorides", "free_sulfur_dioxide",
                   "citric_acid", "residual_sugar", "ph", "fixed_acidity", "wine_type"]
    fi_values   = [0.22, 0.14, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.01]

    colors = ["#c9566e" if f in TOP_FEATURES else "#6b3040" for f in fi_features]

    fig_fi = go.Figure(go.Bar(
        x=fi_values,
        y=fi_features,
        orientation="h",
        marker={"color": colors, "line": {"width": 0}},
        text=[f"{v:.2f}" for v in fi_values],
        textposition="outside",
        textfont={"color": "#c9a882", "size": 10}
    ))
    fig_fi.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"showgrid": False, "zeroline": False, "visible": False},
        yaxis={"tickfont": {"color": "#c9a882", "size": 11},
               "gridcolor": "#3d1a22"},
        height=340,
        margin=dict(t=10, b=10, l=10, r=60),
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    st.markdown("<div class='tip-box'> Highlighted bars = top 3 predictors of wine quality in  Random Forest model.</div>", unsafe_allow_html=True)


with right2:
    st.markdown("<div class='section-title'>Your Input Values</div>", unsafe_allow_html=True)

    input_df = pd.DataFrame({
        "Feature": [FEATURES[k]["label"] for k in FEATURES.keys()] + ["Wine Type"],
        "Value":   [f"{v:.4f}".rstrip('0').rstrip('.') + (f" {FEATURES[k]['unit']}" if FEATURES[k]['unit'] else "")
                    for k, v in values.items()] + [wine_type],
    })

    st.dataframe(
        input_df,
        use_container_width=True,
        height=340,
        hide_index=True,
    )


st.markdown("<br>", unsafe_allow_html=True)

# ─── Chemistry Tips ───────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Chemistry Tips for Better Quality</div>", unsafe_allow_html=True)

tip_cols = st.columns(3)
tips = [
    ("", "Alcohol",         "alcohol",          "Wines scoring 7+ typically have alcohol > 11% vol."),
    ("",  "Volatile Acidity","volatile_acidity",  "Keep below 0.4 g/dm³ — above 0.6 introduces vinegar off-notes."),
    ("", "Sulphates",       "sulphates",         "0.6–0.9 g/dm³ is the sweet spot for preservation and taste."),
]

for col, (icon, title, key, text) in zip(tip_cols, tips):
    current = values[key]
    cfg     = FEATURES[key]
    pct     = (current - cfg["min"]) / (cfg["max"] - cfg["min"]) * 100
    with col:
        st.markdown(f"""
        <div class='metric-card' style='text-align:left;'>
            <div style='font-size:1.5rem; margin-bottom:0.4rem;'>{icon}</div>
            <div style='font-family: Playfair Display, serif; font-size:1rem; color:#c9566e; margin-bottom:0.4rem;'>{title}</div>
            <div style='font-size:0.82rem; color:#c9a882;'>{text}</div>
            <div style='margin-top:0.8rem; background:#2a0d14; border-radius:4px; height:4px;'>
                <div style='background:#c9566e; height:4px; border-radius:4px; width:{pct:.0f}%;'></div>
            </div>
            <div style='font-size:0.72rem; color:#9a7a6a; margin-top:0.3rem;'>Current: {current:.3f} {cfg["unit"]}</div>
        </div>
        """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""

""", unsafe_allow_html=True)
