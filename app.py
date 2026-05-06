"""
app.py  —  Stock Market Prediction
Run: streamlit run app.py
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from hmm_core import (
    download_data, compute_features,
    matlab_discretize, obs_to_1d, to1d, to3d,
    predict_one, load_model,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Stock Market Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background-color: #080d14; color: #c8d6e5; }
section[data-testid="stSidebar"] { background-color: #0d1520; border-right: 1px solid #1e2d40; }
[data-testid="metric-container"] {
    background: #0d1a27; border: 1px solid #1e3048;
    border-radius: 8px; padding: 16px !important;
}
[data-testid="metric-container"] label {
    color: #7a9bbf !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.72rem !important; letter-spacing: 0.08em; text-transform: uppercase;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e8f4fd !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.6rem !important; font-weight: 600;
}
[data-testid="stMetricDelta"] { font-family: 'IBM Plex Mono', monospace !important; }
.stTabs [data-baseweb="tab-list"] {
    background-color: #0d1520; border-bottom: 2px solid #1e2d40; gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #5a7a99; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 10px 20px; border-radius: 4px 4px 0 0;
}
.stTabs [aria-selected="true"] {
    background-color: #0d1a27 !important; color: #4fc3f7 !important;
    border-top: 2px solid #4fc3f7 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #0066cc, #004499);
    color: #fff; border: none; border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem;
    letter-spacing: 0.06em; text-transform: uppercase;
    padding: 12px 28px; transition: all 0.2s ease; width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0077ee, #0055bb);
    box-shadow: 0 0 20px rgba(79,195,247,0.3); transform: translateY(-1px);
}
.stSelectbox > div > div {
    background-color: #0d1a27 !important; border: 1px solid #1e3048 !important;
    color: #c8d6e5 !important; font-family: 'IBM Plex Mono', monospace !important;
}
.section-header {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
    letter-spacing: 0.15em; text-transform: uppercase; color: #4fc3f7;
    border-bottom: 1px solid #1e2d40; padding-bottom: 8px; margin-bottom: 20px;
}
.rec-box { border-radius: 8px; padding: 28px 32px; font-family: 'IBM Plex Mono', monospace; }
.rec-box.buy  { background: linear-gradient(135deg,#0a2a0a,#0d3d10); border: 2px solid #2e7d32; }
.rec-box.sell { background: linear-gradient(135deg,#2a0a0a,#3d0d0d); border: 2px solid #c62828; }
.rec-box.hold { background: linear-gradient(135deg,#0a1a2a,#0d2035); border: 2px solid #1565c0; }
.rec-action { font-size: 2.4rem; font-weight: 700; letter-spacing: 0.1em; margin-bottom: 8px; }
.rec-sub { font-size: 0.8rem; color: #7a9bbf; letter-spacing: 0.04em; line-height: 2.2; }
.info-box {
    background: #0d1a27; border-left: 3px solid #4fc3f7;
    border-radius: 0 6px 6px 0; padding: 14px 18px;
    font-size: 0.86rem; color: #9ab8d4; margin: 12px 0; line-height: 1.8;
}
.model-card {
    background: #0d1a27; border: 1px solid #1e3048; border-radius: 8px;
    padding: 14px 16px; margin-bottom: 12px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    color: #7a9bbf; line-height: 2;
}
.model-card b { color: #c8d6e5; }
hr { border-color: #1e2d40; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

DP      = [50, 10, 10]
LATENCY = 10

MODEL_INFO = {
    "AAPL": dict(
        model_key    = "AAPL_current",
        start_train  = "2024-01-02",
        end_train    = "2026-01-02",
        n_states     = 5,
        n_mix        = 6,
        dynamic_edges= True,
        dpa          = 50.62,
        mape         = 1.70,
        pred_days    = 92,
    ),
    "MSFT": dict(
        model_key    = "MSFT_current",
        start_train  = "2024-01-02",
        end_train    = "2026-01-02",
        n_states     = 5,
        n_mix        = 4,
        dynamic_edges= False,
        dpa          = 47.37,
        mape         = 1.99,
        pred_days    = 92,
    ),
    "JPM": dict(
        model_key    = "JPM_best",
        start_train  = "2024-01-02",
        end_train    = "2026-01-02",
        n_states     = 4,
        n_mix        = 4,
        dynamic_edges= True,
        dpa          = 59.74,
        mape         = 1.75,
        pred_days    = 92,
    ),
}

COLORS = {
    "bull": "#26a69a", "bear": "#ef5350", "neutral": "#4fc3f7",
    "grid": "#1e2d40", "text": "#7a9bbf", "bg": "#080d14",
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data(ticker):
    return download_data(ticker)

@st.cache_resource(show_spinner=False)
def get_model(model_key):
    path = f"models/{model_key}.pkl"
    if not os.path.isfile(path):
        return None, None, None, None
    return load_model(path)

def live_signal(df, model, ec, eh, el):
    if len(df) < LATENCY:
        return None
    window_df  = df.iloc[-(LATENCY - 1):]
    fc, fh, fl = compute_features(window_df)
    win_0 = np.array([
        to1d(matlab_discretize(fc, ec)[i],
             matlab_discretize(fh, eh)[i],
             matlab_discretize(fl, el)[i],
             DP[0], DP[1]) - 1
        for i in range(len(window_df))
    ], dtype=np.int32)
    best_0 = predict_one(win_0, model.transmat_, model.emissionprob_)
    if best_0 < 0:
        return None
    x, _, _ = to3d(best_0 + 1, DP[0], DP[1])
    pred_fc  = ec[x - 1] * 100
    action   = "BUY" if pred_fc > 0 else ("SELL" if pred_fc < 0 else "HOLD")
    return action, pred_fc, df.index[-1], df["Close"].iloc[-1]

def base_layout(title="", height=420):
    return dict(
        title=dict(text=title, font=dict(family="IBM Plex Mono", size=13,
                   color="#7a9bbf"), x=0.01, xanchor="left"),
        plot_bgcolor=COLORS["bg"], paper_bgcolor=COLORS["bg"],
        font=dict(family="IBM Plex Sans", color=COLORS["text"], size=11),
        xaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False,
                   tickfont=dict(family="IBM Plex Mono", size=10)),
        yaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False,
                   tickfont=dict(family="IBM Plex Mono", size=10)),
        margin=dict(l=60, r=20, t=50, b=40), height=height,
        hovermode="x unified",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10, family="IBM Plex Mono")),
    )

def chart_candle(df_slice, stock):
    fig = go.Figure(go.Candlestick(
        x=df_slice.index,
        open=df_slice["Open"], high=df_slice["High"],
        low=df_slice["Low"],   close=df_slice["Close"],
        increasing=dict(fillcolor=COLORS["bull"], line=dict(color=COLORS["bull"], width=1)),
        decreasing=dict(fillcolor=COLORS["bear"], line=dict(color=COLORS["bear"], width=1)),
    ))
    layout = base_layout(f"{stock} — OHLC Price", height=460)
    layout["xaxis"]["rangeslider"] = dict(visible=False)
    fig.update_layout(**layout)
    return fig

def chart_features(df_slice):
    fc, fh, fl = compute_features(df_slice)
    dates = df_slice.index
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.4, 0.3, 0.3],
        subplot_titles=["fracChange  (Close−Open)/Open",
                        "fracHigh  (High−Open)/Open",
                        "fracLow  (Open−Low)/Open"],
        vertical_spacing=0.06,
    )
    fig.add_trace(go.Bar(x=dates, y=fc, showlegend=False,
        marker_color=[COLORS["bull"] if v >= 0 else COLORS["bear"] for v in fc]),
        row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=fh, showlegend=False,
        line=dict(color=COLORS["neutral"], width=1),
        fill="tozeroy", fillcolor="rgba(79,195,247,0.12)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=dates, y=fl, showlegend=False,
        line=dict(color="#ce93d8", width=1),
        fill="tozeroy", fillcolor="rgba(206,147,216,0.12)"), row=3, col=1)
    fig.update_layout(
        plot_bgcolor=COLORS["bg"], paper_bgcolor=COLORS["bg"],
        font=dict(family="IBM Plex Sans", color=COLORS["text"], size=10),
        margin=dict(l=60, r=20, t=50, b=30), height=400, hovermode="x unified",
        title=dict(text="HMM Input Features",
                   font=dict(family="IBM Plex Mono", size=13, color="#7a9bbf"), x=0.01),
    )
    for i in range(1, 4):
        fig.update_xaxes(gridcolor=COLORS["grid"], showgrid=True,
                         tickfont=dict(family="IBM Plex Mono", size=9), row=i, col=1)
        fig.update_yaxes(gridcolor=COLORS["grid"], showgrid=True,
                         tickfont=dict(family="IBM Plex Mono", size=9),
                         tickformat=".3f", row=i, col=1)
    for ann in fig.layout.annotations:
        ann.font.update(family="IBM Plex Mono", size=10, color="#5a7a99")
    return fig

def chart_volatility(df_slice, stock):
    fc, _, _ = compute_features(df_slice)
    vol = pd.Series(fc).rolling(20).std() * np.sqrt(252) * 100
    fig = go.Figure(go.Scatter(
        x=df_slice.index, y=vol,
        line=dict(color="#ff8a65", width=1.5),
        fill="tozeroy", fillcolor="rgba(255,138,101,0.1)",
    ))
    fig.update_layout(**base_layout(
        f"{stock} — Rolling Annualised Volatility (20-day)", height=260))
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📈 Stock Market Prediction")
    st.markdown("---")

    stock = st.selectbox("Stock", ["AAPL", "MSFT", "JPM"])
    info  = MODEL_INFO[stock]

    if st.session_state.get("_stock") != stock:
        st.session_state.pop("signal_result", None)
        st.session_state["_stock"] = stock

    # Model card
    st.markdown("#### Active Model")
    dyn_str = "Dynamic" if info["dynamic_edges"] else "Static"
    st.markdown(
        f"<div class='model-card'>"
        f"<b>Training period</b><br>"
        f"{info['start_train']} → {info['end_train']}<br><br>"
        f"<b>Architecture</b><br>"
        f"States: {info['n_states']} &nbsp;·&nbsp; "
        f"Mixtures: {info['n_mix']} &nbsp;·&nbsp; "
        f"Edges: {dyn_str}<br><br>"
        f"<b>Validated performance</b> ({info['pred_days']}-day test)<br>"
        f"DPA &nbsp;: {info['dpa']:.2f}%<br>"
        f"MAPE : {info['mape']:.2f}%"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("#### Explorer Date Range")
    min_date = pd.Timestamp("2018-01-01").date()
    max_date = datetime.today().date()
    explore_start = st.date_input("From",
        value=pd.Timestamp("2023-01-02").date(),
        min_value=min_date, max_value=max_date)
    explore_end = st.date_input("To",
        value=max_date, min_value=min_date, max_value=max_date)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER + QUICK METRICS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    f"<h1 style='font-family:IBM Plex Mono;font-size:1.6rem;"
    f"font-weight:600;color:#e8f4fd;margin-bottom:4px'>"
    f"Stock Market Prediction — {stock}</h1>",
    unsafe_allow_html=True,
)
st.markdown("---")

with st.spinner(f"Loading {stock} data …"):
    df = load_data(stock)

latest = df["Close"].iloc[-1]
prev   = df["Close"].iloc[-2]
chg    = (latest - prev) / prev * 100
ytd_s  = df[df.index.year == df.index[-1].year]["Close"].iloc[0]
ytd    = (latest - ytd_s) / ytd_s * 100

m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest Close", f"${latest:.2f}", f"{chg:+.2f}% today")
m2.metric("YTD Return",   f"{ytd:+.2f}%")
m3.metric("52w High",     f"${df['High'].iloc[-252:].max():.2f}")
m4.metric("52w Low",      f"${df['Low'].iloc[-252:].min():.2f}")
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2 = st.tabs(["Market Explorer", "Trading Signal"])

# ══════════════════════════════════════════
# TAB 1 — MARKET EXPLORER
# ══════════════════════════════════════════

with tab1:
    explore_df = df[
        (df.index.date >= explore_start) &
        (df.index.date <= explore_end)
    ]
    if len(explore_df) < 20:
        st.warning("Select a wider date range.")
    else:
        st.plotly_chart(chart_candle(explore_df, stock), use_container_width=True)
        col1, col2 = st.columns([3, 2])
        with col1:
            st.plotly_chart(chart_features(explore_df), use_container_width=True)
        with col2:
            st.plotly_chart(chart_volatility(explore_df, stock), use_container_width=True)
            fc, fh, fl = compute_features(explore_df)
            st.markdown(
                "<div class='section-header'>Feature Statistics</div>",
                unsafe_allow_html=True,
            )
            stats = pd.DataFrame({
                "Feature": ["fracChange", "fracHigh", "fracLow"],
                "Mean": [fc.mean(), fh.mean(), fl.mean()],
                "Std":  [fc.std(),  fh.std(),  fl.std()],
                "Min":  [fc.min(),  fh.min(),  fl.min()],
                "Max":  [fc.max(),  fh.max(),  fl.max()],
            })
            st.dataframe(
                stats.style.format({
                    "Mean": "{:.4f}", "Std": "{:.4f}",
                    "Min": "{:.4f}",  "Max": "{:.4f}",
                }).set_properties(**{
                    "font-family": "IBM Plex Mono", "font-size": "12px",
                }),
                use_container_width=True, hide_index=True,
            )

# ══════════════════════════════════════════
# TAB 2 — TRADING SIGNAL
# ══════════════════════════════════════════

with tab2:
    model_key = info["model_key"]
    model, ec, eh, el = get_model(model_key)

    if model is None:
        st.error(
            f"Model `models/{model_key}.pkl` not found. "
        )
    else:
        if st.button("▶  Generate Trading Signal"):
            with st.spinner("Running HMM forward algorithm on latest market data …"):
                result = live_signal(df, model, ec, eh, el)
            st.session_state["signal_result"] = result

        result = st.session_state.get("signal_result")

        if result is not None:
            action, pred_fc, last_date, last_close = result
            next_session = last_date + pd.tseries.offsets.BDay(1)

            if action == "BUY":
                color_cls, emoji, direction = "buy",  "↑", "upward"
            elif action == "SELL":
                color_cls, emoji, direction = "sell", "↓", "downward"
            else:
                color_cls, emoji, direction = "hold", "→", "flat / uncertain"

            col_a, col_b = st.columns([1, 1])

            with col_a:
                st.markdown(
                    f"<div class='rec-box {color_cls}'>"
                    f"<div class='rec-action'>{emoji}&nbsp; {action}</div>"
                    f"<div class='rec-sub'>"
                    f"HMM predicts <b>{direction}</b> movement<br>"
                    f"for the next trading session"
                    f"</div>"
                    f"<hr style='border-color:#1e3048;margin:16px 0'>"
                    f"<div class='rec-sub'>"
                    f"Based on data up to &nbsp;: {last_date.strftime('%Y-%m-%d')}<br>"
                    f"Signal applies to &nbsp;&nbsp;&nbsp;: "
                    f"{next_session.strftime('%Y-%m-%d')}<br>"
                    f"Last close &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: "
                    f"${last_close:.2f}<br>"
                    f"Predicted move &nbsp;&nbsp;&nbsp;: {pred_fc:+.2f}%"
                    f"</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with col_b:
                st.markdown(
                    "<div class='info-box'>"
                    "<b>How to act on this signal</b><br><br>"
                    "• <b>BUY / LONG</b> — the model expects today's close "
                    "to finish above today's open. "
                    "Enter at market open, exit at close.<br><br>"
                    "• <b>SELL / SHORT</b> — the model expects close below "
                    "open. Short at open, cover at close.<br><br>"
                    "• <b>HOLD</b> — the model has no confident directional "
                    "view. Stay out for this session.<br><br>"
                    "<b>Note:</b> The predicted move percentage is the left "
                    "edge of the HMM's most likely observation bin. "
                    "It indicates <i>direction</i> only — not a price target."
                    "</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div class='info-box'>"
                "Click <b>Generate Trading Signal</b> to run the HMM on the "
                f"last {LATENCY - 1} trading days and predict the direction "
                "of the next session."
                "</div>",
                unsafe_allow_html=True,
            )