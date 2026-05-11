"""
Streamlit App — Stock Market Movement Prediction
News Sentiment + Logistic Regression
Author: Shashu
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from datetime import datetime, timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Sentiment Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    section[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .metric-label { font-size: 12px; color: #8b949e; margin-bottom: 4px; }
    .metric-value { font-size: 26px; font-weight: 600; }
    .pred-box {
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .pred-up   { background: #0d2b1d; border: 2px solid #2ea043; }
    .pred-down { background: #2d1515; border: 2px solid #da3633; }
    .pred-arrow { font-size: 64px; line-height: 1; margin-bottom: 8px; }
    .pred-label { font-size: 24px; font-weight: 700; margin-bottom: 6px; }
    .pred-conf  { font-size: 15px; color: #8b949e; }
    .section-header {
        font-size: 13px;
        font-weight: 600;
        letter-spacing: .06em;
        text-transform: uppercase;
        color: #8b949e;
        margin: 1.5rem 0 .75rem;
        border-bottom: 1px solid #30363d;
        padding-bottom: 6px;
    }
    .stButton > button {
        background: #238636;
        color: white;
        border: none;
        border-radius: 8px;
        padding: .5rem 1.5rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover { background: #2ea043; }
    .stNumberInput > div > div > input { background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; }
    .stSlider .stSlider-track { background: #30363d; }
    div[data-testid="stMetric"] { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: .75rem 1rem; }
    .stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8b949e; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; }
    .stDataFrame { border: 1px solid #30363d; border-radius: 8px; }
    h1, h2, h3 { color: #f0f6fc !important; }
    p, li { color: #c9d1d9; }
</style>
""", unsafe_allow_html=True)

FEATURE_COLS = [
    "Return", "MA5", "MA20", "Volatility",
    "Momentum", "RSI",
    "Compound", "Positive", "Negative", "SentimentMA3",
]

# ─────────────────────────────────────────────
# CACHED MODEL TRAINING
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def fetch_stock_data(ticker: str, days: int, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic OHLCV data (swap with yfinance in production)."""
    rng   = np.random.default_rng(random_state)
    dates = pd.bdate_range(end=datetime.today(), periods=days)
    mu, sigma = 0.0003, 0.012
    returns   = rng.normal(mu, sigma, days)
    price     = 170 * np.exp(np.cumsum(returns))

    close  = price
    high   = close * (1 + np.abs(rng.normal(0, 0.005, days)))
    low    = close * (1 - np.abs(rng.normal(0, 0.005, days)))
    open_  = close * (1 + rng.normal(0, 0.003, days))
    volume = rng.integers(50_000_000, 120_000_000, days).astype(float)

    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)
    df["Return"]     = df["Close"].pct_change()
    df["Target"]     = (df["Return"].shift(-1) > 0).astype(int)
    df["MA5"]        = df["Close"].rolling(5).mean()
    df["MA20"]       = df["Close"].rolling(20).mean()
    df["Volatility"] = df["Return"].rolling(5).std()
    df["Momentum"]   = df["Close"] - df["Close"].shift(5)
    delta     = df["Close"].diff()
    gain      = delta.clip(lower=0).rolling(14).mean()
    loss      = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df.dropna(inplace=True)
    return df


@st.cache_data(show_spinner=False)
def add_sentiment(df: pd.DataFrame, ticker: str, random_state: int = 42) -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer()
    rng      = np.random.default_rng(random_state)
    pos_hl   = [f"{ticker} beats earnings expectations with record revenue",
                f"Analysts upgrade {ticker} to strong buy",
                f"{ticker} announces breakthrough product launch",
                f"Investors bullish on {ticker} amid strong guidance",
                f"{ticker} reports better-than-expected quarterly results",
                f"Strong demand drives {ticker} stock higher",
                f"{ticker} expands market share in key segment"]
    neg_hl   = [f"{ticker} misses earnings, shares tumble",
                f"Analysts downgrade {ticker} citing slowing growth",
                f"{ticker} faces regulatory scrutiny",
                f"Supply chain concerns weigh on {ticker}",
                f"{ticker} cuts guidance amid weak demand",
                f"Rising costs pressure {ticker} margins",
                f"Investors flee {ticker} after disappointing outlook"]
    neu_hl   = [f"{ticker} reports in-line results",
                f"Market watches {ticker} ahead of earnings",
                f"{ticker} holds steady amid mixed signals"]

    rows = []
    for date, row in df.iterrows():
        bias = float(row["Return"]) * 5 + rng.normal(0, 0.3)
        hl   = rng.choice(pos_hl if bias > 0.2 else (neg_hl if bias < -0.2 else neu_hl))
        sc   = analyzer.polarity_scores(hl)
        rows.append({"Date": date, "Headline": hl, "Compound": sc["compound"],
                     "Positive": sc["pos"], "Negative": sc["neg"], "Neutral": sc["neu"]})

    sent = pd.DataFrame(rows).set_index("Date")
    sent["SentimentMA3"] = sent["Compound"].rolling(3).mean()
    return df.join(sent, how="inner").dropna()


@st.cache_resource(show_spinner=False)
def train_pipeline(ticker: str, days: int):
    df      = fetch_stock_data(ticker, days)
    df      = add_sentiment(df, ticker)
    X, y    = df[FEATURE_COLS], df["Target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    pipe    = Pipeline([("scaler", StandardScaler()),
                        ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=42))])
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    cv      = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    return pipe, df, X_test, y_test, y_pred, y_proba, cv, acc, auc


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Model Settings")
    ticker       = st.text_input("Ticker Symbol", value="AAPL").upper()
    lookback     = st.slider("Lookback Days", 180, 730, 365, step=30)
    st.markdown("---")
    st.markdown("### 📌 Navigation")
    page = st.radio("Go to", ["🏠 Dashboard", "🔮 Manual Prediction", "📊 Model Performance", "📋 Dataset Explorer"])
    st.markdown("---")
    st.caption("Built by **Shashu** | IGEN Intern\nData Science & ML Portfolio Project")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
with st.spinner("🤖 Training model on synthetic data..."):
    pipe, df, X_test, y_test, y_pred, y_proba, cv_scores, acc, auc = train_pipeline(ticker, lookback)

analyzer = SentimentIntensityAnalyzer()

# ══════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("📈 Stock Market Movement Predictor")
    st.markdown(f"**Ticker:** `{ticker}` &nbsp;|&nbsp; **Training samples:** `{len(df)}` &nbsp;|&nbsp; **Features:** `{len(FEATURE_COLS)}`")

    # ── Top metrics ────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Test Accuracy",   f"{acc*100:.1f}%")
    with c2: st.metric("ROC-AUC",         f"{auc:.3f}")
    with c3: st.metric("CV Accuracy",     f"{cv_scores.mean()*100:.1f}%")
    with c4: st.metric("Training Rows",   len(df))

    st.markdown("---")

    # ── Price chart (Plotly) ────────────────────
    st.markdown("### 📉 Historical Price Chart")
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=df.index, y=df["Close"], mode="lines",
                                   line=dict(color="#58a6ff", width=1.8), name="Close"))
    fig_price.add_trace(go.Scatter(x=df.index, y=df["MA5"],   mode="lines",
                                   line=dict(color="#f0883e", width=1, dash="dot"), name="MA5"))
    fig_price.add_trace(go.Scatter(x=df.index, y=df["MA20"],  mode="lines",
                                   line=dict(color="#bc8cff", width=1, dash="dot"), name="MA20"))
    fig_price.update_layout(
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        font_color="#c9d1d9", height=340,
        xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # ── RSI + Sentiment ─────────────────────────
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### 📊 RSI")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df.index, y=df["RSI"], mode="lines",
                                     line=dict(color="#58a6ff", width=1.5), name="RSI"))
        fig_rsi.add_hline(y=70, line_dash="dot", line_color="#da3633", annotation_text="Overbought 70")
        fig_rsi.add_hline(y=30, line_dash="dot", line_color="#2ea043", annotation_text="Oversold 30")
        fig_rsi.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                               font_color="#c9d1d9", height=250,
                               xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
                               margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig_rsi, use_container_width=True)

    with col_r:
        st.markdown("### 🗞️ News Sentiment")
        colors = ["#2ea043" if c > 0.05 else "#da3633" if c < -0.05 else "#8b949e"
                  for c in df["Compound"]]
        fig_sent = go.Figure(go.Bar(x=df.index, y=df["Compound"], marker_color=colors, name="Compound"))
        fig_sent.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                               font_color="#c9d1d9", height=250,
                               xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
                               margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig_sent, use_container_width=True)

    # ── Recent data ─────────────────────────────
    st.markdown("### 🗂️ Last 10 Trading Days")
    recent = df[["Close","Return","RSI","Compound","Headline","Target"]].tail(10).copy()
    recent["Return"]   = (recent["Return"] * 100).round(2).astype(str) + "%"
    recent["RSI"]      = recent["RSI"].round(1)
    recent["Compound"] = recent["Compound"].round(4)
    recent["Target"]   = recent["Target"].map({1: "↑ UP", 0: "↓ DOWN"})
    recent.index       = recent.index.strftime("%Y-%m-%d")
    st.dataframe(recent, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE 2 — MANUAL PREDICTION
# ══════════════════════════════════════════════
elif page == "🔮 Manual Prediction":
    st.title("🔮 Manual Prediction")
    st.markdown("Enter today's market data and a news headline to get tomorrow's prediction.")

    col_form, col_result = st.columns([1.2, 1])

    with col_form:
        # ── Headline sentiment auto-scorer ──────
        st.markdown('<div class="section-header">News Headline (auto-scored by VADER)</div>', unsafe_allow_html=True)
        headline = st.text_area("Paste today's headline", value="Apple beats earnings expectations with record revenue",
                                height=80)
        scores   = analyzer.polarity_scores(headline)
        compound, pos_s, neg_s = scores["compound"], scores["pos"], scores["neg"]

        sc1, sc2, sc3 = st.columns(3)
        with sc1: st.metric("Compound", f"{compound:+.4f}")
        with sc2: st.metric("Positive",  f"{pos_s:.3f}")
        with sc3: st.metric("Negative",  f"{neg_s:.3f}")

        # ── Price inputs ────────────────────────
        st.markdown('<div class="section-header">Price & Technical Inputs</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        with p1:
            close      = st.number_input("Today's Close ($)",     value=175.50, step=0.01, format="%.2f")
            prev_close = st.number_input("Yesterday's Close ($)", value=174.20, step=0.01, format="%.2f")
            ma5        = st.number_input("5-day Avg Close ($)",   value=174.80, step=0.01, format="%.2f")
            close5ago  = st.number_input("Close 5 days ago ($)",  value=173.50, step=0.01, format="%.2f")
        with p2:
            ma20 = st.number_input("20-day Avg Close ($)",  value=176.30, step=0.01, format="%.2f")
            rsi  = st.number_input("RSI (0–100)",           value=52.0,   min_value=0.0, max_value=100.0, step=0.1)
            vol  = st.number_input("5-day Volatility",      value=0.009,  step=0.001, format="%.4f")

        # ── Sentiment MA3 ───────────────────────
        st.markdown('<div class="section-header">3-day Sentiment Average</div>', unsafe_allow_html=True)
        sent_ma3 = st.slider("SentimentMA3 (avg compound last 3 days)", -1.0, 1.0, float(round(compound * 0.7, 3)), step=0.01)

        predict_btn = st.button("🚀 Predict Tomorrow's Movement")

    with col_result:
        st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)

        if predict_btn or True:  # live preview always on
            ret = (close - prev_close) / prev_close if prev_close else 0
            mom = close - close5ago

            features = pd.DataFrame([[ret, ma5, ma20, vol, mom, rsi, compound, pos_s, neg_s, sent_ma3]],
                                     columns=FEATURE_COLS)
            prob_up  = pipe.predict_proba(features)[0][1]
            prob_dn  = 1 - prob_up
            pred_up  = prob_up > 0.5
            conf_pct = max(prob_up, prob_dn) * 100
            conf_lbl = "High confidence" if conf_pct > 70 else "Moderate confidence" if conf_pct > 60 else "Low confidence"

            arrow = "↑" if pred_up else "↓"
            label = "UP Tomorrow" if pred_up else "DOWN Tomorrow"
            css   = "pred-up" if pred_up else "pred-down"
            color = "#2ea043" if pred_up else "#da3633"

            st.markdown(f"""
            <div class="pred-box {css}">
                <div class="pred-arrow" style="color:{color}">{arrow}</div>
                <div class="pred-label" style="color:{color}">{label}</div>
                <div class="pred-conf">P(Up) = {prob_up*100:.1f}% &nbsp;|&nbsp; {conf_lbl}</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bar
            fig_prob = go.Figure(go.Bar(
                x=[prob_dn * 100, prob_up * 100],
                y=["DOWN ↓", "UP ↑"],
                orientation="h",
                marker_color=["#da3633", "#2ea043"],
                text=[f"{prob_dn*100:.1f}%", f"{prob_up*100:.1f}%"],
                textposition="inside",
            ))
            fig_prob.update_layout(
                plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                font_color="#c9d1d9", height=140,
                xaxis=dict(range=[0, 100], gridcolor="#21262d"),
                margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            # Computed features
            st.markdown('<div class="section-header">Your 10 Input Features</div>', unsafe_allow_html=True)
            feat_vals = [ret, ma5, ma20, vol, mom, rsi, compound, pos_s, neg_s, sent_ma3]
            feat_df   = pd.DataFrame({"Feature": FEATURE_COLS, "Value": [round(v, 5) for v in feat_vals]})
            st.dataframe(feat_df.set_index("Feature"), use_container_width=True)

            # Warnings
            warns = []
            if rsi > 70:   warns.append("⚠️ RSI > 70 — overbought, possible reversal")
            if rsi < 30:   warns.append("⚠️ RSI < 30 — oversold, watch for bounce")
            if compound < -0.3: warns.append("⚠️ Strong negative sentiment detected")
            if vol > 0.02: warns.append("⚠️ High volatility — prediction less reliable")
            for w in warns:
                st.warning(w)


# ══════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")

    # ── Top metrics ────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Test Accuracy",    f"{acc*100:.2f}%")
    with c2: st.metric("ROC-AUC",          f"{auc:.4f}")
    with c3: st.metric("CV Mean Accuracy", f"{cv_scores.mean()*100:.2f}%")
    with c4: st.metric("CV Std Dev",       f"±{cv_scores.std()*100:.2f}%")

    col1, col2 = st.columns(2)

    # ── Confusion matrix ────────────────────────
    with col1:
        st.markdown("### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax = plt.subplots(figsize=(5, 4), facecolor="#161b22")
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Down","Up"], yticklabels=["Down","Up"], ax=ax,
                    linewidths=0.5, linecolor="#30363d", annot_kws={"size": 16})
        ax.set_facecolor("#161b22"); ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual", color="white"); ax.tick_params(colors="white")
        ax.set_title("", color="white"); fig_cm.patch.set_facecolor("#161b22")
        st.pyplot(fig_cm)

    # ── ROC Curve ───────────────────────────────
    with col2:
        st.markdown("### ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     line=dict(color="#58a6ff", width=2.5),
                                     name=f"AUC = {auc:.3f}"))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                     line=dict(color="#8b949e", dash="dash"), name="Random"))
        fig_roc.update_layout(
            plot_bgcolor="#161b22", paper_bgcolor="#161b22", font_color="#c9d1d9",
            height=300, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(bgcolor="#0d1117", bordercolor="#30363d"),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # ── Feature coefficients ────────────────────
    st.markdown("### Feature Importance (LR Coefficients)")
    lr_coefs = pipe.named_steps["lr"].coef_[0]
    coef_df  = pd.DataFrame({"Feature": FEATURE_COLS, "Coefficient": lr_coefs})
    coef_df  = coef_df.sort_values("Coefficient")
    colors   = ["#2ea043" if c > 0 else "#da3633" for c in coef_df["Coefficient"]]

    fig_coef = go.Figure(go.Bar(x=coef_df["Coefficient"], y=coef_df["Feature"],
                                orientation="h", marker_color=colors))
    fig_coef.add_vline(x=0, line_dash="dot", line_color="#8b949e")
    fig_coef.update_layout(
        plot_bgcolor="#161b22", paper_bgcolor="#161b22", font_color="#c9d1d9",
        height=350, xaxis_title="Coefficient Value",
        xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_coef, use_container_width=True)

    # ── Classification report ───────────────────
    st.markdown("### Classification Report")
    report = classification_report(y_test, y_pred, target_names=["Down","Up"], output_dict=True)
    rep_df = pd.DataFrame(report).T.round(3)
    st.dataframe(rep_df, use_container_width=True)

    # ── CV scores bar ───────────────────────────
    st.markdown("### Cross-Validation Accuracy (5 Folds)")
    fig_cv = go.Figure(go.Bar(
        x=[f"Fold {i+1}" for i in range(len(cv_scores))],
        y=(cv_scores * 100).round(2),
        marker_color="#58a6ff",
        text=[f"{s*100:.1f}%" for s in cv_scores],
        textposition="outside",
    ))
    fig_cv.add_hline(y=cv_scores.mean()*100, line_dash="dot",
                     line_color="#f0883e", annotation_text=f"Mean {cv_scores.mean()*100:.2f}%")
    fig_cv.update_layout(
        plot_bgcolor="#161b22", paper_bgcolor="#161b22", font_color="#c9d1d9",
        height=280, yaxis=dict(range=[0, 100], gridcolor="#21262d"),
        xaxis=dict(gridcolor="#21262d"), margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_cv, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE 4 — DATASET EXPLORER
# ══════════════════════════════════════════════
elif page == "📋 Dataset Explorer":
    st.title("📋 Dataset Explorer")
    st.markdown(f"**{len(df)} rows** · **{len(df.columns)} columns** · Ticker: `{ticker}`")

    # ── Filters ─────────────────────────────────
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        direction = st.selectbox("Filter by Direction", ["All", "UP days only", "DOWN days only"])
    with fc2:
        sentiment_filter = st.selectbox("Filter by Sentiment", ["All", "Positive (>0.05)", "Negative (<-0.05)", "Neutral"])
    with fc3:
        search = st.text_input("Search Headline", "")

    view = df[["Close","Return","RSI","MA5","MA20","Compound","Headline","Target"]].copy()
    view["Return"] = (view["Return"] * 100).round(3)
    view.index     = view.index.strftime("%Y-%m-%d")

    if direction == "UP days only":    view = view[view["Target"] == 1]
    if direction == "DOWN days only":  view = view[view["Target"] == 0]
    if sentiment_filter == "Positive (>0.05)": view = view[view["Compound"] > 0.05]
    if sentiment_filter == "Negative (<-0.05)": view = view[view["Compound"] < -0.05]
    if sentiment_filter == "Neutral":   view = view[(view["Compound"] >= -0.05) & (view["Compound"] <= 0.05)]
    if search: view = view[view["Headline"].str.contains(search, case=False)]

    view["Target"] = view["Target"].map({1: "↑ UP", 0: "↓ DOWN"})
    view = view.round(4)

    st.markdown(f"**Showing {len(view)} rows**")
    st.dataframe(view, use_container_width=True, height=420)

    # ── Sentiment distribution ───────────────────
    st.markdown("### Sentiment Distribution by Market Direction")
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(x=df[df["Target"]==1]["Compound"], name="UP days",
                                    marker_color="#2ea043", opacity=0.7, nbinsx=30))
    fig_dist.add_trace(go.Histogram(x=df[df["Target"]==0]["Compound"], name="DOWN days",
                                    marker_color="#da3633", opacity=0.7, nbinsx=30))
    fig_dist.update_layout(
        barmode="overlay", plot_bgcolor="#161b22", paper_bgcolor="#161b22",
        font_color="#c9d1d9", height=300, xaxis_title="VADER Compound Score",
        xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="#0d1117", bordercolor="#30363d"),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # ── Download ─────────────────────────────────
    csv = df.to_csv().encode("utf-8")
    st.download_button("⬇️ Download Full Dataset as CSV", data=csv,
                       file_name=f"{ticker}_sentiment_dataset.csv", mime="text/csv")
