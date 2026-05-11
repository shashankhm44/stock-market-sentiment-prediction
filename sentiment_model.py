"""
Stock Market Movement Prediction Using News Sentiment + Logistic Regression
Author: Shashank H M
Domain: Data Science & Machine Learning
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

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

# yfinance is used in production; we use a realistic synthetic generator here
# for offline/sandboxed environments. Swap fetch_stock_data() with the yfinance
# version (commented below) when running with internet access.

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
TICKER       = "AAPL"
LOOKBACK_DAYS = 365          # 1 year of history
RANDOM_STATE  = 42
TEST_SIZE     = 0.2

# ─────────────────────────────────────────────
# STEP 1: FETCH STOCK DATA
# ─────────────────────────────────────────────

def fetch_stock_data(ticker: str, days: int) -> pd.DataFrame:
    """
    Generate realistic synthetic OHLCV data (used for offline/demo mode).
    In production replace with:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end)
    """
    print(f"\n📈 Generating synthetic stock data for {ticker} (demo mode) ...")
    rng   = np.random.default_rng(RANDOM_STATE)
    n     = days
    dates = pd.bdate_range(end=datetime.today(), periods=n)   # business days only

    # Geometric Brownian Motion for realistic price path
    mu, sigma = 0.0003, 0.012
    returns   = rng.normal(mu, sigma, n)
    price     = 170 * np.exp(np.cumsum(returns))              # start near AAPL ~$170

    close  = price
    high   = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low    = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    open_  = close * (1 + rng.normal(0, 0.003, n))
    volume = rng.integers(50_000_000, 120_000_000, n).astype(float)

    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    }, index=dates)

    # Target: 1 if next-day return > 0, else 0
    df["Return"]     = df["Close"].pct_change()
    df["Target"]     = (df["Return"].shift(-1) > 0).astype(int)

    # Technical features
    df["MA5"]        = df["Close"].rolling(5).mean()
    df["MA20"]       = df["Close"].rolling(20).mean()
    df["Volatility"] = df["Return"].rolling(5).std()
    df["Momentum"]   = df["Close"] - df["Close"].shift(5)

    delta     = df["Close"].diff()
    gain      = delta.clip(lower=0).rolling(14).mean()
    loss      = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    df.dropna(inplace=True)
    print(f"   ✅ {len(df)} trading days  |  {df.index[0].date()} → {df.index[-1].date()}")
    return df


# ─────────────────────────────────────────────
# STEP 2: SIMULATE NEWS SENTIMENT
# ─────────────────────────────────────────────

def simulate_news_sentiment(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    In a production system you'd call a News API (NewsAPI / Alpha Vantage).
    Here we simulate daily headline sentiment that correlates with price
    movement + realistic noise — so the model has something meaningful to learn.
    """
    print("\n📰 Generating synthetic news sentiment ...")
    analyzer   = SentimentIntensityAnalyzer()
    rng        = np.random.default_rng(RANDOM_STATE)

    # Positive & negative headline pools
    positive_headlines = [
        f"{ticker} beats earnings expectations with record revenue",
        f"Analysts upgrade {ticker} to strong buy",
        f"{ticker} announces breakthrough product launch",
        f"Investors bullish on {ticker} amid strong guidance",
        f"{ticker} reports better-than-expected quarterly results",
        f"Strong demand drives {ticker} stock higher",
        f"{ticker} expands market share in key segment",
    ]
    negative_headlines = [
        f"{ticker} misses earnings, shares tumble",
        f"Analysts downgrade {ticker} citing slowing growth",
        f"{ticker} faces regulatory scrutiny",
        f"Supply chain concerns weigh on {ticker}",
        f"{ticker} cuts guidance amid weak demand",
        f"Rising costs pressure {ticker} margins",
        f"Investors flee {ticker} after disappointing outlook",
    ]
    neutral_headlines = [
        f"{ticker} reports in-line results",
        f"Market watches {ticker} ahead of earnings",
        f"{ticker} holds steady amid mixed signals",
    ]

    sentiments = []
    for i, (date, row) in enumerate(df.iterrows()):
        actual_move = float(row["Return"])          # today's actual return (scalar)
        noise       = rng.normal(0, 0.3)

        # Bias headline choice toward actual market movement
        score_bias  = actual_move * 5 + noise
        if score_bias > 0.2:
            headline = rng.choice(positive_headlines)
        elif score_bias < -0.2:
            headline = rng.choice(negative_headlines)
        else:
            headline = rng.choice(neutral_headlines)

        scores = analyzer.polarity_scores(headline)
        sentiments.append({
            "Date":            date,
            "Headline":        headline,
            "Compound":        scores["compound"],
            "Positive":        scores["pos"],
            "Negative":        scores["neg"],
            "Neutral":         scores["neu"],
        })

    sent_df = pd.DataFrame(sentiments).set_index("Date")
    # Rolling 3-day mean sentiment as an extra feature
    sent_df["SentimentMA3"] = sent_df["Compound"].rolling(3).mean()

    merged = df.join(sent_df, how="inner").dropna()
    print(f"   ✅ Sentiment features added  |  {len(merged)} samples")
    return merged


# ─────────────────────────────────────────────
# STEP 3: TRAIN LOGISTIC REGRESSION
# ─────────────────────────────────────────────

FEATURE_COLS = [
    "Return", "MA5", "MA20", "Volatility",
    "Momentum", "RSI",
    "Compound", "Positive", "Negative", "SentimentMA3",
]

def train_model(df: pd.DataFrame):
    """Train, evaluate, and return the fitted pipeline + test split."""
    X = df[FEATURE_COLS]
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, C=0.5)),
    ])

    print("\n🤖 Training Logistic Regression ...")
    pipeline.fit(X_train, y_train)

    # Cross-validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")
    print(f"   CV Accuracy:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    print(f"   Test Accuracy: {acc:.4f}  |  ROC-AUC: {auc:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Down", "Up"]))

    return pipeline, X_test, y_test, y_pred, y_proba


# ─────────────────────────────────────────────
# STEP 4: VISUALISATIONS
# ─────────────────────────────────────────────

def plot_results(df, pipeline, X_test, y_test, y_pred, y_proba, ticker, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    palette = {"Up": "#2ecc71", "Down": "#e74c3c"}

    # ── Fig 1: Stock price + predictions ──────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), facecolor="#0d1117")
    fig.suptitle(f"{ticker} — Price & Prediction Overview", color="white", fontsize=15, y=1.01)

    test_dates = X_test.index
    ax1 = axes[0]
    ax1.set_facecolor("#0d1117")
    ax1.plot(df.index, df["Close"], color="#58a6ff", linewidth=1.5, label="Close Price")
    ax1.set_ylabel("Price (USD)", color="white")
    ax1.tick_params(colors="white"); ax1.spines[:].set_color("#30363d")
    ax1.legend(facecolor="#161b22", labelcolor="white")

    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")
    correct   = y_pred == y_test.values
    incorrect = ~correct
    ax2.scatter(test_dates[correct],   y_proba[correct],   c="#2ecc71", s=20, label="Correct",   alpha=0.8)
    ax2.scatter(test_dates[incorrect], y_proba[incorrect], c="#e74c3c", s=20, label="Incorrect", alpha=0.8)
    ax2.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("P(Up)", color="white"); ax2.set_xlabel("Date", color="white")
    ax2.tick_params(colors="white"); ax2.spines[:].set_color("#30363d")
    ax2.legend(facecolor="#161b22", labelcolor="white")

    plt.tight_layout()
    fig.savefig(f"{out_dir}/01_price_predictions.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    # ── Fig 2: Confusion matrix ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0d1117")
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Down", "Up"], yticklabels=["Down", "Up"], ax=ax,
                linewidths=0.5, linecolor="#30363d")
    ax.set_title("Confusion Matrix", color="white", fontsize=13)
    ax.set_xlabel("Predicted", color="white"); ax.set_ylabel("Actual", color="white")
    ax.tick_params(colors="white"); ax.set_facecolor("#0d1117")
    fig.savefig(f"{out_dir}/02_confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    # ── Fig 3: ROC Curve ───────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_val      = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.plot(fpr, tpr, color="#58a6ff", lw=2, label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "gray", linestyle="--", lw=1)
    ax.set_xlabel("False Positive Rate", color="white"); ax.set_ylabel("True Positive Rate", color="white")
    ax.set_title("ROC Curve", color="white", fontsize=13)
    ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
    ax.legend(facecolor="#161b22", labelcolor="white")
    fig.savefig(f"{out_dir}/03_roc_curve.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    # ── Fig 4: Feature importance (coefficients) ───────────────────────────────
    lr      = pipeline.named_steps["lr"]
    coefs   = lr.coef_[0]
    feat_df = pd.DataFrame({"Feature": FEATURE_COLS, "Coefficient": coefs})
    feat_df = feat_df.reindex(feat_df["Coefficient"].abs().sort_values(ascending=True).index)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    colors = ["#2ecc71" if c > 0 else "#e74c3c" for c in feat_df["Coefficient"]]
    ax.barh(feat_df["Feature"], feat_df["Coefficient"], color=colors)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title("Logistic Regression — Feature Coefficients", color="white", fontsize=13)
    ax.set_xlabel("Coefficient Value", color="white")
    ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
    fig.savefig(f"{out_dir}/04_feature_importance.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    # ── Fig 5: Sentiment distribution ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    for label, col in [(1, "#2ecc71"), (0, "#e74c3c")]:
        subset = df[df["Target"] == label]["Compound"]
        ax.hist(subset, bins=30, alpha=0.7, color=col, label=("Up day" if label else "Down day"), edgecolor="none")
    ax.set_xlabel("VADER Compound Score", color="white")
    ax.set_ylabel("Frequency", color="white")
    ax.set_title("News Sentiment Distribution by Market Direction", color="white", fontsize=13)
    ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
    ax.legend(facecolor="#161b22", labelcolor="white")
    fig.savefig(f"{out_dir}/05_sentiment_distribution.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    print(f"\n   ✅ All charts saved to ./{out_dir}/")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Stock Market Movement Prediction")
    print("  News Sentiment + Logistic Regression")
    print("=" * 60)

    df               = fetch_stock_data(TICKER, LOOKBACK_DAYS)
    df               = simulate_news_sentiment(df, TICKER)
    pipeline, X_test, y_test, y_pred, y_proba = train_model(df)
    plot_results(df, pipeline, X_test, y_test, y_pred, y_proba, TICKER)

    # Save processed dataset
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/processed_dataset.csv", index=False)
    print("\n💾 Dataset saved to data/processed_dataset.csv")
    print("\n✅ Pipeline complete!")
