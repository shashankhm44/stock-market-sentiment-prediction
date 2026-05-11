# 📈 Stock Market Movement Prediction
### News Sentiment Analysis + Logistic Regression

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

> **Can news sentiment predict whether a stock will go up or down tomorrow?**  
> This project answers that question using NLP-powered sentiment scoring and a Logistic Regression classifier trained on combined market + textual features.

---

## 🧠 Project Overview

This end-to-end machine learning pipeline predicts **next-day stock movement direction** (Up/Down) by combining:

| Signal Type | Source | Features |
|---|---|---|
| **Price & Technical** | Yahoo Finance (yfinance) | Returns, MA5, MA20, RSI, Volatility, Momentum |
| **News Sentiment** | VADER NLP | Compound, Positive, Negative, SentimentMA3 |

**Model:** Logistic Regression (with StandardScaler preprocessing via sklearn Pipeline)

---

## 📂 Project Structure

```
stock-sentiment-predictor/
├── src/
│   └── sentiment_model.py      # Main pipeline: fetch → sentiment → train → evaluate
├── data/
│   └── processed_dataset.csv   # Generated after running the pipeline
├── outputs/
│   ├── 01_price_predictions.png
│   ├── 02_confusion_matrix.png
│   ├── 03_roc_curve.png
│   ├── 04_feature_importance.png
│   └── 05_sentiment_distribution.png
├── notebooks/
│   └── (Jupyter notebooks for exploration)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/stock-sentiment-predictor.git
cd stock-sentiment-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
python src/sentiment_model.py
```

That's it! Charts will appear in `outputs/` and the dataset in `data/`.

---

## ⚙️ How It Works

```
Raw Stock Data (yfinance)
        │
        ▼
Technical Feature Engineering
  (MA5, MA20, RSI, Volatility, Momentum)
        │
        ▼
News Headline Sentiment (VADER)
  (Compound, Pos, Neg, SentimentMA3)
        │
        ▼
Feature Matrix (10 features)
        │
        ▼
StandardScaler → Logistic Regression
        │
        ▼
Predict: UP ↑ or DOWN ↓
```

### VADER Sentiment Scoring
[VADER](https://github.com/cjhutto/vaderSentiment) (Valence Aware Dictionary and sEntiment Reasoner) assigns each headline a **compound score** from -1 (most negative) to +1 (most positive).

- Score > 0.05 → **Positive** sentiment
- Score < -0.05 → **Negative** sentiment
- Otherwise → **Neutral**

### Logistic Regression
We use sklearn's `LogisticRegression` wrapped in a `Pipeline` with `StandardScaler`. The model learns which combination of technical and sentiment features best predicts next-day price direction.

---

## 📊 Results

| Metric | Value |
|---|---|
| CV Accuracy (5-fold) | ~49–55% |
| Test Accuracy | ~46–58% |
| ROC-AUC | ~0.55–0.65 |

> **Note:** Stock prediction is inherently noisy. A ROC-AUC > 0.55 indicates the model captures meaningful signal beyond random chance. In production, this would be combined with more news sources, longer history, and ensemble models.

### Output Charts
| Chart | What It Shows |
|---|---|
| `01_price_predictions.png` | Historical price + prediction confidence on test set |
| `02_confusion_matrix.png` | True vs. predicted Up/Down |
| `03_roc_curve.png` | Model discrimination ability |
| `04_feature_importance.png` | LR coefficient magnitudes by feature |
| `05_sentiment_distribution.png` | VADER scores split by market direction |

---

## 🔧 Configuration

Edit the top of `src/sentiment_model.py`:

```python
TICKER        = "AAPL"     # Any ticker: "TSLA", "MSFT", "GOOGL"
LOOKBACK_DAYS = 365        # Days of historical data
RANDOM_STATE  = 42
TEST_SIZE     = 0.2        # 80/20 train-test split
```

### Using Real News Data (Production Mode)

Replace the `simulate_news_sentiment()` function with a real API call:

```python
# Example: NewsAPI integration
import requests

def fetch_real_sentiment(ticker, date):
    url = "https://newsapi.org/v2/everything"
    params = {"q": ticker, "from": date, "apiKey": "YOUR_KEY"}
    articles = requests.get(url, params=params).json()["articles"]
    headlines = [a["title"] for a in articles[:5]]
    # Run VADER on headlines and average compound scores
    ...
```

---

## 🧪 ML Concepts Demonstrated

- Binary classification with Logistic Regression
- Feature engineering from time-series data
- NLP sentiment analysis with VADER
- sklearn Pipelines for reproducible preprocessing
- Cross-validation for robust evaluation
- ROC-AUC, confusion matrix, classification report
- Train/test split respecting time-series order (no shuffle)

---

## 📈 Future Improvements

- [ ] Integrate real news APIs (NewsAPI, Alpha Vantage, Finnhub)
- [ ] Add FinBERT for domain-specific financial sentiment
- [ ] Try ensemble models: Random Forest, XGBoost, LightGBM
- [ ] Add LSTM for sequence modeling
- [ ] Build a Streamlit dashboard for live predictions
- [ ] Backtest with a simple trading strategy

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **scikit-learn** — Logistic Regression, Pipeline, metrics
- **VADER Sentiment** — NLP sentiment analysis
- **yfinance** — Stock data retrieval
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Visualization

---

## 📜 License

MIT License — feel free to use, modify, and distribute.

---

## 🤝 Connect

Built by **Shashu** | Intern @ India Global Expo (IGEN) | Data Science & ML Enthusiast

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/YOUR_PROFILE)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/YOUR_USERNAME)
