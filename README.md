[README (3).md](https://github.com/user-attachments/files/31028195/README.3.md)
# 📈 Market Regime Detector

> An end-to-end Machine Learning system that detects whether the NIFTY50 is in a **Bull** or **Bear** market phase using unsupervised + supervised learning — trained on 20 years of real market data.

🔴 **Live Demo:** [vedant-market-regime-detector.streamlit.app](https://vedant-market-regime-detector.streamlit.app/)

---

## 🎯 What Problem Does This Solve?

Stock markets go through distinct phases — Bull (rising), Bear (falling), and Sideways (choppy). Knowing which phase you're in helps make smarter investment decisions.

**The challenge:** Nobody labels this data for you. There's no CSV that says "this day = Bear market." This project discovers market regimes automatically from raw price data using unsupervised learning, then predicts tomorrow's regime using supervised learning.

---

## 🧠 How It Works

### Two-Phase Architecture

```
Phase 1 — Unsupervised (KMeans Clustering)
  Raw NIFTY50 price data
        ↓
  Feature Engineering (5 signals)
        ↓
  KMeans clusters similar days together
        ↓
  Clusters interpreted as Bull / Bear regimes

Phase 2 — Supervised (Random Forest Classifier)
  Today's 5 features
        ↓
  Random Forest (trained on KMeans labels)
        ↓
  Tomorrow's predicted regime
```

### Features Engineered

| Feature | Formula | What It Measures |
|---|---|---|
| Log Return | `log(Close / Close.shift(1))` | Daily price direction |
| Volatility | `return.rolling(20).std()` | Market risk / choppiness |
| RSI (14) | Relative Strength Index | Momentum — overbought/oversold |
| SMA Ratio | `SMA50 / SMA200` | Long-term trend direction |
| Momentum | `Close.pct_change(20)` | 20-day price momentum |

---

## 📊 Results

| Metric | Value |
|---|---|
| Test Accuracy | **91%** |
| Macro F1 Score | **0.87** |
| Cross-validated F1 | **0.87 ± 0.07** |
| Training Data | 20 years NIFTY50 (2007–2024) |
| Classes | Bull, Bear |

### Backtest Results (₹1,00,000 invested)

| Strategy | Final Value | Return |
|---|---|---|
| Regime Strategy | ₹74,57,538 | +7357% |
| Buy & Hold | ₹4,54,618 | +354% |
| **Outperformance** | | **+7002%** |

> Strategy: Invest during Bull regimes. Move to cash during Bear regimes.

### Feature Importances

```
volatility  ████████████████████████████████ 0.33
sma_ratio   ██████████████████████████ 0.26
rsi         █████████████████████ 0.22
momentum    █████████████████ 0.17
return      ██ 0.02
```

**Key insight:** Volatility is the strongest signal — Bear markets are defined by sustained high volatility, not just price direction.

---

## 🖥️ App Features

- **Live regime prediction** with confidence score
- **Regime transition alerts** — detects when market is switching phases
- **Interactive timeline** — color-coded Bull/Bear price chart with confidence band
- **Backtesting engine** — equity curve vs Buy & Hold comparison
- **Current signals dashboard** — all 5 features with real-time readings
- **Bloomberg terminal UI** — dark professional design

---

## 🛠️ Tech Stack

```
Data          yfinance (Yahoo Finance API)
Processing    pandas, numpy
ML            scikit-learn (KMeans, RandomForestClassifier, Pipeline)
Deployment    Streamlit, Streamlit Cloud
Visualization matplotlib
Persistence   joblib
```

---

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/Vedant2004X/market-regime-detector.git
cd market-regime-detector

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## 📁 Project Structure

```
market-regime-detector/
│
├── app.py                  ← Streamlit web application
├── regime_pipeline.pkl     ← Trained Random Forest classifier
├── kmeans_scaler.pkl       ← StandardScaler for KMeans features
├── kmeans_model.pkl        ← Fitted KMeans clustering model
├── requirements.txt        ← Python dependencies
└── README.md               ← You are here
```

---

## 📖 ML Concepts Applied

This project covers Chapters 1–3 of *Hands-On Machine Learning* by Aurélien Géron:

- **Ch 1** — Supervised vs unsupervised learning (KMeans → Random Forest pipeline)
- **Ch 2** — End-to-end ML workflow: data → features → Pipeline → cross-validation
- **Ch 3** — Classification metrics: precision, recall, F1, confusion matrix, cross_val_score

---

## ⚠️ Disclaimer

This project is for educational and portfolio purposes only. It is **not financial advice**. Past backtested performance does not guarantee future results.

---

## 👨‍💻 Author

**Vedant** — Final year B.Tech CSE student, NMIET Pune  
President, Meta Coders Club (500+ members)  

[![GitHub](https://img.shields.io/badge/GitHub-Vedant2004X-black?logo=github)](https://github.com/Vedant2004X)
[![Live Demo](https://img.shields.io/badge/Live-Demo-green?logo=streamlit)](https://vedant-market-regime-detector.streamlit.app/)
