# Predictive Analysis of Bitcoin Prices Using Machine Learning
## BITS Pilani M.Tech Dissertation (`SSWTZG628T`) — Forecasting, Econometric Volatility & Composite Viability Index (CVI)

[![Python 3.11](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Primary_App-Streamlit_1.68-FF4B4B.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch_LSTM-EE4C2C.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Statsmodels](https://img.shields.io/badge/Econometrics-Statsmodels-purple.svg)](https://www.statsmodels.org/)

---

## Executive Summary
**Predictive Analysis of Bitcoin Prices** is the unified M.Tech Dissertation software system (`streamlit_app.py`) integrating leakage-free multi-model forecasting (**ARIMA, Random Forest, Gradient Boosting, and 2-Layer PyTorch Stacked LSTM**), high-efficiency intraday volatility estimators (**Parkinson & Garman-Klass**), tail-risk analytics (**95%/99% VaR & CVaR**), and the **Composite Viability Index (CVI)** risk-gating framework.

> **Primary Application Identity:** All active dissertation modules, validation benchmarks, and exports live in **`streamlit_app.py`** (`launch_streamlit.bat` → `http://localhost:8501`) structured across **7 cohesive sections**:
> `01. Executive Dashboard` · `02. Predictive Analytics` · `03. Volatility & Risk Studio` · `04. Composite Viability Index` · `05. Research & Experiments` · `06. Research Methodology` · `07. Reports & Export`.
> *(Legacy folders `Web/` and `standalone_website/` are archival prototypes retained only for reference.)*

---

## Key Features & Scientific Contributions

### 1. Econometric Volatility Modeling
- **Close-to-Close Realized Volatility**: Rolling 7-day, 30-day, and 90-day annualized standard deviation ($\sigma_{daily} \times \sqrt{365}$).
- **Parkinson (1980) High-Low Volatility Estimator**: Exploits intraday price extremes, offering ~5x greater statistical efficiency than close-to-close measures.
- **Garman-Klass (1980) OHLC Volatility Estimator**: Synthesizes Open, High, Low, and Close prices for maximum theoretical efficiency (~8x).
- **Tail Risk & Downside Exposure**: Daily Value-at-Risk (Parametric and Historical VaR at 95% and 99%) and Conditional Value-at-Risk (CVaR / Expected Shortfall).
- **Peak-to-Trough Drawdown Analysis**: Quantifies maximum historical capital depreciation and drawdown duration.

### 2. Monetary Viability Assessment Framework
- **Composite Viability Index (CVI)**: An objective 0–100 index assessing Price Stability (25%), Risk-Adjusted Returns (25%), Downside Protection (25%), and Return Viability (25%).
- **Risk-Adjusted Ratios**: Annualized Sharpe Ratio, Sortino Ratio (isolating downside risk), and Calmar Ratio.
- **Fiat Currency Gap Benchmark**: Comparative volatility multiplier benchmarked against EUR/USD and GBP/USD exchange rates.

### 3. Machine Learning & Predictive Modeling
- **Zero Forward-Looking Bias**: Chronological train/test splitting (85/15) preserving temporal sequence.
- **Engineered Feature Pipeline**: Lagged prices ($t-1 \dots t-7$), Moving Averages (SMA 7, 20, 50, EMA 9, 21), Relative Strength Index (RSI 14), Bollinger Bands, MACD, and Average True Range (ATR 14).
- **Multi-Model Benchmark**:
  - **Random Forest Regressor** (Ensemble Bagging)
  - **Gradient Boosting Regressor** (Sequential Boosting)
  - **AutoRegressive Time-Series / ARIMA** (Econometric Forecaster)
  - **Multi-Layer Perceptron (MLP)** (Deep Feedforward Neural Network)
- **Evaluation Suite**: MAE, RMSE, MAPE, $R^2$ Score, and Directional Accuracy (% of correct up/down forecasts).
- **7-Day Recursive Multi-Step Forecast**: Future trajectory with widening 95% confidence intervals.

### 4. Unified 7-Section Web Application
- **Single Primary Portal:** Built exclusively in Streamlit (`streamlit_app.py`), organizing market intelligence, forecasts, risk/CVI, empirical proof, methodology, and CSV/Markdown exports cleanly in one place.
- **Live Market Connectivity:** Connects to Binance and CoinGecko public REST APIs plus Open-ER 166-currency FX rates with instant local CSV caching and automatic offline fallback.

---

## Directory Structure
```
Applied Project/
├── launch_streamlit.bat             # One-click Windows launcher -> http://localhost:8501
├── streamlit_app.py                 # Primary 7-section web application
├── run_analysis.py                  # CLI benchmark running econometric & ML pipelines
├── requirements.txt                 # Verified Python dependencies
├── README.md                        # Project documentation
│
├── src/                             # Core modular analytical engine
│   ├── __init__.py
│   ├── data_loader.py               # Live API connectors (Binance/CoinGecko) & CSV caching
│   ├── fx_rates.py                  # Open-ER 166-currency live FX & timezone sync
│   ├── indicators.py                # Vector-optimized technical indicators (RSI, MACD, BB)
│   ├── volatility_engine.py         # Parkinson, Garman-Klass, Realized Volatility, VaR & CVaR
│   ├── viability_analyzer.py        # Composite Viability Index, CVI Sensitivity & Cost-Adjusted Backtest
│   └── ml_models.py                 # 70/15/15 purged train/val/test ARIMA, RF, GB, LSTM & PICP calibration
│
├── tests/                           # Automated unit tests for core prediction & CVI engines
└── data/                            # Persistent historical OHLCV datasets (BTC, ETH, SOL, XRP)
```

---

## Quick Start Guide

### Prerequisites
Python 3.10, 3.11, or 3.12 installed.

### 1. Launch the Primary Streamlit Web Application
Double-click `launch_streamlit.bat` or run:
```bash
streamlit run streamlit_app.py
```
Opens the interactive web application at `http://localhost:8501` with live Binance & CoinGecko `1h`/`1d` data ingestion, real-time predictions (ARIMA, Random Forest, Gradient Boosting, PyTorch Stacked LSTM), econometric volatility, Composite Viability Index (CVI) sensitivity analysis, cost-adjusted backtesting, and an interactive Algorithm Code Explorer.

### 2. Run Core Unit Tests
```bash
pytest -v
```

### 3. Run the Terminal Econometric & ML Benchmark
```bash
python run_analysis.py
```

---

## Empirical Benchmark Results (Bitcoin Sample)

| Model Architecture | Out-of-Sample MAE | Out-of-Sample RMSE | MAPE (%) | $R^2$ Score | Directional Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ARIMA / AutoRegressive** | **$1,375.61** | **$1,950.98** | **1.91%** | **0.9531** | **55.94%** |
| **Random Forest Regressor** | $1,721.82 | $2,257.33 | 2.33% | 0.9372 | 48.25% |
| **Gradient Boosting Regressor** | $1,794.56 | $2,354.23 | 2.43% | 0.9317 | 48.95% |
| **Neural Network (Deep MLP)** | $2,034.64 | $2,642.98 | 2.82% | 0.9139 | 48.95% |

---

## Academic Integrity & Plagiarism Statement
This project has been rebuilt from first principles. All legacy student names, hardcoded third-party blog snippets, and broken dependencies have been replaced with original, modular, and scientifically documented implementations conforming to university academic standards.
