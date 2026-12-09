"""
Technical Indicators Calculation Engine
Implements clean, strictly causal (backward-looking) financial technical indicators
used for market analysis and zero-leakage feature engineering in ML models.
"""

import numpy as np
import pandas as pd


def compute_sma(series, window):
    """Simple Moving Average (SMA)."""
    return series.rolling(window=window).mean()


def compute_ema(series, span):
    """Exponential Moving Average (EMA)."""
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(close_series, period=14):
    """
    Relative Strength Index (RSI) using Wilder's smoothing method.
    Normalized on a [0, 100] scale (NumPy-accelerated).
    """
    n = len(close_series)
    if n <= period:
        return pd.Series(50.0, index=close_series.index)

    delta = close_series.diff().to_numpy(dtype=float)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.full(n, np.nan, dtype=float)
    avg_loss = np.full(n, np.nan, dtype=float)
    avg_gain[period] = np.nanmean(gain[1 : period + 1])
    avg_loss[period] = np.nanmean(loss[1 : period + 1])

    for i in range(period + 1, n):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period

    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return pd.Series(rsi, index=close_series.index).fillna(50.0)


def compute_bollinger_bands(close_series, window=20, num_std=2.0):
    """Bollinger Bands (Middle, Upper, Lower, %B, and Bandwidth)."""
    middle = compute_sma(close_series, window)
    std = close_series.rolling(window=window).std()
    upper = middle + (num_std * std)
    lower = middle - (num_std * std)
    pct_b = (close_series - lower) / ((upper - lower) + 1e-9)
    bandwidth = (upper - lower) / (middle + 1e-9)

    return pd.DataFrame({
        "BB_Middle": middle,
        "BB_Upper": upper,
        "BB_Lower": lower,
        "BB_PctB": pct_b,
        "BB_Bandwidth": bandwidth,
    })


def compute_macd(close_series, fast=12, slow=26, signal=9):
    """
    Moving Average Convergence Divergence (MACD).
    Returns MACD Line, Signal Line, and MACD Histogram.
    """
    ema_fast = compute_ema(close_series, fast)
    ema_slow = compute_ema(close_series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line

    return pd.DataFrame({
        "MACD": macd_line,
        "MACD_Signal": signal_line,
        "MACD_Hist": histogram,
    })


def compute_atr(high, low, close, window=14):
    """Average True Range (ATR) measuring causal bar-by-bar volatility."""
    prev_close = close.shift(1)
    tr1 = (high - low).to_numpy(dtype=float)
    tr2 = (high - prev_close).abs().to_numpy(dtype=float)
    tr3 = (low - prev_close).abs().to_numpy(dtype=float)
    tr = pd.Series(np.fmax(tr1, np.fmax(tr2, tr3)), index=close.index)
    return tr.rolling(window=window).mean()


def enrich_with_indicators(df):
    """
    Takes an OHLCV DataFrame and appends strictly causal technical and
    range-based volatility features for analysis and zero-leakage ML.
    """
    df = df.copy()
    close = df["Close"]

    # Moving averages & scale-invariant trend ratios
    df["SMA_7"] = compute_sma(close, 7)
    df["SMA_20"] = compute_sma(close, 20)
    df["SMA_50"] = compute_sma(close, 50)
    df["EMA_9"] = compute_ema(close, 9)
    df["EMA_21"] = compute_ema(close, 21)

    df["Price_vs_SMA20"] = (close - df["SMA_20"]) / (df["SMA_20"] + 1e-9)
    df["EMA_Spread"] = (df["EMA_9"] - df["EMA_21"]) / (close + 1e-9)

    # Momentum oscillators
    df["RSI_14"] = compute_rsi(close, 14)

    # Volatility & Bands (direct column assignment avoids expensive pd.concat)
    bb_mid = df["SMA_20"]
    bb_std = close.rolling(window=20).std()
    bb_up = bb_mid + (2.0 * bb_std)
    bb_lo = bb_mid - (2.0 * bb_std)
    df["BB_Middle"] = bb_mid
    df["BB_Upper"] = bb_up
    df["BB_Lower"] = bb_lo
    df["BB_PctB"] = (close - bb_lo) / ((bb_up - bb_lo) + 1e-9)
    df["BB_Bandwidth"] = (bb_up - bb_lo) / (bb_mid + 1e-9)

    ema_fast = compute_ema(close, 12)
    ema_slow = compute_ema(close, 26)
    macd_line = ema_fast - ema_slow
    macd_sig = compute_ema(macd_line, 9)
    macd_hist = macd_line - macd_sig
    df["MACD"] = macd_line
    df["MACD_Signal"] = macd_sig
    df["MACD_Hist"] = macd_hist
    df["MACD_Norm"] = macd_line / (close + 1e-9)
    df["MACD_Hist_Norm"] = macd_hist / (close + 1e-9)

    df["ATR_14"] = compute_atr(df["High"], df["Low"], close, 14)
    df["ATR_Pct"] = df["ATR_14"] / (close + 1e-9)

    # Volume & intraday range features
    vol_ma20 = df["Volume"].rolling(window=20).mean()
    df["Volume_Ratio"] = df["Volume"] / (vol_ma20 + 1e-9)
    df["HL_Range_Pct"] = (df["High"] - df["Low"]) / (close + 1e-9)

    # Causal rolling econometric volatility estimators (for volatility-aware ML)
    log_ret = np.log(close / close.shift(1))
    df["Return_1d"] = close.pct_change()
    df["LogReturn"] = log_ret
    df["RealizedVol_24"] = log_ret.rolling(window=24).std()
    hl_sq = np.log(df["High"] / (df["Low"] + 1e-9)) ** 2
    df["ParkinsonVol_24"] = np.sqrt(hl_sq.rolling(window=24).mean() / (4.0 * np.log(2.0)))

    return df
