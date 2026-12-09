"""
Econometric Volatility Engine
Implements quantitative financial models to estimate and analyze
the volatility dynamics of cryptocurrencies across daily ('1d') and hourly ('1h') bars.

Models:
1. Close-to-Close Realized Volatility (Annualized)
2. Parkinson Extreme-Value Volatility (High-Low spread)
3. Garman-Klass Volatility (Open-High-Low-Close)
4. Value-at-Risk (VaR 95% and VaR 99% - Parametric and Historical)
5. Conditional Value-at-Risk (CVaR / Expected Shortfall)
6. Maximum Drawdown (MDD) and Drawdown series
"""

import numpy as np
import pandas as pd
from scipy import stats


def get_periods_per_year(interval="1d"):
    """Returns annualization bar count (365 for daily, 8760 for hourly)."""
    return 365 * 24 if str(interval).lower() == "1h" else 365


def compute_realized_volatility(close_series, window=30, periods_per_year=365):
    """
    Computes rolling annualized close-to-close realized volatility:
    sigma = std(ln(P_t / P_{t-1})) * sqrt(periods_per_year)
    """
    log_returns = np.log(close_series / close_series.shift(1))
    rolling_std = log_returns.rolling(window=window).std()
    return rolling_std * np.sqrt(periods_per_year)


def compute_parkinson_volatility(high_series, low_series, window=30, periods_per_year=365):
    """
    Parkinson (1980) High-Low Extreme Value Volatility Estimator:
    sigma_P = sqrt( periods_per_year / (4 * ln(2) * N) * sum( ln(H_i / L_i)^2 ) )
    Approximately 5x more statistically efficient than close-to-close estimators.
    """
    hl_ratio = np.log(high_series / (low_series + 1e-9))
    hl_sq = hl_ratio ** 2
    factor = 1.0 / (4.0 * np.log(2.0))
    return np.sqrt(hl_sq.rolling(window=window).mean() * factor) * np.sqrt(periods_per_year)


def compute_garman_klass_volatility(open_series, high_series, low_series, close_series, window=30, periods_per_year=365):
    """
    Garman & Klass (1980) OHLC Volatility Estimator:
    Incorporates Open, High, Low, and Close prices (~8x efficiency).
    """
    hl_term = 0.5 * (np.log(high_series / (low_series + 1e-9)) ** 2)
    co_term = (2.0 * np.log(2.0) - 1.0) * (np.log(close_series / (open_series + 1e-9)) ** 2)
    combined = hl_term - co_term
    return np.sqrt(combined.rolling(window=window).mean().clip(lower=0)) * np.sqrt(periods_per_year)


def compute_drawdown_series(close_series):
    """Computes cumulative running maximum and drawdown series."""
    running_max = close_series.cummax()
    return (close_series - running_max) / running_max


def compute_var_and_cvar(returns_series, confidence_levels=(0.95, 0.99)):
    """
    Computes Parametric and Historical Value-at-Risk (VaR)
    and Conditional Value-at-Risk (CVaR / Expected Shortfall) per bar.
    """
    clean_returns = returns_series.dropna()
    results = {}

    if len(clean_returns) == 0:
        for conf in confidence_levels:
            results[f"VaR_{int(conf * 100)}_Hist"] = 0.0
            results[f"CVaR_{int(conf * 100)}_Hist"] = 0.0
            results[f"VaR_{int(conf * 100)}_Param"] = 0.0
        return results

    mu = clean_returns.mean()
    sigma = clean_returns.std()

    for conf in confidence_levels:
        alpha = 1.0 - conf
        hist_var = -np.percentile(clean_returns, alpha * 100)
        tail_losses = clean_returns[clean_returns <= -hist_var]
        hist_cvar = -tail_losses.mean() if len(tail_losses) > 0 else hist_var

        z_score = stats.norm.ppf(conf)
        param_var = -(mu - z_score * sigma)

        results[f"VaR_{int(conf * 100)}_Hist"] = round(float(hist_var), 4)
        results[f"CVaR_{int(conf * 100)}_Hist"] = round(float(hist_cvar), 4)
        results[f"VaR_{int(conf * 100)}_Param"] = round(float(param_var), 4)

    return results


def classify_volatility_regime(current_vol, historical_vol_series):
    """
    Classifies the asset's current volatility environment into regimes
    based on historical quantiles (Low, Moderate, Elevated, Extreme).
    """
    clean_vol = historical_vol_series.dropna()
    if len(clean_vol) < 4 or np.isnan(current_vol):
        return "Moderate Volatility Regime (Normal Market)"
    q25 = clean_vol.quantile(0.25)
    q50 = clean_vol.quantile(0.50)
    q75 = clean_vol.quantile(0.75)

    if current_vol < q25:
        return "Low Volatility Regime (Stable Compression)"
    elif current_vol < q50:
        return "Moderate Volatility Regime (Normal Market)"
    elif current_vol < q75:
        return "Elevated Volatility Regime (Expanding Activity)"
    else:
        return "Extreme Volatility Regime (High Risk / Capitulation)"


def generate_volatility_profile(df, interval="1d", window=None):
    """
    Produces a comprehensive econometric volatility summary for a cryptocurrency DataFrame.
    Defaults to 30-day window on daily data or 72-hour (3-day) window on hourly data.
    """
    df = df.copy()
    periods_per_year = get_periods_per_year(interval)
    if window is None:
        window = 72 if str(interval).lower() == "1h" else 30

    log_returns = np.log(df["Close"] / df["Close"].shift(1))

    df["Vol_Realized_30d"] = compute_realized_volatility(df["Close"], window=window, periods_per_year=periods_per_year)
    df["Vol_Parkinson_30d"] = compute_parkinson_volatility(df["High"], df["Low"], window=window, periods_per_year=periods_per_year)
    df["Vol_GarmanKlass_30d"] = compute_garman_klass_volatility(
        df["Open"], df["High"], df["Low"], df["Close"], window=window, periods_per_year=periods_per_year
    )
    df["Drawdown"] = compute_drawdown_series(df["Close"])

    current_realized = float(df["Vol_Realized_30d"].dropna().iloc[-1]) if df["Vol_Realized_30d"].notna().any() else 0.0
    current_parkinson = float(df["Vol_Parkinson_30d"].dropna().iloc[-1]) if df["Vol_Parkinson_30d"].notna().any() else 0.0
    current_gk = float(df["Vol_GarmanKlass_30d"].dropna().iloc[-1]) if df["Vol_GarmanKlass_30d"].notna().any() else 0.0
    max_drawdown = float(df["Drawdown"].min())

    var_metrics = compute_var_and_cvar(log_returns)
    regime = classify_volatility_regime(current_realized, df["Vol_Realized_30d"])

    # Also compute daily-equivalent VaR when running on 1h data (sqrt(24) scaling)
    horizon_scale = np.sqrt(24.0) if str(interval).lower() == "1h" else 1.0

    profile = {
        "interval": interval,
        "window_bars": window,
        "current_realized_annualized": round(current_realized * 100, 2),
        "current_parkinson_annualized": round(current_parkinson * 100, 2),
        "current_garman_klass_annualized": round(current_gk * 100, 2),
        "mean_historical_volatility": round(float(df["Vol_Realized_30d"].mean()) * 100, 2),
        "max_drawdown": round(max_drawdown * 100, 2),
        "volatility_regime": regime,
        "var_metrics": var_metrics,
        "daily_var_95_pct": round(var_metrics["VaR_95_Hist"] * horizon_scale * 100, 2),
        "daily_cvar_95_pct": round(var_metrics["CVaR_95_Hist"] * horizon_scale * 100, 2),
        "dataframe": df,
    }
    return profile
