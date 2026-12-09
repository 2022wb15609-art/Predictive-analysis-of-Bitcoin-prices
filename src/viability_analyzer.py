"""
Cryptocurrency Viability Evaluation & Risk-Gated Backtest Framework
Performs quantitative and econometric viability assessments of cryptocurrencies
in comparison with traditional fiat monetary benchmarks, and empirically
demonstrates the risk-mitigation value of the Composite Viability Index (CVI).

Evaluates monetary & decision-support dimensions:
1. Unit of Account (Price Stability & Volatility vs Fiat baseline)
2. Risk-Adjusted Return (Sharpe, Sortino, Calmar ratios)
3. Downside Protection (Maximum Drawdown & Tail Risk)
4. Rolling CVI & Risk-Gated Strategy Backtest (Quantitative Value-Add Proof)
"""

import numpy as np
import pandas as pd

from scipy import stats as scipy_stats

from src.volatility_engine import (
    get_periods_per_year,
    compute_garman_klass_volatility,
    compute_realized_volatility,
    classify_volatility_regime,
)

RISK_FREE_RATE = 0.035  # 3.5% annualized risk-free benchmark rate


def compute_sharpe_ratio(returns_series, rf=RISK_FREE_RATE, periods_per_year=365):
    """Computes annualized Sharpe Ratio = (E[R] - R_f) / sigma_annual."""
    clean_r = returns_series.dropna()
    if len(clean_r) < 2:
        return 0.0
    step_mean = clean_r.mean()
    step_std = clean_r.std()
    if step_std == 0 or np.isnan(step_std):
        return 0.0

    ann_return = step_mean * periods_per_year
    ann_std = step_std * np.sqrt(periods_per_year)
    return round(float((ann_return - rf) / ann_std), 3)


def compute_sortino_ratio(returns_series, rf=RISK_FREE_RATE, periods_per_year=365):
    """Computes annualized Sortino Ratio penalizing only downside deviation."""
    clean_r = returns_series.dropna()
    downside_r = clean_r[clean_r < 0]
    if len(downside_r) == 0:
        return 0.0

    downside_std = np.sqrt((downside_r ** 2).mean()) * np.sqrt(periods_per_year)
    if downside_std == 0 or np.isnan(downside_std):
        return 0.0

    ann_return = clean_r.mean() * periods_per_year
    return round(float((ann_return - rf) / downside_std), 3)


def compute_calmar_ratio(annualized_return, max_drawdown):
    """Calmar Ratio = Annualized Return / |Max Drawdown|."""
    mdd = abs(max_drawdown)
    if mdd == 0:
        return 0.0
    return round(float(annualized_return / mdd), 3)


def evaluate_fiat_comparison(crypto_volatility_pct):
    """
    Compares cryptocurrency volatility against traditional fiat currency benchmarks.
    EUR/USD and GBP/USD typically exhibit ~8.5% annualized volatility.
    """
    fiat_benchmark_vol = 8.5
    ratio = crypto_volatility_pct / fiat_benchmark_vol
    return {
        "fiat_benchmark_vol_pct": fiat_benchmark_vol,
        "crypto_vol_multiple_vs_fiat": round(ratio, 1),
        "stability_gap": f"{round(ratio, 1)}x more volatile than major fiat currencies",
    }


def compute_composite_viability_index(
    annualized_return, annualized_vol, max_drawdown, sharpe, sortino, weights=None
):
    """
    Computes the Composite Viability Index (CVI) on a 0-100 scale across four orthogonal pillars:
    - Stability Component (default 25 pts): Lower annualized volatility
    - Risk-Adjusted Return Component (default 25 pts): Sharpe & Sortino ratios
    - Downside Protection Component (default 25 pts): Maximum Drawdown control
    - Return Viability Component (default 25 pts): Annualized return performance

    Equal (0.25, 0.25, 0.25, 0.25) orthogonal weighting avoids subjective preference across
    monetary unit-of-account stability, efficiency, tail safety, and return viability.
    """
    if weights is None:
        w_stab, w_risk, w_dd, w_ret = 0.25, 0.25, 0.25, 0.25
    else:
        w_sum = max(1e-9, float(sum(weights)))
        w_stab, w_risk, w_dd, w_ret = [float(w) / w_sum for w in weights]

    vol_clamped = max(20.0, min(120.0, annualized_vol))
    stab_norm = 1.0 - (vol_clamped - 20.0) / 100.0
    stability_score = 100.0 * w_stab * stab_norm

    combined_ratio = max(0.0, min(2.0, (sharpe + sortino) / 2.0))
    risk_norm = combined_ratio / 2.0
    risk_adj_score = 100.0 * w_risk * risk_norm

    dd_abs = abs(max_drawdown)
    dd_clamped = max(10.0, min(80.0, dd_abs))
    dd_norm = 1.0 - (dd_clamped - 10.0) / 70.0
    downside_score = 100.0 * w_dd * dd_norm

    ret_clamped = max(-20.0, min(50.0, annualized_return))
    ret_norm = (ret_clamped + 20.0) / 70.0
    return_score = 100.0 * w_ret * ret_norm

    total_cvi = max(5.0, min(95.0, stability_score + risk_adj_score + downside_score + return_score))

    if total_cvi >= 75:
        grade = "A (High Viability as Alternative Investment)"
        verdict = "Strong store-of-value characteristics with favorable risk-adjusted returns."
    elif total_cvi >= 60:
        grade = "B (Moderate Viability as Diversification Asset)"
        verdict = "Viable as speculative/alternative asset; volatility impedes daily currency adoption."
    elif total_cvi >= 40:
        grade = "C (Marginal Viability - High Volatility Caution)"
        verdict = "Elevated drawdowns and volatility limit usefulness; apply risk-gated sizing."
    else:
        grade = "D (Low Viability - Extreme Speculative Risk)"
        verdict = "Excessive volatility and downside risk; defensive capital preservation advised."

    return {
        "cvi_score": round(total_cvi, 1),
        "grade": grade,
        "verdict": verdict,
        "weights": (round(w_stab, 2), round(w_risk, 2), round(w_dd, 2), round(w_ret, 2)),
        "breakdown": {
            "stability_score": round(stability_score, 1),
            "risk_adjusted_score": round(risk_adj_score, 1),
            "downside_score": round(downside_score, 1),
            "return_score": round(return_score, 1),
        },
    }


def analyze_asset_viability(df, interval="1d"):
    """Generates a complete viability profile for a given asset DataFrame."""
    df = df.copy()
    periods_per_year = get_periods_per_year(interval)
    log_returns = np.log(df["Close"] / df["Close"].shift(1)).dropna()

    ann_return = float(log_returns.mean() * periods_per_year * 100)
    ann_vol = float(log_returns.std() * np.sqrt(periods_per_year) * 100)

    running_max = df["Close"].cummax()
    max_dd = float(((df["Close"] - running_max) / running_max).min() * 100)

    sharpe = compute_sharpe_ratio(log_returns, periods_per_year=periods_per_year)
    sortino = compute_sortino_ratio(log_returns, periods_per_year=periods_per_year)
    calmar = compute_calmar_ratio(ann_return, max_dd)

    fiat_comp = evaluate_fiat_comparison(ann_vol)
    cvi = compute_composite_viability_index(ann_return, ann_vol, max_dd, sharpe, sortino)

    return {
        "interval": interval,
        "annualized_return_pct": round(ann_return, 2),
        "annualized_volatility_pct": round(ann_vol, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "fiat_comparison": fiat_comp,
        "viability_index": cvi,
    }


def compute_rolling_cvi(df, interval="1h", window=None, step=None):
    """
    Computes strictly causal rolling Composite Viability Index (CVI) over time
    using fast NumPy window slicing.
    """
    periods_per_year = get_periods_per_year(interval)
    if window is None:
        window = 168 if str(interval).lower() == "1h" else 60
    if step is None:
        step = 4 if str(interval).lower() == "1h" else 1

    closes = df["Close"].to_numpy(dtype=float)
    dates_arr = df["Date"].to_numpy()
    log_ret = np.empty(len(closes), dtype=float)
    log_ret[0] = np.nan
    log_ret[1:] = np.log(closes[1:] / (closes[:-1] + 1e-9))

    sqrt_ppy = np.sqrt(periods_per_year)
    dates = []
    cvi_scores = []
    vol_series = []

    for i in range(window, len(closes), step):
        win_ret = log_ret[i - window + 1 : i + 1]
        win_ret = win_ret[~np.isnan(win_ret)]
        if len(win_ret) < 10:
            continue

        mean_r = float(np.mean(win_ret))
        std_r = float(np.std(win_ret, ddof=1))
        ann_ret = mean_r * periods_per_year * 100.0
        ann_vol = std_r * sqrt_ppy * 100.0

        win_close = closes[i - window + 1 : i + 1]
        rmax = np.maximum.accumulate(win_close)
        mdd = float(np.min((win_close - rmax) / (rmax + 1e-9)) * 100.0)

        sharpe = ((mean_r * periods_per_year) - RISK_FREE_RATE) / (std_r * sqrt_ppy) if std_r > 0 else 0.0
        down = win_ret[win_ret < 0]
        down_std = float(np.sqrt(np.mean(down ** 2)) * sqrt_ppy) if len(down) > 0 else 0.0
        sortino = ((mean_r * periods_per_year) - RISK_FREE_RATE) / down_std if down_std > 0 else 0.0

        cvi = compute_composite_viability_index(ann_ret, ann_vol, mdd, sharpe, sortino)
        dates.append(dates_arr[i])
        cvi_scores.append(cvi["cvi_score"])
        vol_series.append(round(ann_vol, 2))

    return pd.DataFrame({"Date": dates, "Rolling_CVI": cvi_scores, "Rolling_Ann_Vol_Pct": vol_series})


def _strategy_metrics(bar_returns, periods_per_year, weights_arr=None, fee_bps=10.0, slippage_bps=5.0):
    """
    Computes risk-adjusted portfolio metrics for a strategy return series,
    incorporating realistic transaction fees and slippage on portfolio turnover.
    """
    raw_r = np.asarray(bar_returns, dtype=float)
    if weights_arr is not None:
        w = np.asarray(weights_arr, dtype=float)
        prev_w = np.concatenate(([0.0], w[:-1]))
        turnover = np.abs(w - prev_w)
        cost_rate = (float(fee_bps) + float(slippage_bps)) / 10000.0
        costs = turnover * cost_rate
        gross_r = w * raw_r
        net_r = gross_r - costs
        avg_turnover_pct = float(np.mean(turnover) * 100.0)
        total_cost_pct = float(np.sum(costs) * 100.0)
        gross_cum_ret = float(((1.0 + pd.Series(gross_r)).cumprod().iloc[-1] - 1.0) * 100.0)
    else:
        net_r = raw_r
        gross_r = raw_r
        avg_turnover_pct = 0.0
        total_cost_pct = 0.0
        gross_cum_ret = float(((1.0 + pd.Series(gross_r)).cumprod().iloc[-1] - 1.0) * 100.0)

    r = pd.Series(net_r).dropna()
    if len(r) < 2:
        return {}
    equity = (1.0 + r).cumprod()
    cum_ret = (equity.iloc[-1] - 1.0) * 100.0
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max
    max_dd = float(dd.min() * 100.0)
    ann_vol = float(r.std() * np.sqrt(periods_per_year) * 100.0)
    sharpe = compute_sharpe_ratio(r, periods_per_year=periods_per_year)
    sortino = compute_sortino_ratio(r, periods_per_year=periods_per_year)
    ann_ret = float(r.mean() * periods_per_year * 100.0)
    calmar = compute_calmar_ratio(ann_ret, max_dd)
    var_95 = float(-np.percentile(r, 5) * 100.0) if len(r) > 5 else 0.0

    return {
        "Cumulative_Return_Pct": round(float(cum_ret), 2),
        "Gross_Return_Pct": round(gross_cum_ret, 2),
        "Transaction_Cost_Pct": round(total_cost_pct, 2),
        "Avg_Turnover_Pct": round(avg_turnover_pct, 2),
        "Annualized_Vol_Pct": round(ann_vol, 2),
        "Max_Drawdown_Pct": round(max_dd, 2),
        "Sharpe_Ratio": sharpe,
        "Sortino_Ratio": sortino,
        "Calmar_Ratio": calmar,
        "Bar_VaR_95_Pct": round(var_95, 3),
        "equity_curve": equity.values,
        "net_returns": r.values,
    }


def run_cvi_risk_gated_backtest(raw_df, test_results_df, interval="1h", fee_bps=10.0, slippage_bps=5.0, cvi_weights=None):
    """
    Empirical Proof of Value Addition (Cost-Adjusted & Multi-Benchmark):
    Compares 5 decision regimes on the EXACT same out-of-sample test window after transaction fees & slippage:
      1. Buy & Hold Benchmark (100% passive exposure)
      2. EMA/SMA Crossover Trend Baseline (Long 1.0 when EMA9 > SMA20, else 0.0)
      3. Forecast-Only Baseline (existing ML predictors: long=1 when pred_return > 0, else 0)
      4. Vol-Target-Only ML (ML signal gated only by Garman-Klass regime, without CVI)
      5. Proposed CVI + Volatility-Gated Strategy (causal GK volatility regime & rolling CVI score)
    """
    periods_per_year = get_periods_per_year(interval)
    vol_win = 48 if str(interval).lower() == "1h" else 20
    cvi_win = 120 if str(interval).lower() == "1h" else 45

    df = raw_df.copy().reset_index(drop=True)
    df["GK_Vol"] = compute_garman_klass_volatility(
        df["Open"], df["High"], df["Low"], df["Close"], window=vol_win, periods_per_year=periods_per_year
    )
    df["Realized_Vol"] = compute_realized_volatility(df["Close"], window=vol_win, periods_per_year=periods_per_year)
    df["LogRet"] = np.log(df["Close"] / df["Close"].shift(1))
    df["EMA_9_BT"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["SMA_20_BT"] = df["Close"].rolling(20).mean()

    merged = pd.merge(
        test_results_df,
        df[["Date", "GK_Vol", "Realized_Vol", "EMA_9_BT", "SMA_20_BT"]],
        on="Date",
        how="left",
    ).reset_index(drop=True)

    actual_ret = ((merged["Target_Next_Close"] - merged["Close"]) / (merged["Close"] + 1e-9)).to_numpy(dtype=float)
    pred_ret = ((merged["Predicted"] - merged["Close"]) / (merged["Close"] + 1e-9)).to_numpy(dtype=float)

    bh_weights = np.ones(len(merged), dtype=float)
    sma_weights = np.where(merged["EMA_9_BT"] > merged["SMA_20_BT"], 1.0, 0.0)
    forecast_weights = np.where(pred_ret > 0, 1.0, 0.0)

    date_to_idx = {d: idx for idx, d in enumerate(df["Date"])}
    vol_target_weights = []
    gated_weights = []
    cvi_trace = []
    regime_trace = []

    for i, row in merged.iterrows():
        dt = row["Date"]
        idx = date_to_idx.get(dt, None)
        if idx is None or idx < cvi_win:
            w_vol = 0.5
            w_risk = 0.5
            cvi_val = 50.0
            reg = "Moderate Volatility Regime"
        else:
            hist_slice = df.iloc[max(0, idx - cvi_win) : idx + 1]
            win_r = hist_slice["LogRet"].dropna()
            ann_r = float(win_r.mean() * periods_per_year * 100) if len(win_r) > 2 else 0.0
            ann_v = float(win_r.std() * np.sqrt(periods_per_year) * 100) if len(win_r) > 2 else 60.0
            rmax = hist_slice["Close"].cummax()
            mdd = float(((hist_slice["Close"] - rmax) / rmax).min() * 100)
            sh = compute_sharpe_ratio(win_r, periods_per_year=periods_per_year)
            so = compute_sortino_ratio(win_r, periods_per_year=periods_per_year)
            cvi_val = compute_composite_viability_index(
                ann_r, ann_v, mdd, sh, so, weights=cvi_weights
            )["cvi_score"]

            cur_vol = float(df["GK_Vol"].iloc[idx]) if pd.notna(df["GK_Vol"].iloc[idx]) else float(df["Realized_Vol"].iloc[idx] or 0.5)
            hist_vol = df["GK_Vol"].iloc[: idx + 1].dropna()
            reg = classify_volatility_regime(cur_vol, hist_vol)

            # Simple Vol-Only ablation baseline (ignores CVI)
            if "Extreme" in reg:
                w_vol = 0.35
            elif "Elevated" in reg:
                w_vol = 0.65
            else:
                w_vol = 1.00

            # Full CVI + Volatility regime gating rule
            if "Extreme" in reg or cvi_val < 38.0:
                w_risk = 0.20
            elif "Elevated" in reg or cvi_val < 52.0:
                w_risk = 0.60
            else:
                w_risk = 1.00

        dir_sig = 1.0 if pred_ret[i] > 0 else 0.0
        vol_target_weights.append(dir_sig * w_vol)
        gated_weights.append(dir_sig * w_risk)
        cvi_trace.append(cvi_val)
        regime_trace.append(reg)

    vol_target_weights = np.array(vol_target_weights, dtype=float)
    gated_weights = np.array(gated_weights, dtype=float)

    bh_metrics = _strategy_metrics(actual_ret, periods_per_year, weights_arr=bh_weights, fee_bps=fee_bps, slippage_bps=slippage_bps)
    sma_metrics = _strategy_metrics(actual_ret, periods_per_year, weights_arr=sma_weights, fee_bps=fee_bps, slippage_bps=slippage_bps)
    fo_metrics = _strategy_metrics(actual_ret, periods_per_year, weights_arr=forecast_weights, fee_bps=fee_bps, slippage_bps=slippage_bps)
    vt_metrics = _strategy_metrics(actual_ret, periods_per_year, weights_arr=vol_target_weights, fee_bps=fee_bps, slippage_bps=slippage_bps)
    cvi_metrics = _strategy_metrics(actual_ret, periods_per_year, weights_arr=gated_weights, fee_bps=fee_bps, slippage_bps=slippage_bps)

    # Statistical Significance Tests (Variance Reduction & Paired Performance)
    sig_tests = {}
    try:
        r_cvi = cvi_metrics["net_returns"]
        r_fo = fo_metrics["net_returns"]
        r_bh = bh_metrics["net_returns"]

        if np.std(r_cvi) > 0 and np.std(r_fo) > 0:
            lev_fo_stat, lev_fo_p = scipy_stats.levene(r_cvi, r_fo)
        else:
            lev_fo_stat, lev_fo_p = 0.0, 1.0
        if np.std(r_cvi) > 0 and np.std(r_bh) > 0:
            lev_bh_stat, lev_bh_p = scipy_stats.levene(r_cvi, r_bh)
        else:
            lev_bh_stat, lev_bh_p = 0.0, 1.0
        t_bh_stat, t_bh_p = scipy_stats.ttest_rel(r_cvi, r_bh)

        # Stationary block/IID bootstrap on Sharpe difference (CVI - BuyHold)
        rng = np.random.default_rng(42)
        n_bars = len(r_cvi)
        sh_diffs = []
        sqrt_ppy = np.sqrt(periods_per_year)
        for _ in range(400):
            idx_b = rng.integers(0, n_bars, size=n_bars)
            rb_c = r_cvi[idx_b]
            rb_b = r_bh[idx_b]
            sc = (rb_c.mean() * periods_per_year - RISK_FREE_RATE) / (rb_c.std() * sqrt_ppy + 1e-9)
            sb = (rb_b.mean() * periods_per_year - RISK_FREE_RATE) / (rb_b.std() * sqrt_ppy + 1e-9)
            sh_diffs.append(sc - sb)
        ci_lo, ci_hi = np.percentile(sh_diffs, [2.5, 97.5])

        sig_tests = {
            "levene_vs_fo_stat": round(float(lev_fo_stat), 3),
            "levene_vs_fo_p": round(float(lev_fo_p), 6),
            "levene_vs_bh_stat": round(float(lev_bh_stat), 3),
            "levene_vs_bh_p": round(float(lev_bh_p), 6),
            "paired_t_vs_bh_stat": round(float(t_bh_stat), 3),
            "paired_t_vs_bh_p": round(float(t_bh_p), 6),
            "sharpe_diff_ci95_low": round(float(ci_lo), 2),
            "sharpe_diff_ci95_high": round(float(ci_hi), 2),
        }
    except Exception:
        sig_tests = {}

    return {
        "dates": merged["Date"].values,
        "cvi_trace": cvi_trace,
        "regime_trace": regime_trace,
        "gated_weights": gated_weights,
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "Buy_and_Hold": bh_metrics,
        "SMA_Crossover": sma_metrics,
        "Forecast_Only": fo_metrics,
        "Vol_Target_ML": vt_metrics,
        "CVI_Risk_Gated": cvi_metrics,
        "significance": sig_tests,
    }


def run_cvi_sensitivity_analysis(raw_df, test_results_df, interval="1h", fee_bps=10.0, slippage_bps=5.0):
    """
    Tests robustness of CVI grading and risk-gated backtest performance across
    5 distinct pillar weight configurations to justify the equal (25/25/25/25) design.
    """
    periods_per_year = get_periods_per_year(interval)
    log_returns = np.log(raw_df["Close"] / raw_df["Close"].shift(1)).dropna()
    ann_return = float(log_returns.mean() * periods_per_year * 100)
    ann_vol = float(log_returns.std() * np.sqrt(periods_per_year) * 100)
    running_max = raw_df["Close"].cummax()
    max_dd = float(((raw_df["Close"] - running_max) / running_max).min() * 100)
    sharpe = compute_sharpe_ratio(log_returns, periods_per_year=periods_per_year)
    sortino = compute_sortino_ratio(log_returns, periods_per_year=periods_per_year)

    schemes = [
        ("Equal Orthogonal (25/25/25/25) [Baseline]", (0.25, 0.25, 0.25, 0.25)),
        ("Stability-Focused (40/20/25/15)", (0.40, 0.20, 0.25, 0.15)),
        ("Downside-Safety Focused (20/20/40/20)", (0.20, 0.20, 0.40, 0.20)),
        ("Sharpe/Sortino-Focused (20/40/20/20)", (0.20, 0.40, 0.20, 0.20)),
        ("Return-Focused (15/20/20/45)", (0.15, 0.20, 0.20, 0.45)),
    ]

    rows = []
    for label, w_tuple in schemes:
        cvi_res = compute_composite_viability_index(ann_return, ann_vol, max_dd, sharpe, sortino, weights=w_tuple)
        bt_res = run_cvi_risk_gated_backtest(
            raw_df, test_results_df, interval=interval, fee_bps=fee_bps, slippage_bps=slippage_bps, cvi_weights=w_tuple
        )
        cvi_m = bt_res["CVI_Risk_Gated"]
        fo_m = bt_res["Forecast_Only"]
        vol_red = ((fo_m["Annualized_Vol_Pct"] - cvi_m["Annualized_Vol_Pct"]) / max(1e-6, fo_m["Annualized_Vol_Pct"])) * 100.0
        rows.append({
            "Weight Scheme (Stab/Risk/DD/Ret)": label,
            "Current CVI": cvi_res["cvi_score"],
            "Grade": cvi_res["grade"].split(" ")[0],
            "Net Return (%)": cvi_m["Cumulative_Return_Pct"],
            "Ann. Vol (%)": cvi_m["Annualized_Vol_Pct"],
            "Max Drawdown (%)": cvi_m["Max_Drawdown_Pct"],
            "Sharpe": cvi_m["Sharpe_Ratio"],
            "Calmar": cvi_m["Calmar_Ratio"],
            "Vol Suppression vs FO (%)": round(vol_red, 1),
        })
    return pd.DataFrame(rows)
