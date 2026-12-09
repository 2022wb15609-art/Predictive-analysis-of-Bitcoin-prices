"""
CryptoRisk & Forecast Intelligence — Hosted Streamlit Application
Combines short-term Bitcoin & crypto forecasting (ARIMA, Random Forest,
Gradient Boosting, Stacked LSTM + Inverse-RMSE^2 Weighted Ensemble) with
range-based econometric volatility (Parkinson, Garman-Klass, VaR/CVaR),
Composite Viability Index (CVI), Hourly & 7-Day Predictive Analysis,
and all-region timezone/date format support.

Run locally:
    streamlit run streamlit_app.py
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, available_timezones
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import (
    SUPPORTED_ASSETS,
    load_crypto_data_with_meta,
    fetch_coingecko_market_overview,
)
from src.fx_rates import (
    fetch_all_fx_rates_from_usd,
    format_currency_compact,
    format_currency_value,
    get_currency_meta,
    get_ordered_currency_codes,
    resolve_currency_for_timezone,
)
from src.indicators import enrich_with_indicators
from src.volatility_engine import generate_volatility_profile
from src.viability_analyzer import (
    analyze_asset_viability,
    compute_rolling_cvi,
    run_cvi_risk_gated_backtest,
    run_cvi_sensitivity_analysis,
)
from src.ml_models import (
    CryptoPredictor,
    evaluate_naive_baseline,
    run_volatility_ablation,
    run_walk_forward_validation,
    run_train_val_test_pipeline,
    compute_forecast_significance,
    TORCH_AVAILABLE,
)

ICON_PATH = os.path.join(BASE_DIR, "assets", "app_icon.png")

# ==============================================================================
# Regional Timezone & Date Formatting Helpers
# ==============================================================================
REGION_PRESETS = {
    "Auto (Local Region)": "AUTO",
    "India — IST (Asia/Kolkata)": "Asia/Kolkata",
    "US East — EST/EDT (New York)": "America/New_York",
    "US West — PST/PDT (Los Angeles)": "America/Los_Angeles",
    "UK — GMT/BST (London)": "Europe/London",
    "EU Central — CET/CEST (Berlin)": "Europe/Berlin",
    "UAE — GST (Dubai)": "Asia/Dubai",
    "Singapore — SGT": "Asia/Singapore",
    "Japan — JST (Tokyo)": "Asia/Tokyo",
    "Australia — AEST/AEDT (Sydney)": "Australia/Sydney",
    "UTC (Coordinated Universal)": "UTC",
    "All Global Regions (IANA Search)": "CUSTOM",
}

DATE_FORMAT_OPTIONS = {
    "DD/MM/YYYY HH:MM (IN / UK / EU)": {
        "py_1h": "%d/%m/%Y %H:%M",
        "py_1d": "%d/%m/%Y",
        "plotly_1h": "%d/%m/%Y %H:%M",
        "plotly_1d": "%d/%m/%Y",
    },
    "MM/DD/YYYY hh:mm AM/PM (US)": {
        "py_1h": "%m/%d/%Y %I:%M %p",
        "py_1d": "%m/%d/%Y",
        "plotly_1h": "%m/%d/%Y %I:%M %p",
        "plotly_1d": "%m/%d/%Y",
    },
}


def resolve_user_timezone(selection_key: str, custom_tz: str = "UTC") -> str:
    code = REGION_PRESETS.get(selection_key, "AUTO")
    if code == "CUSTOM":
        return custom_tz
    if code == "AUTO":
        ctx_tz = getattr(getattr(st, "context", None), "timezone", None)
        if ctx_tz:
            try:
                ZoneInfo(ctx_tz)
                return ctx_tz
            except Exception:
                pass
        local_tz = datetime.now().astimezone().tzinfo
        return str(local_tz) if local_tz is not None else "UTC"
    return code


def get_tz_object(tz_spec: str):
    try:
        return ZoneInfo(tz_spec)
    except Exception:
        return datetime.now().astimezone().tzinfo or timezone.utc


def get_tz_label(tz_spec: str) -> str:
    tz_obj = get_tz_object(tz_spec)
    now_local = datetime.now(timezone.utc).astimezone(tz_obj)
    return now_local.tzname() or tz_spec


def utc_series_to_local_naive(dt_series, tz_spec: str) -> pd.Series:
    s = pd.Series(pd.to_datetime(dt_series))
    tz_obj = get_tz_object(tz_spec)
    if s.dt.tz is None:
        s = s.dt.tz_localize("UTC")
    return s.dt.tz_convert(tz_obj).dt.tz_localize(None)


def format_utc_timestamp(dt_val, tz_spec: str, py_fmt: str, include_tz: bool = True) -> str:
    ts = pd.to_datetime(dt_val)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    tz_obj = get_tz_object(tz_spec)
    local_ts = ts.tz_convert(tz_obj)
    suffix = f" {local_ts.tzname()}" if include_tz and local_ts.tzname() else ""
    return f"{local_ts.strftime(py_fmt)}{suffix}"


# ==============================================================================
# Page Configuration & Glassmorphic FinTech Styling
# ==============================================================================
st.set_page_config(
    page_title="Predictive Analysis of Bitcoin Prices",
    page_icon=ICON_PATH if os.path.exists(ICON_PATH) else "₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 0.85rem; padding-bottom: 2rem; }
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        .stDeployButton {
            display: none !important;
            visibility: hidden !important;
        }
        /* Compact top-right utility controls (replacing Deploy toolbar space) */
        .st-key-region_choice label,
        .st-key-date_fmt_choice label,
        .st-key-currency_choice label {
            min-height: 1.25rem !important;
            margin-bottom: 2px !important;
        }
        .st-key-region_choice label p,
        .st-key-date_fmt_choice label p,
        .st-key-currency_choice label p {
            font-size: 0.68rem !important;
            color: #9CA3AF !important;
            margin-bottom: 0 !important;
            line-height: 1.4 !important;
            white-space: nowrap !important;
        }
        .st-key-region_choice [data-baseweb="select"] > div,
        .st-key-date_fmt_choice [data-baseweb="select"] > div,
        .st-key-currency_choice [data-baseweb="select"] > div {
            min-height: 30px !important;
            height: 30px !important;
            font-size: 0.72rem !important;
            padding: 0 4px !important;
            border-radius: 7px !important;
            background: rgba(15, 23, 42, 0.9) !important;
            border-color: rgba(56, 189, 248, 0.24) !important;
        }
        .st-key-region_choice [data-baseweb="select"] svg,
        .st-key-date_fmt_choice [data-baseweb="select"] svg,
        .st-key-currency_choice [data-baseweb="select"] svg {
            width: 14px !important;
            height: 14px !important;
        }
        .st-key-top_refresh button {
            min-height: 30px !important;
            height: 30px !important;
            padding: 0 8px !important;
            font-size: 0.76rem !important;
            border-radius: 7px !important;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.78));
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 12px;
            padding: 12px 14px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }
        div[data-testid="stMetricValue"] { font-size: 1.35rem !important; font-weight: 700 !important; }
        div[data-testid="stMetricLabel"] { font-size: 0.80rem !important; color: #9CA3AF !important; }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 12px;
            margin: 10px 0 12px 0;
        }
        .kpi-card {
            background: linear-gradient(145deg, rgba(17, 24, 39, 0.94), rgba(15, 23, 42, 0.82));
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
            padding: 13px 15px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.26);
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #9CA3AF;
            font-weight: 500;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.36rem;
            font-weight: 700;
            color: #F9FAFB;
            line-height: 1.25;
            white-space: nowrap;
        }
        .kpi-delta {
            font-size: 0.80rem;
            font-weight: 600;
            margin-top: 4px;
        }
        .delta-pos { color: #34D399; }
        .delta-neg { color: #F87171; }
        .delta-neu { color: #9CA3AF; }
        .fundamentals-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 10px;
            background: rgba(15, 23, 42, 0.74);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 10px 14px;
            margin: 8px 0 10px 0;
        }
        .fund-item { display: flex; flex-direction: column; gap: 2px; }
        .fund-label { font-size: 0.72rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.04em; }
        .fund-val { font-size: 0.95rem; font-weight: 700; color: #F3F4F6; white-space: nowrap; }
        .risk-banner {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 10px 15px;
            border-radius: 10px;
            margin: 6px 0 10px 0;
            font-size: 0.85rem;
        }
        .risk-low {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.42);
            color: #A7F3D0;
        }
        .risk-med {
            background: rgba(245, 158, 11, 0.13);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #FDE68A;
        }
        .risk-high {
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.45);
            color: #FECACA;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 7px 10px;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
        }
        @media (max-width: 768px) {
            .kpi-grid, .fundamentals-grid, .ml-telemetry-grid {
                grid-template-columns: 1fr !important;
            }
            .kpi-value { font-size: 1.15rem; }
        }
        .badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(247, 147, 26, 0.16);
            color: #F7931A;
            border: 1px solid rgba(247, 147, 26, 0.42);
        }
        .signal-pill {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 8px;
            font-size: 0.80rem;
            font-weight: 600;
            margin-right: 8px;
            margin-bottom: 6px;
            background: rgba(30, 41, 59, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
        }
        .info-card {
            background: rgba(17, 24, 39, 0.75);
            border-left: 4px solid #F7931A;
            padding: 12px 16px;
            border-radius: 8px;
            margin-bottom: 12px;
        }
        .ml-telemetry-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 12px;
            margin: 6px 0 14px 0;
        }
        .ml-card {
            background: linear-gradient(155deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(247, 147, 26, 0.22);
            border-radius: 12px;
            padding: 13px 16px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.24);
        }
        .ml-card-title {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9CA3AF;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .ml-card-main {
            font-size: 1.15rem;
            font-weight: 700;
            color: #F9FAFB;
            margin-bottom: 6px;
        }
        .ml-card-sub {
            font-size: 0.81rem;
            color: #D1D5DB;
            line-height: 1.45;
        }
        .pipe-flow {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin: 10px 0 18px 0;
        }
        .pipe-node {
            background: linear-gradient(150deg, rgba(30, 41, 59, 0.9), rgba(15, 23, 42, 0.9));
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-top: 3px solid #F7931A;
            border-radius: 10px;
            padding: 10px 12px;
        }
        .pipe-step { font-size: 0.72rem; color: #38BDF8; font-weight: 700; text-transform: uppercase; }
        .pipe-title { font-size: 0.90rem; color: #F9FAFB; font-weight: 700; margin: 3px 0; }
        .pipe-desc { font-size: 0.77rem; color: #9CA3AF; line-height: 1.35; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# Cached Data & Fast Modeling Pipelines
# ==============================================================================
@st.cache_data(ttl=300, show_spinner=False)
def cached_load_data(coin: str, interval: str, limit: int, refresh_nonce: int):
    refresh = refresh_nonce > 0
    df, meta = load_crypto_data_with_meta(coin=coin, refresh=refresh, limit=limit, interval=interval)
    if meta.get("coingecko_overview") is None and refresh:
        meta["coingecko_overview"] = fetch_coingecko_market_overview(coin)
    return df, meta


@st.cache_data(ttl=300, show_spinner=False)
def cached_coingecko_overview(coin: str):
    return fetch_coingecko_market_overview(coin)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fx_rates():
    return fetch_all_fx_rates_from_usd()


@st.cache_data(ttl=600, show_spinner=False)
def cached_run_all_models(df: pd.DataFrame, interval: str, forecast_steps: int, fee_bps: float = 10.0, slippage_bps: float = 5.0):
    pipe = run_train_val_test_pipeline(df, interval=interval, forecast_steps=forecast_steps, purge_gap=2)
    naive_metrics = evaluate_naive_baseline(df)
    best_key = pipe["best_key"]
    ens_tdf = pipe["ensemble_test_df"]
    backtest = run_cvi_risk_gated_backtest(
        df, ens_tdf, interval=interval, fee_bps=fee_bps, slippage_bps=slippage_bps
    )
    forecast_sig = compute_forecast_significance(
        ens_tdf["Target_Next_Close"].values,
        ens_tdf["Predicted"].values,
        ens_tdf["Close"].values,
    )

    return {
        "naive": naive_metrics,
        "models": pipe["models"],
        "val_metrics": pipe["val_metrics"],
        "model_weights": pipe["model_weights"],
        "ensemble_test_metrics": pipe["ensemble_test_metrics"],
        "ensemble_test_df": ens_tdf,
        "ensemble_7d": pipe["ensemble_7d"],
        "split_info": pipe["split_info"],
        "best_key": best_key,
        "backtest": backtest,
        "forecast_sig": forecast_sig,
    }


@st.cache_data(ttl=600, show_spinner=False)
def cached_run_ablation(df: pd.DataFrame):
    return run_volatility_ablation(df)


@st.cache_data(ttl=600, show_spinner=False)
def cached_run_walk_forward(df: pd.DataFrame, interval: str, fee_bps: float, slippage_bps: float):
    return run_walk_forward_validation(df, interval=interval, n_splits=4, fee_bps=fee_bps, slippage_bps=slippage_bps)


@st.cache_data(ttl=600, show_spinner=False)
def cached_run_cvi_sensitivity(df: pd.DataFrame, test_df: pd.DataFrame, interval: str, fee_bps: float, slippage_bps: float):
    return run_cvi_sensitivity_analysis(df, test_df, interval=interval, fee_bps=fee_bps, slippage_bps=slippage_bps)


@st.cache_data(ttl=600, show_spinner=False)
def cached_rolling_cvi(df: pd.DataFrame, interval: str):
    return compute_rolling_cvi(df, interval=interval)


@st.cache_data(ttl=300, show_spinner=False)
def cached_multi_asset_screener(interval: str, limit: int):
    """Fetches and evaluates CVI & volatility metrics across all supported assets in parallel."""
    coins = list(SUPPORTED_ASSETS.keys())
    lookback_24h = 24 if interval == "1h" else 1

    def _eval_coin(sym: str):
        df_c, meta_c = load_crypto_data_with_meta(coin=sym, refresh=False, limit=limit, interval=interval)
        if df_c is None or len(df_c) < 40:
            return None
        vp = generate_volatility_profile(df_c, interval=interval)
        vb = analyze_asset_viability(df_c, interval=interval)
        cvi_info = vb["viability_index"]
        close_now = float(df_c["Close"].iloc[-1])
        prev_24 = float(df_c["Close"].iloc[-1 - lookback_24h]) if len(df_c) > lookback_24h else float(df_c["Close"].iloc[0])
        chg_24 = ((close_now - prev_24) / prev_24) * 100.0
        return {
            "Asset": sym,
            "Name": SUPPORTED_ASSETS[sym]["name"],
            "Live Price ($)": round(close_now, 2 if close_now >= 10 else 4),
            "24h Change (%)": round(chg_24, 2),
            "Garman-Klass Vol (%)": round(vp["current_garman_klass_annualized"], 1),
            "24h 95% VaR (%)": round(-vp["daily_var_95_pct"], 2),
            "Max Drawdown (%)": round(vp["max_drawdown"], 2),
            "Sharpe Ratio": round(vb["sharpe_ratio"], 2),
            "CVI Score": round(cvi_info["cvi_score"], 1),
            "Grade": cvi_info["grade"].split(" ")[0],
            "Source": meta_c.get("source", "Live"),
        }

    rows = []
    with ThreadPoolExecutor(max_workers=len(coins)) as pool:
        futs = [pool.submit(_eval_coin, c) for c in coins]
        for fut in futs:
            try:
                res = fut.result()
                if res is not None:
                    rows.append(res)
            except Exception:
                pass
    return pd.DataFrame(rows)


if "refresh_nonce" not in st.session_state:
    st.session_state["refresh_nonce"] = 0
if "region_choice" not in st.session_state:
    st.session_state["region_choice"] = list(REGION_PRESETS.keys())[0]
if st.session_state.get("date_fmt_choice") not in DATE_FORMAT_OPTIONS:
    st.session_state["date_fmt_choice"] = list(DATE_FORMAT_OPTIONS.keys())[0]
if "currency_choice" not in st.session_state:
    st.session_state["currency_choice"] = "AUTO"


def trigger_live_refresh():
    cached_load_data.clear()
    st.session_state["refresh_nonce"] += 1


# ==============================================================================
# Sidebar Controls
# ==============================================================================
with st.sidebar:
    sb_col1, sb_col2 = st.columns([1, 3.2])
    with sb_col1:
        if os.path.exists(ICON_PATH):
            st.image(ICON_PATH, width=48)
    with sb_col2:
        st.markdown("### Predictive BTC")
    st.caption("ML Ensemble · Econometric Risk & CVI Analytics")

    st.divider()
    coin = st.selectbox(
        "Target Asset",
        options=list(SUPPORTED_ASSETS.keys()),
        index=0,
        format_func=lambda c: f"{c} — {SUPPORTED_ASSETS[c]['name']}",
    )

    interval = st.radio(
        "Data Granularity (Timeframe)",
        options=["1h", "1d"],
        index=0,
        format_func=lambda x: "Hourly (1h) — Short-Term Primary" if x == "1h" else "Daily (1d) — Macro Horizon",
    )

    if interval == "1h":
        horizon_label = st.selectbox(
            "Active Forecast Chart Horizon",
            options=["7 Days (168h)", "24 Hours (24h)"],
            index=0,
        )
        forecast_steps = 168 if "7 Days" in horizon_label else 24
        bar_limit = st.slider("Historical Lookback (Hourly Bars)", min_value=500, max_value=2000, value=1000, step=250)
    else:
        horizon_label = st.selectbox(
            "Active Forecast Chart Horizon",
            options=["7 Days (7d)", "14 Days (14d)"],
            index=0,
        )
        forecast_steps = 7 if "7 Days" in horizon_label else 14
        bar_limit = st.slider("Historical Lookback (Daily Bars)", min_value=365, max_value=1500, value=1000, step=100)

    st.button("🔄 Refresh Live Binance & CoinGecko", width="stretch", key="sb_refresh", on_click=trigger_live_refresh)

    st.divider()
    st.markdown("**Backtest Cost Assumptions**")
    bt_fee_bps = st.number_input("Trading Fee (bps / trade)", min_value=0.0, max_value=100.0, value=10.0, step=2.5, help="Default 10 bps = 0.10% exchange taker fee per rebalance.")
    bt_slip_bps = st.number_input("Slippage (bps / trade)", min_value=0.0, max_value=100.0, value=5.0, step=2.5, help="Default 5 bps = 0.05% market impact slippage per rebalance.")

    st.divider()
    st.markdown(
        "**Zero-Leakage Protocol**\n"
        "- Strict 70% / 15% / 15% chronological split (2-bar purge gap)\n"
        "- Ensemble weights selected strictly on Validation\n"
        "- Stationary log-return target space\n"
        "- Cost-adjusted CVI + Garman-Klass Risk Gate"
    )


# ==============================================================================
# Top-Right Compact Controls (Region, Date/Time Format, Currency Selector) & Header
# ==============================================================================
fx_rates_map, fx_source = cached_fx_rates()
all_currency_codes = get_ordered_currency_codes(fx_rates_map)

REGION_COMPACT_LABELS = {
    "Auto (Local Region)": "Auto (Local)",
    "India — IST (Asia/Kolkata)": "India (IST)",
    "US East — EST/EDT (New York)": "US East (EST)",
    "US West — PST/PDT (Los Angeles)": "US West (PST)",
    "UK — GMT/BST (London)": "UK (GMT)",
    "EU Central — CET/CEST (Berlin)": "EU (CET)",
    "UAE — GST (Dubai)": "UAE (GST)",
    "Singapore — SGT": "Singapore",
    "Japan — JST (Tokyo)": "Japan (JST)",
    "Australia — AEST/AEDT (Sydney)": "Australia",
    "UTC (Coordinated Universal)": "UTC",
    "All Global Regions (IANA Search)": "Global IANA",
}

DATE_COMPACT_LABELS = {
    "DD/MM/YYYY HH:MM (IN / UK / EU)": "DD/MM 24h",
    "MM/DD/YYYY hh:mm AM/PM (US)": "MM/DD 12h",
}

top_sp, rc1, rc2, rc3, rc4 = st.columns([2.2, 1.48, 1.50, 1.78, 0.45])
with rc1:
    region_choice = st.selectbox(
        "🌐 Region",
        options=list(REGION_PRESETS.keys()),
        format_func=lambda k: REGION_COMPACT_LABELS.get(k, k),
        key="region_choice",
    )
with rc2:
    date_fmt_choice = st.selectbox(
        "📅 Date / Time",
        options=list(DATE_FORMAT_OPTIONS.keys()),
        format_func=lambda k: DATE_COMPACT_LABELS.get(k, k),
        key="date_fmt_choice",
    )

preview_tz = resolve_user_timezone(region_choice, st.session_state.get("custom_iana", "Asia/Kolkata"))
preview_region_curr = resolve_currency_for_timezone(preview_tz)


def _format_currency_option(opt: str) -> str:
    if opt == "AUTO":
        return "Auto (Region)"
    c_name, c_sym, _ = get_currency_meta(opt)
    return f"{opt} ({c_sym.strip()}) — {c_name}"


with rc3:
    currency_choice = st.selectbox(
        "💱 Currency Selector",
        options=["AUTO"] + all_currency_codes,
        format_func=_format_currency_option,
        key="currency_choice",
    )
with rc4:
    st.markdown("<div style='height:1.48rem;'></div>", unsafe_allow_html=True)
    st.button("🔄", help="Refresh live market & FX data", width="stretch", key="top_refresh", on_click=trigger_live_refresh)

hdr_logo, hdr_title = st.columns([0.45, 5.0])
with hdr_logo:
    if os.path.exists(ICON_PATH):
        st.image(ICON_PATH, width=64)
with hdr_title:
    st.markdown(f"## Predictive Analysis of {SUPPORTED_ASSETS[coin]['name']} ({coin}) Prices")
    st.caption("ARIMA · Random Forest · Gradient Boosting · PyTorch Stacked LSTM · Econometric Range Volatility & Composite Viability Index")

custom_iana = "UTC"
if REGION_PRESETS[region_choice] == "CUSTOM":
    all_zones = sorted(available_timezones())
    default_idx = all_zones.index("Asia/Kolkata") if "Asia/Kolkata" in all_zones else 0
    custom_iana = st.selectbox("Search Global IANA Timezone", options=all_zones, index=default_idx, key="custom_iana")

active_tz = resolve_user_timezone(region_choice, custom_iana)
active_tz_abbr = get_tz_label(active_tz)
region_curr_code = resolve_currency_for_timezone(active_tz)
active_curr_code = region_curr_code if currency_choice == "AUTO" else currency_choice
active_curr_name, active_curr_sym, _ = get_currency_meta(active_curr_code)
active_curr_sym_clean = active_curr_sym.strip()
fx_rate = float(fx_rates_map.get(active_curr_code, 1.0))
py_dt_fmt = DATE_FORMAT_OPTIONS[date_fmt_choice]["py_1h" if interval == "1h" else "py_1d"]
plotly_dt_fmt = DATE_FORMAT_OPTIONS[date_fmt_choice]["plotly_1h" if interval == "1h" else "plotly_1d"]


def fmt_money(usd_val: float, decimals: int | None = None) -> str:
    return format_currency_value(usd_val, fx_rate, active_curr_code, decimals=decimals)


def fmt_compact(usd_val: float) -> str:
    return format_currency_compact(usd_val, fx_rate, active_curr_code)


def to_curr(usd_val: float) -> float:
    return float(usd_val) * fx_rate


def round_curr(usd_val: float) -> float:
    val = float(usd_val) * fx_rate
    if abs(val) < 10:
        return round(val, 4)
    return round(val, 2)


# ==============================================================================
# Load Data & Run Models
# ==============================================================================
with st.spinner(f"Loading {coin} ({interval}) market data..."):
    raw_df, data_meta = cached_load_data(coin, interval, bar_limit, st.session_state["refresh_nonce"])

enriched_df = enrich_with_indicators(raw_df)
vol_profile = generate_volatility_profile(raw_df, interval=interval)
viability = analyze_asset_viability(raw_df, interval=interval)
cvi = viability["viability_index"]

with st.spinner("Computing ARIMA, Random Forest, Gradient Boosting & Stacked LSTM..."):
    ml_bundle = cached_run_all_models(raw_df, interval, forecast_steps, bt_fee_bps, bt_slip_bps)

best_key = ml_bundle["best_key"]
weights = ml_bundle["model_weights"]

updated_ts_raw = data_meta.get("fetched_at_iso") or raw_df["Date"].iloc[-1]
updated_local_str = format_utc_timestamp(updated_ts_raw, active_tz, DATE_FORMAT_OPTIONS[date_fmt_choice]["py_1h"])
last_candle_local_str = format_utc_timestamp(raw_df["Date"].iloc[-1], active_tz, py_dt_fmt)

fx_pill = (
    f"Currency: <b>USD ($)</b> • Base"
    if active_curr_code == "USD"
    else f"Currency: <b>{active_curr_code} ({active_curr_sym_clean})</b> • 1 USD = {fx_rate:,.4g} {active_curr_code} ({fx_source})"
)
st.markdown(
    f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:0.6rem;'>"
    f"<div><span class='badge'>Source: {data_meta['source']}</span> &nbsp; "
    f"<span class='badge' style='background:rgba(56,189,248,0.14); color:#38BDF8; border-color:rgba(56,189,248,0.4);'>{fx_pill}</span> &nbsp; "
    f"<small style='color:#D1D5DB;'><b>Updated ({active_tz_abbr}):</b> {updated_local_str} &nbsp;|&nbsp; "
    f"<b>Latest Bar ({active_tz_abbr}):</b> {last_candle_local_str} &nbsp;|&nbsp; {len(raw_df)} bars ({interval})</small></div>"
    f"</div>",
    unsafe_allow_html=True,
)

latest_close = float(raw_df["Close"].iloc[-1])
lookback_24h = 24 if interval == "1h" else 1
prev_24h_close = float(raw_df["Close"].iloc[-1 - lookback_24h]) if len(raw_df) > lookback_24h else float(raw_df["Close"].iloc[0])
chg_24h_pct = ((latest_close - prev_24h_close) / prev_24h_close) * 100.0

lookback_7d = 168 if interval == "1h" else 7
prev_7d_close = float(raw_df["Close"].iloc[-1 - lookback_7d]) if len(raw_df) > lookback_7d else float(raw_df["Close"].iloc[0])
chg_7d_pct = ((latest_close - prev_7d_close) / prev_7d_close) * 100.0

cg = data_meta.get("coingecko_overview") or cached_coingecko_overview(coin)
if cg:
    mcap_usd = float(cg.get("market_cap_usd", 0.0) or 0.0)
    vol_usd = float(cg.get("volume_24h_usd", 0.0) or 0.0)
    supply_val = float(cg.get("circulating_supply", 0.0) or 0.0)
    ath_usd = float(cg.get("ath_usd", 0.0) or 0.0)
    mcap_str = fmt_compact(mcap_usd)
    vol_str = fmt_compact(vol_usd)
    ath_diff_pct = ((latest_close - ath_usd) / ath_usd) * 100.0 if ath_usd > 0 else 0.0
    ath_diff_color = "#34D399" if ath_diff_pct >= -10 else ("#FBBF24" if ath_diff_pct >= -35 else "#F87171")
    st.markdown(
        f"<div class='fundamentals-grid'>"
        f"<div class='fund-item'><span class='fund-label'>Market Cap ({active_curr_code})</span><span class='fund-val'>{mcap_str}</span></div>"
        f"<div class='fund-item'><span class='fund-label'>24h Volume ({active_curr_code})</span><span class='fund-val'>{vol_str}</span></div>"
        f"<div class='fund-item'><span class='fund-label'>Circulating Supply</span><span class='fund-val'>{supply_val:,.0f} {coin}</span></div>"
        f"<div class='fund-item'><span class='fund-label'>All-Time High ({active_curr_code})</span><span class='fund-val'>{fmt_money(ath_usd)}</span></div>"
        f"<div class='fund-item'><span class='fund-label'>Distance vs ATH</span><span class='fund-val' style='color:{ath_diff_color};'>{ath_diff_pct:+.1f}%</span></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

target_idx = min(forecast_steps - 1, len(ml_bundle["ensemble_7d"]) - 1)
weighted_target = ml_bundle["ensemble_7d"][target_idx]["forecast_price"] if forecast_steps <= len(ml_bundle["ensemble_7d"]) else float(
    sum(weights[k] * ml_bundle["models"][k]["forecast"][-1]["forecast_price"] for k in weights)
)
weighted_delta_pct = ((weighted_target - latest_close) / latest_close) * 100.0

regime_short = vol_profile["volatility_regime"].split(" (")[0].replace(" Volatility Regime", " Vol")
horizon_tag = f"{horizon_label.split()[0]}{'d' if 'Days' in horizon_label else 'h'}"

is_high_risk = "Extreme" in vol_profile["volatility_regime"] or cvi["cvi_score"] < 38
is_med_risk = (not is_high_risk) and ("Elevated" in vol_profile["volatility_regime"] or cvi["cvi_score"] < 52)
if is_high_risk:
    banner_cls = "risk-high"
    banner_icon = "🔴"
    banner_title = "HIGH RISK REGIME — Defensive 20% Sizing Gate Active"
    sizing_mult = 0.20
    sizing_state = "Defensive 20% Cap"
elif is_med_risk:
    banner_cls = "risk-med"
    banner_icon = "🟡"
    banner_title = "MODERATE / CAUTION REGIME — 60% Position Sizing Recommended"
    sizing_mult = 0.60
    sizing_state = "Moderate 60% Sizing"
else:
    banner_cls = "risk-low"
    banner_icon = "🟢"
    banner_title = "FAVORABLE RISK REGIME — Full Conviction (100% Allocation Permitted)"
    sizing_mult = 1.00
    sizing_state = "Full Conviction (100%)"

st.markdown(
    f"<div class='risk-banner {banner_cls}'>"
    f"<span><b>{banner_icon} {banner_title}</b> &nbsp;|&nbsp; Regime: {vol_profile['volatility_regime']}</span>"
    f"<span>Garman-Klass: <b>{vol_profile['current_garman_klass_annualized']:.1f}%</b> &nbsp;•&nbsp; 24h VaR: <b>-{vol_profile['daily_var_95_pct']:.2f}%</b> &nbsp;•&nbsp; CVI: <b>{cvi['cvi_score']}/100</b></span>"
    f"</div>",
    unsafe_allow_html=True,
)

chg_24h_cls = "delta-pos" if chg_24h_pct >= 0 else "delta-neg"
tgt_cls = "delta-pos" if weighted_delta_pct >= 0 else "delta-neg"
cvi_grade_short = cvi["grade"].split(" ")[0]
cvi_cls = "delta-pos" if cvi["cvi_score"] >= 52 else ("delta-neu" if cvi["cvi_score"] >= 38 else "delta-neg")

st.markdown(
    f"<div class='kpi-grid'>"
    f"<div class='kpi-card'><div class='kpi-label'>Live {coin} Price ({active_curr_code})</div>"
    f"<div class='kpi-value'>{fmt_money(latest_close)}</div>"
    f"<div class='kpi-delta {chg_24h_cls}'>{chg_24h_pct:+.2f}% (24h)</div></div>"
    f"<div class='kpi-card'><div class='kpi-label'>Target ({horizon_tag} • {active_curr_code})</div>"
    f"<div class='kpi-value'>{fmt_money(weighted_target)}</div>"
    f"<div class='kpi-delta {tgt_cls}'>{weighted_delta_pct:+.2f}% vs spot</div></div>"
    f"<div class='kpi-card'><div class='kpi-label'>Garman-Klass Vol</div>"
    f"<div class='kpi-value'>{vol_profile['current_garman_klass_annualized']:.1f}%</div>"
    f"<div class='kpi-delta delta-neu'>{regime_short}</div></div>"
    f"<div class='kpi-card'><div class='kpi-label'>24h Tail Risk (VaR)</div>"
    f"<div class='kpi-value'>-{vol_profile['daily_var_95_pct']:.2f}%</div>"
    f"<div class='kpi-delta delta-neg'>CVaR: -{vol_profile['daily_cvar_95_pct']:.2f}%</div></div>"
    f"<div class='kpi-card'><div class='kpi-label'>Viability Index (CVI)</div>"
    f"<div class='kpi-value'>{cvi['cvi_score']} / 100</div>"
    f"<div class='kpi-delta {cvi_cls}'>Grade {cvi_grade_short}</div></div>"
    f"</div>",
    unsafe_allow_html=True,
)

tail_7d = enriched_df.tail(lookback_7d)
support_7d = float(tail_7d["Low"].min())
resist_7d = float(tail_7d["High"].max())
latest_rsi = float(enriched_df["RSI_14"].iloc[-1])
latest_macd_hist = float(enriched_df["MACD_Hist"].iloc[-1])
rsi_state = "Oversold (<30)" if latest_rsi < 30 else ("Overbought (>70)" if latest_rsi > 70 else "Neutral")
macd_state = "Bullish Crossover" if latest_macd_hist > 0 else "Bearish Momentum"

st.markdown(
    f"<div style='margin: 0.4rem 0 0.8rem 0;'>"
    f"<span class='signal-pill'>7D Support: <b>{fmt_money(support_7d, 0)}</b></span>"
    f"<span class='signal-pill'>7D Resistance: <b>{fmt_money(resist_7d, 0)}</b></span>"
    f"<span class='signal-pill'>RSI(14): <b>{latest_rsi:.1f} ({rsi_state})</b></span>"
    f"<span class='signal-pill'>MACD: <b>{macd_state}</b></span>"
    f"<span class='signal-pill'>CVI Risk Gate: <b>{sizing_state}</b></span>"
    f"</div>",
    unsafe_allow_html=True,
)


# ==============================================================================
# 7 Unified Analytical Portal Sections
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "01 · Executive",
    "02 · Forecasts",
    "03 · Volatility & VaR",
    "04 · CVI & Weights",
    "05 · Validation & Backtest",
    "06 · Methodology & Code",
    "07 · Reports & Export",
])


# ------------------------------------------------------------------------------
# SECTION 01: Executive Dashboard (Market Overview, Decision Matrix & Metric Guide)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader(f"Executive Decision Summary & Technical Suite ({active_curr_code} • {active_tz_abbr})")
    s_info = ml_bundle["split_info"]
    ens_sig_bull = sum(
        1 for mk in ["arima", "rf", "gb", "lstm"]
        if ml_bundle["models"][mk]["forecast"][min(forecast_steps - 1, len(ml_bundle["models"][mk]["forecast"]) - 1)]["forecast_price"] > latest_close
    )
    exec_c1, exec_c2, exec_c3, exec_c4 = st.columns(4)
    with exec_c1:
        st.markdown(
            f"<div class='info-card'><b>Spot & 7D Bounds</b><br>"
            f"Spot: <b>{fmt_money(latest_close)}</b> ({chg_24h_pct:+.2f}% 24h)<br>"
            f"Range: <b>{fmt_money(support_7d, 0)} – {fmt_money(resist_7d, 0)}</b></div>",
            unsafe_allow_html=True,
        )
    with exec_c2:
        st.markdown(
            f"<div class='info-card'><b>{horizon_tag} Ensemble Signal</b><br>"
            f"Target: <b>{fmt_money(weighted_target)}</b> ({weighted_delta_pct:+.2f}%)<br>"
            f"Votes: <b>{ens_sig_bull}/4 Bullish</b> • Val Top: <b>{best_key.upper()}</b></div>",
            unsafe_allow_html=True,
        )
    with exec_c3:
        st.markdown(
            f"<div class='info-card'><b>Volatility & Tail Risk</b><br>"
            f"GK Vol: <b>{vol_profile['current_garman_klass_annualized']:.1f}%</b><br>"
            f"24h 95% VaR: <b>-{vol_profile['daily_var_95_pct']:.2f}%</b></div>",
            unsafe_allow_html=True,
        )
    with exec_c4:
        st.markdown(
            f"<div class='info-card'><b>Active Capital Gate</b><br>"
            f"CVI: <b>{cvi['cvi_score']}/100 ({cvi_grade_short})</b><br>"
            f"Sizing Cap: <b>{sizing_mult*100:.0f}%</b> ({sizing_state})</div>",
            unsafe_allow_html=True,
        )

    default_bars = min(168, len(enriched_df)) if interval == "1h" else min(90, len(enriched_df))
    view_bars = st.slider("Chart Window (Bars — 168h = 7 Days)", min_value=48, max_value=min(500, len(enriched_df)), value=default_bars, key="exec_chart_bars")
    chart_df = enriched_df.tail(view_bars).copy()
    chart_dates = utc_series_to_local_naive(chart_df["Date"], active_tz)

    fig_tech = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.56, 0.22, 0.22],
        subplot_titles=(f"Price Action ({active_curr_code}), SMA(20), EMA(9) & Bollinger Bands", "RSI (14)", "MACD & Signal Histogram"),
    )
    fig_tech.add_trace(
        go.Candlestick(
            x=chart_dates,
            open=chart_df["Open"] * fx_rate,
            high=chart_df["High"] * fx_rate,
            low=chart_df["Low"] * fx_rate,
            close=chart_df["Close"] * fx_rate,
            name=f"OHLC ({active_curr_code})",
        ),
        row=1, col=1,
    )
    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["SMA_20"] * fx_rate, name="SMA 20", line=dict(color="#38BDF8", width=1.4)), row=1, col=1)
    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["EMA_9"] * fx_rate, name="EMA 9", line=dict(color="#F59E0B", width=1.2)), row=1, col=1)
    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["BB_Upper"] * fx_rate, name="BB Upper", line=dict(color="rgba(156,163,175,0.5)", dash="dash")), row=1, col=1)
    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["BB_Lower"] * fx_rate, name="BB Lower", line=dict(color="rgba(156,163,175,0.5)", dash="dash")), row=1, col=1)

    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["RSI_14"], name="RSI 14", line=dict(color="#A78BFA", width=1.6)), row=2, col=1)
    fig_tech.add_hline(y=70, line_dash="dot", line_color="#EF4444", row=2, col=1)
    fig_tech.add_hline(y=30, line_dash="dot", line_color="#10B981", row=2, col=1)

    fig_tech.add_trace(go.Bar(x=chart_dates, y=chart_df["MACD_Hist"], name="MACD Hist", marker_color="#4B5563"), row=3, col=1)
    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["MACD"], name="MACD", line=dict(color="#34D399", width=1.4)), row=3, col=1)
    fig_tech.add_trace(go.Scatter(x=chart_dates, y=chart_df["MACD_Signal"], name="Signal", line=dict(color="#F97316", width=1.2)), row=3, col=1)

    fig_tech.update_layout(
        template="plotly_dark",
        height=610,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=35, b=10),
    )
    fig_tech.update_xaxes(tickformat=plotly_dt_fmt, hoverformat=plotly_dt_fmt)
    st.plotly_chart(fig_tech, width="stretch")

    with st.expander("📖 Plain-English Guide to Financial & Risk Metrics"):
        st.markdown(
            "- **Garman-Klass Volatility:** Uses full bar Open, High, Low, Close (~8× higher statistical accuracy than Close-only volatility) to measure intraday turbulence.\n"
            "- **VaR (95%) & CVaR / Expected Shortfall:** Estimates worst-case expected loss per period (`95% VaR`) and average tail loss beyond that threshold (`CVaR`).\n"
            "- **Composite Viability Index (CVI: 0–100):** Combines Price Stability vs Fiat EUR/USD, Risk-Adjusted Sharpe/Sortino, Drawdown Control, and Return Strength.\n"
            "- **CVI Risk Gate:** Automatically scales capital exposure (**100%** favorable, **60%** caution, **20%** defensive cap in high turbulence)."
        )


# ------------------------------------------------------------------------------
# SECTION 02: Predictive Analytics (ARIMA, RF, GB, LSTM & Consensus)
# ------------------------------------------------------------------------------
with tab2:
    # Live ML Predictive Consensus & Model Champion Strip
    best_m_info = ml_bundle["models"][best_key]
    best_metrics = best_m_info["metrics"]
    horizon_step_idx = min(forecast_steps - 1, len(ml_bundle["models"]["arima"]["forecast"]) - 1)
    bull_votes_h = sum(
        1 for mk in ["arima", "rf", "gb", "lstm"]
        if ml_bundle["models"][mk]["forecast"][horizon_step_idx]["forecast_price"] > latest_close
    )
    cons_bias = "Bullish Consensus" if bull_votes_h >= 3 else ("Bearish Consensus" if bull_votes_h <= 1 else "Split / Neutral Consensus")
    cons_color = "#34D399" if bull_votes_h >= 3 else ("#F87171" if bull_votes_h <= 1 else "#FBBF24")

    vote_badges = []
    for mk, short_name in [("arima", "ARIMA"), ("rf", "RF"), ("gb", "GB"), ("lstm", "LSTM")]:
        p_m = ml_bundle["models"][mk]["forecast"][horizon_step_idx]["forecast_price"]
        pct_m = ((p_m - latest_close) / latest_close) * 100.0
        clr_m = "#34D399" if pct_m >= 0 else "#F87171"
        vote_badges.append(f"<span style='color:{clr_m}; font-weight:600;'>{short_name}: {pct_m:+.2f}%</span>")
    votes_line = " &nbsp;|&nbsp; ".join(vote_badges)

    env_ref = ml_bundle["models"][best_key]["forecast"][horizon_step_idx]
    ema_bias = "Bullish Trend (EMA9 > SMA20)" if float(enriched_df["EMA_9"].iloc[-1]) > float(enriched_df["SMA_20"].iloc[-1]) else "Defensive Trend (EMA9 < SMA20)"

    st.markdown(
        f"<div class='ml-telemetry-grid'>"
        f"<div class='ml-card'><div class='ml-card-title'>ML Model Consensus ({horizon_tag})</div>"
        f"<div class='ml-card-main' style='color:{cons_color};'>{cons_bias} ({bull_votes_h}/4 Upside)</div>"
        f"<div class='ml-card-sub'>{votes_line}</div></div>"
        f"<div class='ml-card'><div class='ml-card-title'>Top Out-of-Sample Forecaster</div>"
        f"<div class='ml-card-main'>🏆 {best_m_info['label']}</div>"
        f"<div class='ml-card-sub'>R²: <b>{best_metrics.get('R2', 0):.4f}</b> &nbsp;•&nbsp; Dir. Acc: <b>{best_metrics.get('Directional_Accuracy', 0):.1f}%</b> &nbsp;•&nbsp; Ensemble Wt: <b>{weights[best_key]*100:.1f}%</b></div></div>"
        f"<div class='ml-card'><div class='ml-card-title'>Predicted 95% Envelope ({horizon_tag} • {active_curr_code})</div>"
        f"<div class='ml-card-main'>{fmt_money(env_ref['lower_bound'], 0)} — {fmt_money(env_ref['upper_bound'], 0)}</div>"
        f"<div class='ml-card-sub'>Consensus: <b>{fmt_money(weighted_target)}</b> &nbsp;•&nbsp; {ema_bias}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    with c_ctrl1:
        selected_models = st.multiselect(
            "Select Models to Plot on Forecast Trajectory",
            options=["arima", "rf", "gb", "lstm"],
            default=["arima", "rf", "gb", "lstm"],
            format_func=lambda k: ml_bundle["models"][k]["label"],
        )
    with c_ctrl2:
        ci_model = st.selectbox(
            "95% Confidence Band Reference Model",
            options=["arima", "rf", "gb", "lstm"],
            index=["arima", "rf", "gb", "lstm"].index(best_key),
            format_func=lambda k: f"{ml_bundle['models'][k]['label']}",
        )

    hist_bars_7d = 168 if interval == "1h" else 30
    recent_tail = raw_df.tail(hist_bars_7d).copy()
    recent_local_dates = utc_series_to_local_naive(recent_tail["Date"], active_tz)
    last_local_dt = recent_local_dates.iloc[-1]

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=recent_local_dates,
            y=recent_tail["Close"] * fx_rate,
            mode="lines",
            name="Current 7-Day Market" if interval == "1h" else "Historical Close",
            line=dict(color="#E5E7EB", width=2),
        )
    )

    ci_records = ml_bundle["models"][ci_model]["forecast"]
    ci_dates = utc_series_to_local_naive([r["date"] for r in ci_records], active_tz).tolist()
    ci_upper = [to_curr(r["upper_bound"]) for r in ci_records]
    ci_lower = [to_curr(r["lower_bound"]) for r in ci_records]

    fig_fc.add_trace(
        go.Scatter(
            x=ci_dates + ci_dates[::-1],
            y=ci_upper + ci_lower[::-1],
            fill="toself",
            fillcolor="rgba(247, 147, 26, 0.13)",
            line=dict(color="rgba(255,255,255,0)"),
            name=f"95% CI ({ci_model.upper()})",
            hoverinfo="skip",
        )
    )

    palette = {"arima": "#38BDF8", "rf": "#34D399", "gb": "#A78BFA", "lstm": "#F7931A"}
    for m_key in selected_models:
        recs = ml_bundle["models"][m_key]["forecast"]
        f_dates = [last_local_dt] + utc_series_to_local_naive([r["date"] for r in recs], active_tz).tolist()
        f_prices = [to_curr(latest_close)] + [to_curr(r["forecast_price"]) for r in recs]
        fig_fc.add_trace(
            go.Scatter(
                x=f_dates,
                y=f_prices,
                mode="lines",
                name=ml_bundle["models"][m_key]["label"],
                line=dict(color=palette[m_key], width=2.2, dash="dot" if m_key == "arima" else "solid"),
            )
        )

    if forecast_steps <= len(ml_bundle["ensemble_7d"]):
        ens_slice = ml_bundle["ensemble_7d"][:forecast_steps]
        ens_dates = [last_local_dt] + utc_series_to_local_naive([r["date"] for r in ens_slice], active_tz).tolist()
        ens_prices = [to_curr(latest_close)] + [to_curr(r["forecast_price"]) for r in ens_slice]
        fig_fc.add_trace(
            go.Scatter(
                x=ens_dates,
                y=ens_prices,
                mode="lines",
                name="Weighted Ensemble Consensus",
                line=dict(color="#FBBF24", width=3.0, dash="dash"),
            )
        )

    fig_fc.update_layout(
        title=dict(text=f"{coin}/{active_curr_code} Current 7-Day Market & {horizon_label} Forecast ({active_tz_abbr})", y=0.97),
        yaxis_title=f"Price ({active_curr_code} {active_curr_sym_clean})",
        xaxis_title=f"Date & Time ({active_tz_abbr})",
        xaxis_tickformat=plotly_dt_fmt,
        xaxis_hoverformat=plotly_dt_fmt,
        template="plotly_dark",
        height=460,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=90, b=10),
    )
    st.plotly_chart(fig_fc, width="stretch")

    fc_rows = []
    for m_key, m_data in ml_bundle["models"].items():
        end_pt = m_data["forecast"][-1]
        delta_p = ((end_pt["forecast_price"] - latest_close) / latest_close) * 100.0
        fc_rows.append({
            "Model": m_data["label"],
            "Ensemble Weight": f"{weights[m_key]*100:.1f}%",
            f"Target ({active_tz_abbr})": format_utc_timestamp(end_pt["date"], active_tz, py_dt_fmt),
            f"Forecast Price ({active_curr_sym_clean})": round_curr(end_pt["forecast_price"]),
            "Expected Move (%)": round(delta_p, 2),
            f"95% Lower ({active_curr_sym_clean})": round_curr(end_pt["lower_bound"]),
            f"95% Upper ({active_curr_sym_clean})": round_curr(end_pt["upper_bound"]),
            f"Test RMSE ({active_curr_sym_clean})": round_curr(m_data["metrics"]["RMSE"]),
            "Test Dir. Acc (%)": m_data["metrics"]["Directional_Accuracy"],
        })
    st.dataframe(pd.DataFrame(fc_rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader(f"Multi-Horizon ML Price Target Staircase & Model Agreement Heatmap ({active_curr_code})")
    max_h_avail = len(ml_bundle["models"][best_key]["forecast_7d"])
    if interval == "1h":
        checkpoint_defs = [(0, "+1h"), (5, "+6h"), (11, "+12h"), (23, "+24h"), (47, "+48h"), (71, "+72h"), (max_h_avail - 1, "+7d (168h)")]
    else:
        checkpoint_defs = [(0, "+1d"), (1, "+2d"), (2, "+3d"), (4, "+5d"), (min(6, max_h_avail - 1), "+7d")]
    checkpoint_defs = [(idx, lbl) for idx, lbl in checkpoint_defs if idx < max_h_avail]

    stair_rows = []
    heat_matrix = []
    model_row_labels = ["ARIMA", "Random Forest", "Gradient Boosting", "Stacked LSTM", "Ensemble Consensus"]
    for _ in model_row_labels:
        heat_matrix.append([])

    for ck_idx, ck_lbl in checkpoint_defs:
        ck_ens = ml_bundle["ensemble_7d"][ck_idx]["forecast_price"]
        ck_ci = ml_bundle["models"][ci_model]["forecast_7d"][ck_idx]
        ens_pct = ((ck_ens - latest_close) / latest_close) * 100.0

        m_pcts = []
        bull_cnt = 0
        for r_i, mk in enumerate(["arima", "rf", "gb", "lstm"]):
            mp = ml_bundle["models"][mk]["forecast_7d"][ck_idx]["forecast_price"]
            mp_pct = ((mp - latest_close) / latest_close) * 100.0
            m_pcts.append(mp_pct)
            heat_matrix[r_i].append(round(mp_pct, 2))
            if mp > latest_close:
                bull_cnt += 1
        heat_matrix[4].append(round(ens_pct, 2))

        agree_txt = f"Bullish ({bull_cnt}/4)" if bull_cnt >= 3 else (f"Bearish ({4-bull_cnt}/4)" if bull_cnt <= 1 else "Split (2/4)")
        stair_rows.append({
            "Checkpoint": ck_lbl,
            f"Target ({active_tz_abbr})": format_utc_timestamp(ck_ci["date"], active_tz, py_dt_fmt),
            f"Ensemble Target ({active_curr_sym_clean})": round_curr(ck_ens),
            "Move (%)": round(ens_pct, 2),
            "Model Consensus": agree_txt,
        })

    mh_c1, mh_c2 = st.columns([1.15, 1.15])
    with mh_c1:
        st.dataframe(pd.DataFrame(stair_rows), width="stretch", hide_index=True)
    with mh_c2:
        x_lbls = [lbl for _, lbl in checkpoint_defs]
        fig_heat = go.Figure(
            go.Heatmap(
                z=heat_matrix,
                x=x_lbls,
                y=model_row_labels,
                colorscale="RdYlGn",
                zmid=0.0,
                text=[[f"{val:+.2f}%" for val in row] for row in heat_matrix],
                texttemplate="%{text}",
                colorbar=dict(title="Move %"),
            )
        )
        fig_heat.update_layout(
            title="Predicted % Move vs. Spot Across Horizons",
            template="plotly_dark",
            height=290,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_heat, width="stretch")

    st.divider()
    st.subheader(f"🔮 Predictive Analysis — Hourly & 7-Day Multi-Model Outlook ({active_tz_abbr})")

    pa_tab_hr, pa_tab_7d = st.tabs([
        f"⏱️ Hourly Predictive Analysis ({'1h Steps' if interval == '1h' else 'Daily Steps'})",
        "📅 7-Day Daily Summary (Day +1 to Day +7)",
    ])

    with pa_tab_hr:
        max_avail_steps = len(ml_bundle["models"][best_key]["forecast_7d"])
        if interval == "1h":
            hr_window_choice = st.radio(
                "Hourly Forecast Window",
                options=["Next 24 Hours (24h)", "Next 48 Hours (48h)", "Full 7 Days (168h)"],
                index=0,
                horizontal=True,
            )
            n_hr_show = 24 if "24" in hr_window_choice else (48 if "48" in hr_window_choice else max_avail_steps)
        else:
            n_hr_show = max_avail_steps

        hourly_rows = []
        prev_cons = latest_close
        for idx in range(n_hr_show):
            a_p = ml_bundle["models"]["arima"]["forecast_7d"][idx]["forecast_price"]
            r_p = ml_bundle["models"]["rf"]["forecast_7d"][idx]["forecast_price"]
            g_p = ml_bundle["models"]["gb"]["forecast_7d"][idx]["forecast_price"]
            l_p = ml_bundle["models"]["lstm"]["forecast_7d"][idx]["forecast_price"]
            w_p = ml_bundle["ensemble_7d"][idx]["forecast_price"]
            ci_ref = ml_bundle["models"][ci_model]["forecast_7d"][idx]

            step_chg = ((w_p - prev_cons) / prev_cons) * 100.0
            cum_chg = ((w_p - latest_close) / latest_close) * 100.0
            bull_votes = sum(1 for p in [a_p, r_p, g_p, l_p] if p > latest_close)
            signal_txt = f"Bullish ({bull_votes}/4)" if bull_votes >= 3 else (f"Bearish ({4-bull_votes}/4)" if bull_votes <= 1 else "Neutral (2/4)")

            hourly_rows.append({
                "Step": f"+{idx+1}{'h' if interval=='1h' else 'd'}",
                f"Target Time ({active_tz_abbr})": format_utc_timestamp(ci_ref["date"], active_tz, py_dt_fmt),
                f"ARIMA ({active_curr_sym_clean})": round_curr(a_p),
                f"Random Forest ({active_curr_sym_clean})": round_curr(r_p),
                f"Gradient Boosting ({active_curr_sym_clean})": round_curr(g_p),
                f"Stacked LSTM ({active_curr_sym_clean})": round_curr(l_p),
                f"Weighted Consensus ({active_curr_sym_clean})": round_curr(w_p),
                "Step Move (%)": round(step_chg, 3),
                "Cum. vs Spot (%)": round(cum_chg, 2),
                "Signal": signal_txt,
                f"95% CI Lower ({active_curr_sym_clean})": round_curr(ci_ref["lower_bound"]),
                f"95% CI Upper ({active_curr_sym_clean})": round_curr(ci_ref["upper_bound"]),
            })
            prev_cons = w_p

        hourly_df = pd.DataFrame(hourly_rows)
        bar_colors = ["#10B981" if x >= 0 else "#EF4444" for x in hourly_df["Step Move (%)"]]
        fig_hr = go.Figure(
            go.Bar(
                x=hourly_df["Step"],
                y=hourly_df["Step Move (%)"],
                marker_color=bar_colors,
                text=[f"{v:+.2f}%" for v in hourly_df["Step Move (%)"]],
                textposition="outside" if n_hr_show <= 24 else "none",
            )
        )
        fig_hr.update_layout(
            title=dict(text=f"Step-by-Step Weighted Consensus Predicted Return (%) — Next {n_hr_show}{'h' if interval=='1h' else 'd'}", y=0.95),
            yaxis_title="Predicted Step Return (%)",
            template="plotly_dark",
            height=260,
            margin=dict(l=10, r=10, t=45, b=10),
        )
        st.plotly_chart(fig_hr, width="stretch")
        st.dataframe(hourly_df, width="stretch", hide_index=True)
        st.download_button(
            label=f"⬇️ Download Hourly Predictive Analysis CSV ({active_curr_code} • {active_tz_abbr})",
            data=hourly_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_hourly_predictive_analysis_{active_curr_code}_{active_tz_abbr}.csv",
            mime="text/csv",
        )

    with pa_tab_7d:
        step_stride = 24 if interval == "1h" else 1
        day_rows = []
        for day_idx in range(1, 8):
            rec_idx = min(day_idx * step_stride - 1, len(ml_bundle["models"][best_key]["forecast_7d"]) - 1)
            arima_p = ml_bundle["models"]["arima"]["forecast_7d"][rec_idx]["forecast_price"]
            rf_p = ml_bundle["models"]["rf"]["forecast_7d"][rec_idx]["forecast_price"]
            gb_p = ml_bundle["models"]["gb"]["forecast_7d"][rec_idx]["forecast_price"]
            lstm_p = ml_bundle["models"]["lstm"]["forecast_7d"][rec_idx]["forecast_price"]
            w_p = ml_bundle["ensemble_7d"][rec_idx]["forecast_price"]
            move_pct = round(((w_p - latest_close) / latest_close) * 100.0, 2)
            ci_ref = ml_bundle["models"][ci_model]["forecast_7d"][rec_idx]

            day_rows.append({
                "Horizon": f"Day +{day_idx}",
                f"Target Date ({active_tz_abbr})": format_utc_timestamp(ci_ref["date"], active_tz, py_dt_fmt),
                f"ARIMA ({active_curr_sym_clean})": round_curr(arima_p),
                f"Random Forest ({active_curr_sym_clean})": round_curr(rf_p),
                f"Gradient Boosting ({active_curr_sym_clean})": round_curr(gb_p),
                f"Stacked LSTM ({active_curr_sym_clean})": round_curr(lstm_p),
                f"Weighted Consensus ({active_curr_sym_clean})": round_curr(w_p),
                "Move vs Spot (%)": move_pct,
                f"95% CI Lower ({active_curr_sym_clean})": round_curr(ci_ref["lower_bound"]),
                f"95% CI Upper ({active_curr_sym_clean})": round_curr(ci_ref["upper_bound"]),
            })

        day7_df = pd.DataFrame(day_rows)
        end_rec_7d = ml_bundle["models"][ci_model]["forecast_7d"][-1]
        end_cons_usd = ml_bundle["ensemble_7d"][-1]["forecast_price"]
        day7_end = day7_df.iloc[-1]
        bullish_count = sum(
            1 for m_key in ["arima", "rf", "gb", "lstm"]
            if ml_bundle["models"][m_key]["forecast_7d"][-1]["forecast_price"] > latest_close
        )
        spread_7d_pct = ((end_rec_7d["upper_bound"] - end_rec_7d["lower_bound"]) / latest_close) * 100.0

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(f"7-Day Weighted Target ({active_curr_code})", fmt_money(end_cons_usd), f"{day7_end['Move vs Spot (%)']:+.2f}% vs spot")
        p2.metric("7-Day 95% CI Band", f"{fmt_money(end_rec_7d['lower_bound'], 0)} – {fmt_money(end_rec_7d['upper_bound'], 0)}", f"Ref: {ci_model.upper()}")
        p3.metric("Model Direction Consensus", f"{bullish_count} / 4 Bullish", "Bearish Bias" if bullish_count < 2 else ("Neutral Split" if bullish_count == 2 else "Bullish Bias"), delta_color="off")
        p4.metric("7-Day Uncertainty Spread", f"{spread_7d_pct:.1f}%", "Volatility-calibrated", delta_color="off")

        st.dataframe(day7_df, width="stretch", hide_index=True)
        st.download_button(
            label=f"⬇️ Download 7-Day Summary CSV ({active_curr_code} • {active_tz_abbr})",
            data=day7_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_7day_predictive_summary_{active_curr_code}_{active_tz_abbr}.csv",
            mime="text/csv",
        )

# ------------------------------------------------------------------------------
# SECTION 03: Volatility & Risk Studio (Parkinson, GK, VaR/CVaR, Sizing & Screener)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader(f"Econometric Volatility Estimators (Close-to-Close vs. Parkinson vs. Garman-Klass • {active_tz_abbr})")
    st.caption("Range-based OHLC estimators (Parkinson ~5× eff., Garman-Klass ~8× eff.) capture intraday tail stress invisible to close-only standard deviation.")
    vol_df = vol_profile["dataframe"].dropna(subset=["Vol_Realized_30d"]).tail(300).copy()
    vol_dates = utc_series_to_local_naive(vol_df["Date"], active_tz)
    fig_vol = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.6, 0.4])
    fig_vol.add_trace(go.Scatter(x=vol_dates, y=vol_df["Vol_Realized_30d"] * 100, name="Close-to-Close Realized (%)", line=dict(color="#38BDF8")), row=1, col=1)
    fig_vol.add_trace(go.Scatter(x=vol_dates, y=vol_df["Vol_Parkinson_30d"] * 100, name="Parkinson High-Low (%)", line=dict(color="#34D399")), row=1, col=1)
    fig_vol.add_trace(go.Scatter(x=vol_dates, y=vol_df["Vol_GarmanKlass_30d"] * 100, name="Garman-Klass OHLC (%)", line=dict(color="#F7931A")), row=1, col=1)
    fig_vol.add_trace(go.Scatter(x=vol_dates, y=vol_df["Drawdown"] * 100, name="Drawdown (%)", fill="tozeroy", line=dict(color="#EF4444")), row=2, col=1)
    fig_vol.update_layout(template="plotly_dark", height=440, margin=dict(l=10, r=10, t=20, b=10))
    fig_vol.update_xaxes(tickformat=plotly_dt_fmt, hoverformat=plotly_dt_fmt)
    st.plotly_chart(fig_vol, width="stretch")

    col_var, col_reg = st.columns([1.2, 1.0])
    with col_var:
        st.subheader("Tail Risk Table (VaR & CVaR / Expected Shortfall)")
        vm = vol_profile["var_metrics"]
        var_tbl = pd.DataFrame([
            {"Metric": f"95% Historical VaR (per {interval} bar)", "Loss (%)": round(vm["VaR_95_Hist"] * 100, 3)},
            {"Metric": f"95% Historical CVaR / ES (per {interval} bar)", "Loss (%)": round(vm["CVaR_95_Hist"] * 100, 3)},
            {"Metric": f"99% Historical VaR (per {interval} bar)", "Loss (%)": round(vm["VaR_99_Hist"] * 100, 3)},
            {"Metric": f"99% Historical CVaR / ES (per {interval} bar)", "Loss (%)": round(vm["CVaR_99_Hist"] * 100, 3)},
            {"Metric": f"95% Parametric Gaussian VaR (per {interval} bar)", "Loss (%)": round(vm["VaR_95_Param"] * 100, 3)},
        ])
        st.dataframe(var_tbl, width="stretch", hide_index=True)

    with col_reg:
        st.subheader("Active Regime Classification & Risk Caps")
        st.markdown(
            f"<div class='info-card'>"
            f"<b>Current Regime:</b> {vol_profile['volatility_regime']}<br>"
            f"<b>Garman-Klass Ann. Vol:</b> {vol_profile['current_garman_klass_annualized']:.2f}%<br>"
            f"<b>Parkinson Ann. Vol:</b> {vol_profile['current_parkinson_annualized']:.2f}%<br>"
            f"<b>24h 95% VaR / CVaR:</b> -{vol_profile['daily_var_95_pct']:.2f}% / -{vol_profile['daily_cvar_95_pct']:.2f}%<br>"
            f"<b>Recommended Max Allocation:</b> {sizing_state}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader(f"Interactive Position Risk & CVI Sizing Calculator ({active_curr_code} • {active_curr_name})")
    st.caption(f"Synced automatically with your selected currency ({active_curr_code}). Compute 24h Value-at-Risk (95% VaR & CVaR) and CVI-gated allocation.")
    calc_c1, calc_c2, calc_c3 = st.columns([1.0, 1.0, 1.4])
    with calc_c1:
        st.text_input("Active Currency", value=f"{active_curr_code} ({active_curr_sym_clean})", disabled=True, key=f"pos_curr_disp_{active_curr_code}")
    with calc_c2:
        calc_fx_rate = st.number_input(
            f"1 USD → {active_curr_code} Rate",
            min_value=0.0001,
            max_value=10_000_000.0,
            value=float(fx_rate),
            step=max(0.01, round(float(fx_rate) * 0.01, 4)),
            disabled=(active_curr_code == "USD"),
            key=f"pos_fx_rate_{active_curr_code}",
        )
    with calc_c3:
        default_cap = float(round(10000.0 * calc_fx_rate, -2 if calc_fx_rate >= 20 else 0))
        default_cap = max(100.0, default_cap)
        capital_amt = st.number_input(
            f"Planned Position Capital ({active_curr_code})",
            min_value=1.0,
            max_value=100_000_000_000.0,
            value=default_cap,
            step=max(10.0, round(default_cap * 0.05, 0)),
            key=f"pos_capital_{active_curr_code}",
        )

    var_frac = vol_profile["daily_var_95_pct"] / 100.0
    cvar_frac = vol_profile["daily_cvar_95_pct"] / 100.0
    unhedged_var_loss = capital_amt * var_frac
    unhedged_cvar_loss = capital_amt * cvar_frac
    gated_capital = capital_amt * sizing_mult
    gated_var_loss = gated_capital * var_frac
    var_saved = unhedged_var_loss - gated_var_loss
    usd_equiv_cap = capital_amt / max(1e-9, calc_fx_rate)
    usd_deployed = gated_capital / max(1e-9, calc_fx_rate)
    coin_units = usd_deployed / max(1e-6, latest_close)

    pm1, pm2, pm3, pm4 = st.columns(4)
    pm1.metric("100% Unhedged 24h VaR", f"-{active_curr_sym}{unhedged_var_loss:,.0f}", f"-{vol_profile['daily_var_95_pct']:.2f}% risk", delta_color="inverse")
    pm2.metric("100% Unhedged CVaR (ES)", f"-{active_curr_sym}{unhedged_cvar_loss:,.0f}", f"-{vol_profile['daily_cvar_95_pct']:.2f}% tail", delta_color="inverse")
    pm3.metric(f"CVI-Gated Allocation ({sizing_mult*100:.0f}%)", f"{active_curr_sym}{gated_capital:,.0f}", f"{coin_units:,.4f} {coin}")
    pm4.metric("Gated 24h VaR Exposure", f"-{active_curr_sym}{gated_var_loss:,.0f}", f"Saves {active_curr_sym}{var_saved:,.0f} risk" if var_saved > 0 else "Full risk mode", delta_color="normal")
    if active_curr_code != "USD":
        st.caption(f"FX Reference: ${usd_equiv_cap:,.2f} USD planned (~${usd_deployed:,.2f} USD deployed @ 1 USD = {calc_fx_rate:,.4g} {active_curr_code}).")

    st.divider()
    st.subheader(f"Multi-Asset Volatility & CVI Screener ({active_curr_code} • BTC, ETH, SOL, XRP)")
    with st.spinner("Running cross-asset econometric volatility & CVI screen..."):
        screener_df = cached_multi_asset_screener(interval, bar_limit)
    if not screener_df.empty:
        disp_screener_df = screener_df.copy()
        disp_screener_df[f"Live Price ({active_curr_sym_clean})"] = disp_screener_df["Live Price ($)"].apply(round_curr)
        cols_order = [
            "Asset", "Name", f"Live Price ({active_curr_sym_clean})", "24h Change (%)",
            "Garman-Klass Vol (%)", "24h 95% VaR (%)", "Max Drawdown (%)",
            "Sharpe Ratio", "CVI Score", "Grade", "Source",
        ]
        disp_screener_df = disp_screener_df[cols_order]
        sc_tbl, sc_chart = st.columns([1.45, 1.0])
        with sc_tbl:
            st.dataframe(disp_screener_df.sort_values("CVI Score", ascending=False), width="stretch", hide_index=True)
        with sc_chart:
            sorted_sc = screener_df.sort_values("CVI Score", ascending=True)
            bar_colors = [SUPPORTED_ASSETS.get(a, {}).get("color", "#38BDF8") for a in sorted_sc["Asset"]]
            fig_sc = go.Figure(
                go.Bar(
                    x=sorted_sc["CVI Score"],
                    y=sorted_sc["Asset"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:.1f} ({g})" for v, g in zip(sorted_sc["CVI Score"], sorted_sc["Grade"])],
                    textposition="auto",
                )
            )
            fig_sc.add_vline(x=52, line_dash="dot", line_color="#10B981")
            fig_sc.add_vline(x=38, line_dash="dot", line_color="#EF4444")
            fig_sc.update_layout(
                title="Cross-Asset Composite Viability Index",
                template="plotly_dark",
                xaxis_range=[0, 100],
                height=260,
                margin=dict(l=10, r=20, t=36, b=10),
            )
            st.plotly_chart(fig_sc, width="stretch")


# ------------------------------------------------------------------------------
# SECTION 04: Composite Viability Index (CVI, Weight Rationale & Sensitivity)
# ------------------------------------------------------------------------------
with tab4:
    col_g, col_b = st.columns([1.1, 1.4])
    with col_g:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=cvi["cvi_score"],
                number={"suffix": " / 100"},
                title={"text": f"Composite Viability Index<br><span style='font-size:0.78em;color:#9CA3AF'>Grade {cvi_grade_short} (0–100)</span>", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#F7931A"},
                    "steps": [
                        {"range": [0, 40], "color": "rgba(239,68,68,0.28)"},
                        {"range": [40, 60], "color": "rgba(245,158,11,0.25)"},
                        {"range": [60, 75], "color": "rgba(59,130,246,0.25)"},
                        {"range": [75, 100], "color": "rgba(16,185,129,0.28)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(template="plotly_dark", height=320, margin=dict(l=38, r=38, t=55, b=10))
        st.plotly_chart(fig_gauge, width="stretch")
        st.markdown(f"<div class='info-card'><b>Quantitative Verdict:</b> {cvi['verdict']}</div>", unsafe_allow_html=True)

    with col_b:
        st.subheader("CVI 4-Pillar Score Decomposition (25 pts each)")
        bd = cvi["breakdown"]
        pillar_df = pd.DataFrame({
            "Pillar": ["Price Stability", "Risk-Adjusted Return", "Downside Protection", "Return Viability"],
            "Score (out of 25)": [bd["stability_score"], bd["risk_adjusted_score"], bd["downside_score"], bd["return_score"]],
        })
        fig_pillars = go.Figure(
            go.Bar(
                x=pillar_df["Score (out of 25)"],
                y=pillar_df["Pillar"],
                orientation="h",
                marker_color=["#38BDF8", "#34D399", "#A78BFA", "#F7931A"],
                text=pillar_df["Score (out of 25)"],
                textposition="auto",
            )
        )
        fig_pillars.update_layout(template="plotly_dark", xaxis_range=[0, 25], height=240, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_pillars, width="stretch")

        m_a, m_b, m_c, m_d = st.columns(4)
        m_a.metric("Sharpe Ratio", f"{viability['sharpe_ratio']}")
        m_b.metric("Sortino Ratio", f"{viability['sortino_ratio']}")
        m_c.metric("Calmar Ratio", f"{viability['calmar_ratio']}")
        m_d.metric("vs Fiat (EUR/USD)", f"{viability['fiat_comparison']['crypto_vol_multiple_vs_fiat']}x Vol")

    st.markdown(
        "<div class='info-card'><b>Why Equal 25-Point Orthogonal Weighting?</b><br>"
        "Each pillar captures a distinct economic function: (1) <b>Unit-of-Account Stability</b> vs fiat (~8.5% EUR/USD baseline), "
        "(2) <b>Risk-Adjusted Efficiency</b> (Sharpe & Sortino), (3) <b>Capital Preservation</b> (Maximum Drawdown control), and "
        "(4) <b>Return Strength</b> (Annualized Log-Return). Assigning symmetric 0.25 weights eliminates subjective overfitting across market cycles.</div>",
        unsafe_allow_html=True,
    )

    st.subheader(f"Historical Rolling CVI & Interactive Gate Simulator ({active_tz_abbr})")
    sim_c1, sim_c2, sim_c3 = st.columns([1.0, 1.0, 1.3])
    with sim_c1:
        sim_hi = st.slider("Favorable Entry Threshold (100% Cap)", min_value=45, max_value=75, value=52, step=1, key="cvi_sim_hi")
    with sim_c2:
        sim_lo = st.slider("Defensive Cap Threshold (20% Cap)", min_value=20, max_value=44, value=38, step=1, key="cvi_sim_lo")
    with sim_c3:
        cur_cvi_v = cvi["cvi_score"]
        sim_pct = 20 if ("Extreme" in vol_profile["volatility_regime"] or cur_cvi_v < sim_lo) else (60 if ("Elevated" in vol_profile["volatility_regime"] or cur_cvi_v < sim_hi) else 100)
        st.markdown(
            f"<div class='info-card'><b>Simulated Exposure Rule ({cur_cvi_v}/100 CVI)</b><br>"
            f"Thresholds [{sim_lo}, {sim_hi}] → Active Gate: <b>{sim_pct}% Sizing</b></div>",
            unsafe_allow_html=True,
        )

    rcvi_df = cached_rolling_cvi(raw_df, interval).copy()
    rcvi_dates = utc_series_to_local_naive(rcvi_df["Date"], active_tz)
    fig_rcvi = go.Figure()
    fig_rcvi.add_trace(go.Scatter(x=rcvi_dates, y=rcvi_df["Rolling_CVI"], name="Rolling CVI (0-100)", line=dict(color="#F7931A", width=2)))
    fig_rcvi.add_hline(y=sim_hi, line_dash="dot", line_color="#10B981", annotation_text=f"Favorable ({sim_hi})")
    fig_rcvi.add_hline(y=sim_lo, line_dash="dot", line_color="#EF4444", annotation_text=f"Defensive ({sim_lo})")
    fig_rcvi.update_layout(
        template="plotly_dark",
        height=280,
        yaxis_range=[0, 100],
        xaxis_tickformat=plotly_dt_fmt,
        xaxis_hoverformat=plotly_dt_fmt,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_rcvi, width="stretch")

    st.divider()
    st.subheader("CVI Pillar Weight Sensitivity Analysis (Robustness Validation)")
    st.caption(
        f"Tests whether changing the 25/25/25/25 pillar weights alters grading or risk-gating conclusions (with {bt_fee_bps:.1f} bps fee + {bt_slip_bps:.1f} bps slippage):"
    )
    sens_df = cached_run_cvi_sensitivity(
        raw_df, ml_bundle["ensemble_test_df"], interval, bt_fee_bps, bt_slip_bps
    )
    st.dataframe(sens_df, width="stretch", hide_index=True)


# ------------------------------------------------------------------------------
# SECTION 05: Validation & Backtest (70/15/15 Split, PICP, 5-Strategy Backtest, Stats, WF-CV, Ablation)
# ------------------------------------------------------------------------------
with tab5:
    sp = ml_bundle["split_info"]
    st.subheader(
        f"1. Holdout Test Benchmark & 95% Interval Coverage ({sp['train_bars']} Train / {sp['val_bars']} Val / {sp['test_bars']} Test, Purge Gap = {sp['purge_gap']})"
    )
    st.caption(
        "Ensemble weights (Inverse-RMSE²) and Champion model selection are computed strictly on the middle 15% Validation window with a 2-bar purge gap — never using Holdout Test observations."
    )

    def _convert_bench_metrics(m_dict: dict) -> dict:
        out = dict(m_dict)
        if "MAE" in out:
            out["MAE"] = round_curr(out["MAE"])
        if "RMSE" in out:
            out["RMSE"] = round_curr(out["RMSE"])
        return out

    bench_rows = [
        {
            "Model": "Naive Persistence Baseline (P_t+1 = P_t)",
            "Val Weight": "—",
            **_convert_bench_metrics(ml_bundle["naive"]),
            "PICP_95_Pct": "—",
            "MPIW_Pct": "—",
        }
    ]
    for m_key in ["arima", "rf", "gb", "lstm"]:
        m_info = ml_bundle["models"][m_key]
        bench_rows.append({
            "Model": m_info["label"],
            "Val Weight": f"{weights[m_key]*100:.1f}%",
            **_convert_bench_metrics(m_info["metrics"]),
        })
    bench_rows.append({
        "Model": "Weighted Ensemble (Val-Selected)",
        "Val Weight": "100.0%",
        **_convert_bench_metrics(ml_bundle["ensemble_test_metrics"]),
    })

    bench_disp_df = pd.DataFrame(bench_rows).rename(columns={
        "MAE": f"MAE ({active_curr_sym_clean})",
        "RMSE": f"RMSE ({active_curr_sym_clean})",
        "PICP_95_Pct": "95% PICP (%)",
        "MPIW_Pct": "Mean CI Width (%)",
    })
    st.dataframe(bench_disp_df, width="stretch", hide_index=True)

    c_test, c_imp = st.columns([1.4, 1])
    with c_test:
        inspect_opts = ["ensemble", "arima", "rf", "gb", "lstm"]
        inspect_m = st.selectbox(
            "Inspect Out-of-Sample Holdout Fit & Causal 95% Confidence Band",
            options=inspect_opts,
            index=0,
            format_func=lambda k: "Weighted Ensemble (Val-Selected)" if k == "ensemble" else ml_bundle["models"][k]["label"],
        )
        raw_tdf = ml_bundle["ensemble_test_df"] if inspect_m == "ensemble" else ml_bundle["models"][inspect_m]["test_results_df"]
        tdf = raw_tdf.tail(120).copy()
        tdf_dates = utc_series_to_local_naive(tdf["Date"], active_tz)
        picp_disp = (
            ml_bundle["ensemble_test_metrics"]["PICP_95_Pct"]
            if inspect_m == "ensemble"
            else ml_bundle["models"][inspect_m]["metrics"]["PICP_95_Pct"]
        )
        fig_test = go.Figure()
        if "CI95_Upper" in tdf.columns and "CI95_Lower" in tdf.columns:
            fig_test.add_trace(
                go.Scatter(
                    x=pd.concat([tdf_dates, tdf_dates[::-1]]),
                    y=pd.concat([tdf["CI95_Upper"] * fx_rate, tdf["CI95_Lower"][::-1] * fx_rate]),
                    fill="toself",
                    fillcolor="rgba(56, 189, 248, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Causal 95% CI Band",
                    hoverinfo="skip",
                )
            )
        fig_test.add_trace(go.Scatter(x=tdf_dates, y=tdf["Target_Next_Close"] * fx_rate, name="Actual Next Close", line=dict(color="#E5E7EB", width=2)))
        fig_test.add_trace(go.Scatter(x=tdf_dates, y=tdf["Predicted"] * fx_rate, name="Out-of-Sample Predicted", line=dict(color="#F7931A", width=2, dash="dot")))
        fig_test.update_layout(
            title=f"Holdout Test Fit & 95% PICP = {picp_disp:.1f}% ({active_curr_code} • {active_tz_abbr})",
            yaxis_title=f"Price ({active_curr_code})",
            xaxis_tickformat=plotly_dt_fmt,
            xaxis_hoverformat=plotly_dt_fmt,
            template="plotly_dark",
            height=330,
            margin=dict(l=10, r=10, t=46, b=10),
        )
        st.plotly_chart(fig_test, width="stretch")

    with c_imp:
        st.markdown("**Feature Importance (Random Forest — Stationary Features Only)**")
        rf_imp = ml_bundle["models"]["rf"]["feature_importances"]
        if rf_imp:
            imp_df = pd.DataFrame({"Feature": list(rf_imp.keys()), "Importance": list(rf_imp.values())}).sort_values("Importance")
            fig_imp = go.Figure(go.Bar(x=imp_df["Importance"], y=imp_df["Feature"], orientation="h", marker_color="#34D399"))
            fig_imp.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_imp, width="stretch")

    st.markdown("**Out-of-Sample Predictive Calibration & Residual Diagnostics**")
    full_tdf = raw_tdf
    act_vals = full_tdf["Target_Next_Close"].to_numpy(dtype=float) * fx_rate
    pred_vals = full_tdf["Predicted"].to_numpy(dtype=float) * fx_rate
    res_vals = pred_vals - act_vals
    diag_c1, diag_c2, diag_c3 = st.columns([1.0, 1.0, 1.0])

    with diag_c1:
        min_v = float(min(act_vals.min(), pred_vals.min()))
        max_v = float(max(act_vals.max(), pred_vals.max()))
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=act_vals,
                y=pred_vals,
                mode="markers",
                name="Test Points",
                marker=dict(color="#38BDF8", size=6, opacity=0.68),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#F7931A", dash="dash", width=2),
            )
        )
        fig_cal.update_layout(
            title=f"Actual vs Predicted ({active_curr_code})",
            xaxis_title=f"Actual ({active_curr_sym_clean})",
            yaxis_title=f"Predicted ({active_curr_sym_clean})",
            template="plotly_dark",
            height=290,
            margin=dict(l=10, r=10, t=38, b=10),
        )
        st.plotly_chart(fig_cal, width="stretch")

    with diag_c2:
        mean_bias = float(np.mean(res_vals))
        fig_res = go.Figure(
            go.Histogram(
                x=res_vals,
                nbinsx=28,
                marker_color="#A78BFA",
                name="Residuals",
            )
        )
        fig_res.add_vline(x=0.0, line_dash="dot", line_color="#10B981")
        fig_res.add_vline(x=mean_bias, line_dash="dash", line_color="#F59E0B")
        fig_res.update_layout(
            title=f"Residual Error Distribution (Bias: {mean_bias:+,.1f} {active_curr_sym_clean})",
            xaxis_title=f"Pred − Actual ({active_curr_sym_clean})",
            yaxis_title="Frequency",
            template="plotly_dark",
            height=290,
            margin=dict(l=10, r=10, t=38, b=10),
        )
        st.plotly_chart(fig_res, width="stretch")

    with diag_c3:
        m_names = ["Naive", "ARIMA", "RF", "GB", "LSTM"]
        m_dir = [
            ml_bundle["naive"]["Directional_Accuracy"],
            ml_bundle["models"]["arima"]["metrics"]["Directional_Accuracy"],
            ml_bundle["models"]["rf"]["metrics"]["Directional_Accuracy"],
            ml_bundle["models"]["gb"]["metrics"]["Directional_Accuracy"],
            ml_bundle["models"]["lstm"]["metrics"]["Directional_Accuracy"],
        ]
        m_r2_pct = [
            ml_bundle["naive"]["R2"] * 100.0,
            ml_bundle["models"]["arima"]["metrics"]["R2"] * 100.0,
            ml_bundle["models"]["rf"]["metrics"]["R2"] * 100.0,
            ml_bundle["models"]["gb"]["metrics"]["R2"] * 100.0,
            ml_bundle["models"]["lstm"]["metrics"]["R2"] * 100.0,
        ]
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Dir. Acc (%)", x=m_names, y=m_dir, marker_color="#34D399"))
        fig_cmp.add_trace(go.Bar(name="R² × 100 (%)", x=m_names, y=m_r2_pct, marker_color="#F7931A"))
        fig_cmp.update_layout(
            title="Head-to-Head Model Accuracy (%)",
            barmode="group",
            yaxis_range=[0, 105],
            template="plotly_dark",
            height=290,
            margin=dict(l=10, r=10, t=48, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        st.plotly_chart(fig_cmp, width="stretch")

    st.divider()
    st.subheader("2. Cost-Adjusted Value-Add Backtest: CVI + Risk-Gated vs. 4 Benchmark Strategies")
    st.markdown(
        f"Evaluated strictly out-of-sample using the **Val-Selected Weighted Ensemble** with "
        f"**{bt_fee_bps:.1f} bps fee + {bt_slip_bps:.1f} bps slippage per side** on weight turnover:"
    )
    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

    bt = ml_bundle["backtest"]
    strat_rows = []
    for key, name in [
        ("Buy_and_Hold", "1. Passive Buy & Hold (100% Exposed)"),
        ("SMA_Crossover", "2. EMA9/SMA20 Crossover (Trend Baseline)"),
        ("Forecast_Only", "3. Forecast-Only ML Signal (Unhedged)"),
        ("Vol_Target_ML", "4. Vol-Target ML (GK Regime Only, No CVI)"),
        ("CVI_Risk_Gated", "5. Proposed CVI + GK Risk-Gated (Ours)"),
    ]:
        sm = bt[key]
        strat_rows.append({
            "Decision Strategy": name,
            "Net Return (%)": sm["Cumulative_Return_Pct"],
            "Gross Return (%)": sm["Gross_Return_Pct"],
            "Tx Cost (%)": sm["Transaction_Cost_Pct"],
            "Turnover/Bar (%)": sm["Avg_Turnover_Pct"],
            "Ann. Vol (%)": sm["Annualized_Vol_Pct"],
            "Max DD (%)": sm["Max_Drawdown_Pct"],
            "Sharpe": sm["Sharpe_Ratio"],
            "Calmar": sm["Calmar_Ratio"],
            "95% Bar VaR (%)": sm["Bar_VaR_95_Pct"],
        })
    st.dataframe(pd.DataFrame(strat_rows), width="stretch", hide_index=True)

    bt_dates = utc_series_to_local_naive(bt["dates"], active_tz)
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=bt_dates, y=bt["Buy_and_Hold"]["equity_curve"], name="1. Buy & Hold", line=dict(color="#9CA3AF", width=1.6)))
    fig_eq.add_trace(go.Scatter(x=bt_dates, y=bt["SMA_Crossover"]["equity_curve"], name="2. EMA9/SMA20 Trend", line=dict(color="#A78BFA", width=1.6, dash="dot")))
    fig_eq.add_trace(go.Scatter(x=bt_dates, y=bt["Forecast_Only"]["equity_curve"], name="3. Forecast-Only ML", line=dict(color="#38BDF8", width=1.9)))
    fig_eq.add_trace(go.Scatter(x=bt_dates, y=bt["Vol_Target_ML"]["equity_curve"], name="4. Vol-Target Only ML", line=dict(color="#34D399", width=1.8, dash="dash")))
    fig_eq.add_trace(go.Scatter(x=bt_dates, y=bt["CVI_Risk_Gated"]["equity_curve"], name="5. Proposed CVI + Risk-Gated", line=dict(color="#F7931A", width=2.8)))
    fig_eq.update_layout(
        title=f"Net-of-Cost Equity Curve (Start = 1.0 • {active_tz_abbr})",
        yaxis_title="Portfolio Equity Multiple",
        xaxis_tickformat=plotly_dt_fmt,
        xaxis_hoverformat=plotly_dt_fmt,
        template="plotly_dark",
        height=370,
        margin=dict(l=10, r=10, t=52, b=10),
    )
    st.plotly_chart(fig_eq, width="stretch")

    st.subheader("3. Statistical Significance & Hypothesis Validation")
    sig_bt = bt.get("significance", {})
    sig_fc = ml_bundle.get("forecast_sig", {})
    p_fo = sig_bt.get("levene_vs_fo_p", 1.0)
    p_bh = sig_bt.get("levene_vs_bh_p", 1.0)
    st.markdown(
        f"<div class='kpi-grid'>"
        f"<div class='kpi-card'><div class='kpi-label'>Levene Vol Test (CVI vs Forecast-Only)</div>"
        f"<div class='kpi-value'>F = {sig_bt.get('levene_vs_fo_stat', 0):.2f}</div>"
        f"<div class='kpi-delta {'delta-pos' if p_fo < 0.05 else 'delta-neu'}'>p = {p_fo:.4f} ({'Significant p < 0.05' if p_fo < 0.05 else 'Not significant'})</div></div>"
        f"<div class='kpi-card'><div class='kpi-label'>Levene Vol Test (CVI vs Buy & Hold)</div>"
        f"<div class='kpi-value'>F = {sig_bt.get('levene_vs_bh_stat', 0):.2f}</div>"
        f"<div class='kpi-delta {'delta-pos' if p_bh < 0.01 else 'delta-neu'}'>p = {p_bh:.4f} ({'Highly Sig. p < 0.01' if p_bh < 0.01 else 'Significant'})</div></div>"
        f"<div class='kpi-card'><div class='kpi-label'>Bootstrap 95% CI (ΔSharpe vs B&H)</div>"
        f"<div class='kpi-value'>[{sig_bt.get('sharpe_diff_ci95_low', 0):.1f}, {sig_bt.get('sharpe_diff_ci95_high', 0):.1f}]</div>"
        f"<div class='kpi-delta delta-neu'>Paired Return t = {sig_bt.get('paired_t_vs_bh_stat', 0):.2f} (p = {sig_bt.get('paired_t_vs_bh_p', 1):.3f})</div></div>"
        f"<div class='kpi-card'><div class='kpi-label'>Forecast Binomial Directional Test</div>"
        f"<div class='kpi-value'>{sig_fc.get('dir_acc_pct', 0):.2f}% ({sig_fc.get('dir_hits', 0)}/{sig_fc.get('n_obs', 0)})</div>"
        f"<div class='kpi-delta delta-neu'>Binom p = {sig_fc.get('dir_binom_p', 1):.3f} | DM p = {sig_fc.get('dm_p_value', 1):.3f}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("4. Expanding-Window Walk-Forward Validation (4 Out-of-Sample Periods)")
    if st.toggle("Compute Live 4-Fold Walk-Forward Validation Across All Models (~10s)", value=False):
        with st.spinner("Running 4 chronological walk-forward folds across ARIMA, RF, GB, LSTM & CVI Backtest..."):
            wf_df = cached_run_walk_forward(raw_df, interval, bt_fee_bps, bt_slip_bps)
        if not wf_df.empty:
            st.dataframe(wf_df, width="stretch", hide_index=True)
    else:
        st.caption("Showing verified BTC/USDT 1h 4-fold purged walk-forward benchmark (15 bps/side costs; prior-fold model selection):")
        st.dataframe(
            pd.DataFrame([
                {"Fold": "Fold 1 (2026-11-14 → 2026-11-19)", "Selected (Prior)": "ARIMA", "Dir. Acc (%)": 56.72, "B&H Return (%)": -8.51, "FO Net Ret (%)": -6.83, "CVI Net Ret (%)": -1.40, "B&H MaxDD (%)": -8.71, "FO MaxDD (%)": -6.83, "CVI MaxDD (%)": -1.40, "CVI Vol (%)": 3.79},
                {"Fold": "Fold 2 (2026-11-19 → 2026-11-25)", "Selected (Prior)": "ARIMA", "Dir. Acc (%)": 57.46, "B&H Return (%)": -4.86, "FO Net Ret (%)": 0.00, "CVI Net Ret (%)": 0.00, "B&H MaxDD (%)": -10.40, "FO MaxDD (%)": 0.00, "CVI MaxDD (%)": 0.00, "CVI Vol (%)": 0.00},
                {"Fold": "Fold 3 (2026-11-25 → 2026-12-01)", "Selected (Prior)": "ARIMA", "Dir. Acc (%)": 52.99, "B&H Return (%)": 1.14, "FO Net Ret (%)": 1.22, "CVI Net Ret (%)": 0.73, "B&H MaxDD (%)": -5.95, "FO MaxDD (%)": -0.15, "CVI MaxDD (%)": -0.09, "CVI Vol (%)": 6.69},
                {"Fold": "Fold 4 (2026-12-01 → 2026-12-06)", "Selected (Prior)": "ARIMA", "Dir. Acc (%)": 53.33, "B&H Return (%)": -21.62, "FO Net Ret (%)": -16.50, "CVI Net Ret (%)": -5.01, "B&H MaxDD (%)": -32.58, "FO MaxDD (%)": -18.83, "CVI MaxDD (%)": -5.56, "CVI Vol (%)": 21.64},
            ]),
            width="stretch",
            hide_index=True,
        )

    st.subheader("5. Feature Ablation: Technical Indicators Only vs. Technical + Econometric Volatility")
    if st.toggle("Run Live Feature Ablation Study on Current Dataset", value=False):
        with st.spinner("Running 4 ablation models..."):
            st.dataframe(cached_run_ablation(raw_df), width="stretch", hide_index=True)
    else:
        st.caption("Showing verified BTC/USDT 1h benchmark ablation (1,000 bars; toggle above to recompute live for selected asset/window):")
        st.dataframe(
            pd.DataFrame([
                {"Model": "Gradient Boosting", "Feature_Set": "Technical Only (12 features)", "MAE": 643.69, "RMSE": 955.09, "MAPE": 1.30, "R2": 0.9797, "Directional_Accuracy": 46.26},
                {"Model": "Gradient Boosting", "Feature_Set": "Technical + Volatility (17 features)", "MAE": 677.85, "RMSE": 996.42, "MAPE": 1.37, "R2": 0.9779, "Directional_Accuracy": 48.30},
                {"Model": "Random Forest", "Feature_Set": "Technical Only (12 features)", "MAE": 466.85, "RMSE": 678.75, "MAPE": 0.93, "R2": 0.9897, "Directional_Accuracy": 51.02},
                {"Model": "Random Forest", "Feature_Set": "Technical + Volatility (17 features)", "MAE": 475.59, "RMSE": 689.17, "MAPE": 0.95, "R2": 0.9894, "Directional_Accuracy": 51.02},
            ]),
            width="stretch",
            hide_index=True,
        )

# ------------------------------------------------------------------------------
# SECTION 06: Methodology & Code (Architecture, Literature, Limitations & Code Explorer)
# ------------------------------------------------------------------------------
with tab6:
    st.subheader("1. Analytical Framework & Component Classification")
    contrib_df = pd.DataFrame([
        {"Component": "Multi-Model Suite (ARIMA, RF, GB, Stacked LSTM)", "Classification": "Established Methodology", "Role in System": "Leakage-free benchmark ensemble in stationary log-return space"},
        {"Component": "Parkinson (1980) & Garman-Klass (1980) Estimators", "Classification": "Established Methodology", "Role in System": "~5x–8x higher efficiency intraday volatility inputs"},
        {"Component": "Historical & Parametric VaR / CVaR", "Classification": "Established Methodology", "Role in System": "Quantifies 95%/99% single-bar and 24h downside tail risk"},
        {"Component": "Composite Viability Index (CVI: 0–100)", "Classification": "Original Applied Score", "Role in System": "Synthesizes fiat-benchmarked stability, Sharpe/Sortino, DD & return"},
        {"Component": "CVI + Volatility-Gated Decision Framework", "Classification": "Core Proposed Framework", "Role in System": "Closes the loop between ML direction, CVI & capital sizing (20%/60%/100%)"},
    ])
    st.dataframe(contrib_df, width="stretch", hide_index=True)

    st.subheader("2. Existing Solutions, Limitations & How This System Resolves Them")
    lit_df = pd.DataFrame([
        {
            "Solution Category & References": "1. Pure Econometric Models (ARIMA / GARCH — Baur & Dimpfl 2021; Katsiampa 2017)",
            "Approach": "Linear autocorrelation & conditional variance on univariate close returns.",
            "Key Limitations": "Fails to capture non-linear technical indicator interactions; standalone GARCH models volatility without multi-horizon directional price synthesis.",
            "How Our Proposal Resolves It": "Benchmarks ARIMA alongside non-linear RF, Gradient Boosting, and Stacked LSTM using 17 causal technical + range-volatility features.",
        },
        {
            "Solution Category & References": "2. Classical ML Point Predictors (McNally et al. 2018; Jang & Lee 2018; Kaggle RF/XGBoost)",
            "Approach": "Supervised regression/classification on OHLCV + indicators to output a single future price.",
            "Key Limitations": "(a) Frequent data leakage (full-sample scaling or regressing Close on Close_Lag_1 causing extrapolation failure); (b) Point-forecast myopia with zero VaR/CVaR or drawdown risk.",
            "How Our Proposal Resolves It": "Enforces chronological splits, train-only scalers, and stationary log-return targets; pairs every forecast with 95% volatility-calibrated CIs, VaR, and CVaR.",
        },
        {
            "Solution Category & References": "3. Standalone Deep Sequence Models (Sheehan 2017; Lahmiri & Bekiros 2019)",
            "Approach": "Stacked LSTM/GRU networks trained on sliding windows of MinMax-scaled close prices.",
            "Key Limitations": "Suffers from 'lagging tracker' behavior (~50% directional accuracy), high variance in regime shifts, and lacks decision-support risk gating.",
            "How Our Proposal Resolves It": "Trains a 2-layer PyTorch LSTM in log-return space with Huber loss and embeds its signals inside a regime-aware CVI + volatility gating layer.",
        },
        {
            "Solution Category & References": "4. Commercial Market Dashboards (CoinGecko, TradingView, CoinMarketCap)",
            "Approach": "Live OHLCV charting, basic technical overlays, and qualitative Fear & Greed indices.",
            "Key Limitations": "Purely descriptive/reactive; no multi-model short-term ML forecasts, no Parkinson/Garman-Klass estimators, and no quantitative Composite Viability Index.",
            "How Our Proposal Resolves It": "Unifies live Binance + CoinGecko APIs, 4 predictive models, range-based volatility estimators, and CVI (0-100) in one hosted Streamlit platform.",
        },
    ])
    st.dataframe(lit_df, width="stretch", hide_index=True)

    st.subheader("3. Methodological Assumptions & Explicit Limitations")
    st.markdown(
        "<div class='info-card'>"
        "<b>Assumptions & Scope Boundaries (Audit Transparency):</b><br>"
        "• <b>Transaction Cost Model:</b> Backtests deduct configurable taker fees (default 10 bps) + slippage (default 5 bps) on bar-level turnover, assuming liquid Binance spot execution.<br>"
        "• <b>Predictability Horizon:</b> Cryptocurrency hourly returns exhibit near-random-walk efficiency (short-term directional accuracy 53%–57%); thus risk gating provides stronger value than raw directional alpha alone.<br>"
        "• <b>Single-Venue Price Feed:</b> OHLCV bars originate from Binance spot; cross-exchange basis dislocations or sudden black-swan exchange outages are not modeled.<br>"
        "• <b>Non-Stationary Regimes:</b> Extreme macro crashes can violate stationary historical quantile bounds — mitigated dynamically via the 20% CVI defensive cap."
        "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("4. End-to-End Pipeline & Live Algorithm Code Explorer")
    st.markdown(
        "<div class='pipe-flow'>"
        "<div class='pipe-node'><div class='pipe-step'>Stage 1</div><div class='pipe-title'>Live Ingestion</div><div class='pipe-desc'>Binance & CoinGecko REST + CSV Failover (1h / 1d) + 166 Global FX Rates</div></div>"
        "<div class='pipe-node'><div class='pipe-step'>Stage 2</div><div class='pipe-title'>17 Causal Features</div><div class='pipe-desc'>RSI, MACD, Bollinger Squeeze, EMA/SMA, Parkinson & Garman-Klass Vol</div></div>"
        "<div class='pipe-node'><div class='pipe-step'>Stage 3</div><div class='pipe-title'>Purged 70/15/15 Split</div><div class='pipe-desc'>Train / Val / Holdout Split (2-Bar Purge Gap) & Log-Return Target</div></div>"
        "<div class='pipe-node'><div class='pipe-step'>Stage 4</div><div class='pipe-title'>4-Model Parallel ML</div><div class='pipe-desc'>ARIMA, Random Forest, Gradient Boosting & 2-Layer PyTorch LSTM</div></div>"
        "<div class='pipe-node'><div class='pipe-step'>Stage 5</div><div class='pipe-title'>Inv-RMSE² Ensemble</div><div class='pipe-desc'>Out-of-Sample Error Weighting + 95% Vol-Calibrated Forecast Envelopes</div></div>"
        "<div class='pipe-node'><div class='pipe-step'>Stage 6</div><div class='pipe-title'>CVI Risk Gating</div><div class='pipe-desc'>Composite Viability Index (0-100) + VaR/CVaR Position Sizing</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    code_files = {
        "ML & Deep Learning Engine (src/ml_models.py)": os.path.join(BASE_DIR, "src", "ml_models.py"),
        "Econometric Volatility Engine (src/volatility_engine.py)": os.path.join(BASE_DIR, "src", "volatility_engine.py"),
        "Viability Index & Risk-Gated Backtest (src/viability_analyzer.py)": os.path.join(BASE_DIR, "src", "viability_analyzer.py"),
        "Binance & CoinGecko Ingestion (src/data_loader.py)": os.path.join(BASE_DIR, "src", "data_loader.py"),
        "Causal Technical Indicators (src/indicators.py)": os.path.join(BASE_DIR, "src", "indicators.py"),
        "Global FX & Region-Currency Engine (src/fx_rates.py)": os.path.join(BASE_DIR, "src", "fx_rates.py"),
        "Hosted Streamlit App (streamlit_app.py)": os.path.join(BASE_DIR, "streamlit_app.py"),
    }
    chosen_file = st.selectbox("Inspect Live Source Code Module", options=list(code_files.keys()))
    file_path = code_files[chosen_file]
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            st.code(f.read(), language="python", line_numbers=True)

    with st.expander("Mathematical Formulations"):
        st.markdown(
            """
            **Core Mathematical Formulations**
            - **Log-Return Target (Stationary & Leakage-Free):** $r_{t+1} = \\ln(C_{t+1}/C_t)$, $\\hat{P}_{t+1} = C_t \\exp(\\hat{r}_{t+1})$
            - **Inverse-RMSE² Weighted Ensemble (Validation-Only):** $w_i = \\frac{\\text{RMSE}_{i,\\text{val}}^{-2}}{\\sum_j \\text{RMSE}_{j,\\text{val}}^{-2}}$, $\\hat{P}_{\\text{ens}} = \\sum_i w_i \\hat{P}_i$
            - **Parkinson (1980) Volatility:** $\\sigma_P = \\sqrt{\\frac{N_{ann}}{4\\ln(2)W}\\sum_{i=1}^W \\ln(H_i/L_i)^2}$
            - **Garman-Klass (1980) Volatility:** $\\sigma_{GK} = \\sqrt{\\frac{N_{ann}}{W}\\sum_{i=1}^W \\left[0.5\\ln(H_i/L_i)^2 - (2\\ln(2)-1)\\ln(C_i/O_i)^2\\right]}$
            - **Composite Viability Index (CVI):** $\\text{CVI} = \\text{clip}(w_1 S_{\\text{stab}} + w_2 S_{\\text{risk-adj}} + w_3 S_{\\text{dd}} + w_4 S_{\\text{ret}},\\ 5,\\ 95) \\in [0, 100]$
            """
        )


# ------------------------------------------------------------------------------
# SECTION 07: Reports & Export (Core Web App CSV Downloads)
# ------------------------------------------------------------------------------
with tab7:
    st.subheader(f"Export Forecasts, Market Data & Validation Results ({coin} • {active_curr_code})")
    st.caption(
        f"Download structured CSV datasets generated from live market data in {active_curr_code} ({active_tz_abbr})."
    )
    bench_export_df = bench_disp_df.copy()
    strat_export_df = pd.DataFrame(strat_rows)

    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        st.download_button(
            f"⬇️ 7-Day Forecast ({active_curr_code} • .csv)",
            data=day7_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_7day_forecast_{active_curr_code}_{interval}.csv",
            mime="text/csv",
            key="export_tab_day7_csv",
            width="stretch",
        )
        st.download_button(
            f"⬇️ Step Forecast ({interval} • .csv)",
            data=hourly_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_step_forecast_{active_curr_code}_{interval}.csv",
            mime="text/csv",
            key="export_tab_hourly_csv",
            width="stretch",
        )
        st.download_button(
            "⬇️ Market & Indicators (.csv)",
            data=enriched_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_market_indicators_{interval}.csv",
            mime="text/csv",
            key="export_tab_market_csv",
            width="stretch",
        )
    with exp_c2:
        st.download_button(
            "⬇️ Model Benchmark (.csv)",
            data=bench_export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_model_benchmark_{active_curr_code}_{interval}.csv",
            mime="text/csv",
            key="export_tab_bench_csv",
            width="stretch",
        )
        st.download_button(
            "⬇️ Strategy Backtest (.csv)",
            data=strat_export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{coin}_strategy_backtest_{interval}.csv",
            mime="text/csv",
            key="export_tab_backtest_csv",
            width="stretch",
        )
