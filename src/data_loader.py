"""
Data Ingestion and Preprocessing Pipeline
Fetches live and historical cryptocurrency OHLCV market data from Binance and
CoinGecko public REST APIs with automated local CSV caching and offline fallback.
Supports both hourly ('1h') short-term forecasting and daily ('1d') horizons.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

# Default base directory for persistent caching
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Mapping of supported asset symbols to Binance tickers, CoinGecko IDs, and display metadata
SUPPORTED_ASSETS = {
    "BTC": {"symbol": "BTCUSDT", "coingecko_id": "bitcoin", "name": "Bitcoin", "color": "#f7931a"},
    "ETH": {"symbol": "ETHUSDT", "coingecko_id": "ethereum", "name": "Ethereum", "color": "#627eea"},
    "SOL": {"symbol": "SOLUSDT", "coingecko_id": "solana", "name": "Solana", "color": "#14f195"},
    "XRP": {"symbol": "XRPUSDT", "coingecko_id": "ripple", "name": "Ripple", "color": "#23292f"},
}

# Primary global market-data endpoint (works on cloud hosts like Streamlit Cloud) + standard endpoint
BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]
BINANCE_TICKER_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/ticker/24hr",
    "https://api.binance.com/api/v3/ticker/24hr",
]
COINGECKO_BASE = "https://api.coingecko.com/api/v3"


def _parse_binance_klines(raw_data, interval="1d"):
    """Parse raw Binance kline arrays into a normalized OHLCV DataFrame."""
    fmt = "%Y-%m-%d %H:%M:%S" if interval != "1d" else "%Y-%m-%d"
    records = []
    for item in raw_data:
        open_time = datetime.fromtimestamp(item[0] / 1000.0, tz=timezone.utc)
        records.append({
            "Date": open_time.strftime(fmt),
            "Open": float(item[1]),
            "High": float(item[2]),
            "Low": float(item[3]),
            "Close": float(item[4]),
            "Volume": float(item[5]),
            "QuoteVolume": float(item[7]),
        })
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values(by="Date").reset_index(drop=True)
    return df


def fetch_binance_klines(symbol="BTCUSDT", interval="1d", limit=1000):
    """
    Fetch historical candlestick (OHLCV) records from Binance Public REST API.
    Automatically paginates when limit > 1000 and fails over across Binance mirrors.
    """
    headers = {"User-Agent": "CurrencyAnalyser/3.0"}
    last_error = None

    for url in BINANCE_ENDPOINTS:
        try:
            all_rows = []
            remaining = int(limit)
            end_time = None

            while remaining > 0:
                batch_limit = min(remaining, 1000)
                params = {"symbol": symbol, "interval": interval, "limit": batch_limit}
                if end_time is not None:
                    params["endTime"] = end_time

                response = requests.get(url, params=params, headers=headers, timeout=4)
                response.raise_for_status()
                batch = response.json()
                if not batch:
                    break

                all_rows = batch + all_rows
                remaining -= len(batch)
                if len(batch) < batch_limit:
                    break
                end_time = int(batch[0][0]) - 1

            if all_rows:
                return _parse_binance_klines(all_rows, interval=interval)
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"All Binance endpoints failed: {last_error}")


def fetch_binance_24h_ticker(symbol="BTCUSDT"):
    """Fetch live 24h market ticker stats from Binance."""
    headers = {"User-Agent": "CurrencyAnalyser/3.0"}
    for url in BINANCE_TICKER_ENDPOINTS:
        try:
            resp = requests.get(url, params={"symbol": symbol}, headers=headers, timeout=3)
            resp.raise_for_status()
            d = resp.json()
            return {
                "last_price": float(d["lastPrice"]),
                "price_change_pct": float(d["priceChangePercent"]),
                "high_24h": float(d["highPrice"]),
                "low_24h": float(d["lowPrice"]),
                "volume_24h": float(d["volume"]),
                "quote_volume_24h": float(d["quoteVolume"]),
                "source": "Binance",
            }
        except Exception:
            continue
    return None


def fetch_coingecko_market_overview(coin="BTC"):
    """
    Fetch live fundamental & market-cap snapshot from CoinGecko Public REST API.
    Returns market cap, 24h volume, 24h price change, and circulating supply.
    """
    asset = SUPPORTED_ASSETS.get(coin.upper(), SUPPORTED_ASSETS["BTC"])
    cg_id = asset["coingecko_id"]
    headers = {"User-Agent": "CurrencyAnalyser/3.0"}

    try:
        url = f"{COINGECKO_BASE}/coins/markets"
        params = {
            "vs_currency": "usd",
            "ids": cg_id,
            "order": "market_cap_desc",
            "per_page": 1,
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "1h,24h,7d",
        }
        resp = requests.get(url, params=params, headers=headers, timeout=3)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return None
        row = rows[0]
        return {
            "coingecko_id": cg_id,
            "price_usd": float(row.get("current_price") or 0.0),
            "market_cap_usd": float(row.get("market_cap") or 0.0),
            "volume_24h_usd": float(row.get("total_volume") or 0.0),
            "change_1h_pct": float(row.get("price_change_percentage_1h_in_currency") or 0.0),
            "change_24h_pct": float(row.get("price_change_percentage_24h") or 0.0),
            "change_7d_pct": float(row.get("price_change_percentage_7d_in_currency") or 0.0),
            "circulating_supply": float(row.get("circulating_supply") or 0.0),
            "ath_usd": float(row.get("ath") or 0.0),
            "source": "CoinGecko",
        }
    except Exception:
        return None


def fetch_coingecko_ohlcv(coin="BTC", interval="1h", limit=1000):
    """
    Fetch historical market chart from CoinGecko and resample into OHLCV bars.
    Serves as an automatic live API failover when Binance is unavailable.
    CoinGecko automatically provides hourly granularity for days in [2, 90].
    """
    asset = SUPPORTED_ASSETS.get(coin.upper(), SUPPORTED_ASSETS["BTC"])
    cg_id = asset["coingecko_id"]
    headers = {"User-Agent": "CurrencyAnalyser/3.0"}

    if interval == "1h":
        days = min(90, max(7, int(np.ceil(limit / 24)) + 1))
        freq = "1h"
    else:
        days = min(365, max(30, int(limit)))
        freq = "1D"

    url = f"{COINGECKO_BASE}/coins/{cg_id}/market_chart"
    params = {"vs_currency": "usd", "days": days}
    resp = requests.get(url, params=params, headers=headers, timeout=12)
    resp.raise_for_status()
    payload = resp.json()

    prices = pd.DataFrame(payload.get("prices", []), columns=["ts", "price"])
    volumes = pd.DataFrame(payload.get("total_volumes", []), columns=["ts", "volume"])
    if prices.empty:
        raise ValueError("CoinGecko returned empty price history.")

    prices["Date"] = pd.to_datetime(prices["ts"], unit="ms")
    volumes["Date"] = pd.to_datetime(volumes["ts"], unit="ms")

    p_series = prices.set_index("Date")["price"].sort_index()
    v_series = volumes.set_index("Date")["volume"].sort_index()

    ohlc = p_series.resample(freq).ohlc().dropna()
    vol = v_series.resample(freq).mean().reindex(ohlc.index).ffill().fillna(0.0)

    df = pd.DataFrame({
        "Date": ohlc.index,
        "Open": ohlc["open"].astype(float),
        "High": ohlc["high"].astype(float),
        "Low": ohlc["low"].astype(float),
        "Close": ohlc["close"].astype(float),
        "Volume": (vol / (ohlc["close"] + 1e-9)).astype(float),
        "QuoteVolume": vol.astype(float),
    }).reset_index(drop=True)

    if len(df) > limit:
        df = df.iloc[-limit:].reset_index(drop=True)
    return df


def generate_synthetic_historical_data(asset="BTC", days=500, interval="1d"):
    """
    Generates a realistic geometric Brownian motion series as an emergency fallback
    if neither remote APIs nor local cache are accessible.
    """
    np.random.seed(42 if asset == "BTC" else 101)
    base_price = 65000.0 if asset == "BTC" else (2800.0 if asset == "ETH" else 140.0)
    step_delta = timedelta(hours=1) if interval == "1h" else timedelta(days=1)
    step_vol = 0.035 / np.sqrt(24.0) if interval == "1h" else 0.035
    mu = 0.0005 / 24.0 if interval == "1h" else 0.0005
    fmt = "%Y-%m-%d %H:%M:%S" if interval == "1h" else "%Y-%m-%d"

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    dates = [now - step_delta * i for i in reversed(range(days))]
    prices = [base_price]
    for _ in range(1, days):
        ret = np.random.normal(mu, step_vol)
        prices.append(max(1.0, prices[-1] * np.exp(ret)))

    noise_scale = 0.005 if interval == "1h" else 0.015
    records = []
    for d, p in zip(dates, prices):
        noise_h = abs(np.random.normal(0, noise_scale))
        noise_l = abs(np.random.normal(0, noise_scale))
        high_p = p * (1 + noise_h)
        low_p = p * (1 - noise_l)
        open_p = p * (1 + np.random.normal(0, noise_scale * 0.4))
        vol = float(np.random.uniform(500, 3500) if interval == "1h" else np.random.uniform(5000, 25000) * (p / 1000.0))
        records.append({
            "Date": d.strftime(fmt),
            "Open": round(open_p, 2),
            "High": round(high_p, 2),
            "Low": round(low_p, 2),
            "Close": round(p, 2),
            "Volume": round(vol, 2),
            "QuoteVolume": round(vol * p, 2),
        })

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def _cache_path(coin, interval):
    suffix = "historical" if interval == "1d" else f"historical_{interval}"
    return os.path.join(DATA_DIR, f"{coin.upper()}_{suffix}.csv")


def load_crypto_data_with_meta(coin="BTC", refresh=False, limit=1000, interval="1d"):
    """
    Primary multi-source data loader returning (DataFrame, metadata_dict).
    Order of precedence when refresh=True or cache missing/stale:
      1. Binance Public REST API (data-api.binance.vision / api.binance.com)
      2. CoinGecko Public REST API (live failover)
      3. Local CSV cache
      4. Synthetic GBM fallback
    Also attempts to attach live CoinGecko market overview metrics.
    """
    coin = coin.upper()
    interval = interval.lower()
    asset_meta = SUPPORTED_ASSETS.get(coin, SUPPORTED_ASSETS["BTC"])
    cache_file = _cache_path(coin, interval)

    meta = {
        "coin": coin,
        "interval": interval,
        "source": "Local CSV Cache",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "fetched_at_iso": datetime.now(timezone.utc).isoformat(),
        "coingecko_overview": None,
        "binance_ticker": None,
    }

    if not refresh and os.path.exists(cache_file):
        try:
            file_age_sec = time.time() - os.path.getmtime(cache_file)
            df = pd.read_csv(cache_file)
            df["Date"] = pd.to_datetime(df["Date"])
            if len(df) > 50 and len(df) >= min(limit, 200):
                # Attach cached metadata timestamp; avoid blocking HTTP calls on instant cache boot
                meta["source"] = "Local CSV Cache (Live-Synced)" if file_age_sec < 900 else "Local CSV Cache"
                meta["fetched_at_iso"] = datetime.fromtimestamp(os.path.getmtime(cache_file), tz=timezone.utc).isoformat()
                return df.tail(limit).reset_index(drop=True), meta
        except Exception:
            pass

    # 1. Try Binance REST API + CoinGecko Overview concurrently for fast live refresh
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_klines = pool.submit(fetch_binance_klines, asset_meta["symbol"], interval, limit)
            fut_ticker = pool.submit(fetch_binance_24h_ticker, asset_meta["symbol"])
            fut_cg = pool.submit(fetch_coingecko_market_overview, coin)
            df = fut_klines.result()
            meta["binance_ticker"] = fut_ticker.result()
            meta["coingecko_overview"] = fut_cg.result()

        df.to_csv(cache_file, index=False)
        meta["source"] = "Binance Live REST API"
        return df, meta
    except Exception:
        pass

    # 2. Failover to CoinGecko REST API
    try:
        df = fetch_coingecko_ohlcv(coin=coin, interval=interval, limit=limit)
        df.to_csv(cache_file, index=False)
        meta["source"] = "CoinGecko Live REST API (Failover)"
        meta["coingecko_overview"] = fetch_coingecko_market_overview(coin)
        return df, meta
    except Exception:
        pass

    # 3. Fallback to Local CSV cache
    if os.path.exists(cache_file):
        try:
            df = pd.read_csv(cache_file)
            df["Date"] = pd.to_datetime(df["Date"])
            meta["source"] = "Local CSV Cache (Offline Fallback)"
            return df, meta
        except Exception:
            pass

    # 4. Final fallback: Synthetic series
    df = generate_synthetic_historical_data(asset=coin, days=limit, interval=interval)
    df.to_csv(cache_file, index=False)
    meta["source"] = "Synthetic GBM Fallback (Offline)"
    return df, meta


def load_crypto_data(coin="BTC", refresh=False, limit=1000, interval="1d"):
    """Backward-compatible data loader returning only the OHLCV DataFrame."""
    df, _ = load_crypto_data_with_meta(coin=coin, refresh=refresh, limit=limit, interval=interval)
    return df


def prepare_return_series(df):
    """
    Appends logarithmic returns and simple percentage returns to the dataset.
    Formula: r_t = ln(Close_t / Close_{t-1})
    """
    df = df.copy()
    df["SimpleReturn"] = df["Close"].pct_change()
    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))
    df = df.dropna().reset_index(drop=True)
    return df
