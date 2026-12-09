"""
Machine Learning, Deep Sequence, and Econometric Price Prediction Engine
Implements zero-leakage feature engineering, chronological walk-forward evaluation,
and high-speed multi-step forecasting for short-term cryptocurrency prices.

Supported Models (Aligned with Dissertation Proposal):
1. ARIMA          - AutoRegressive Integrated Moving Average (statsmodels ARIMA)
2. Random Forest  - Ensemble Bagging Regressor (scikit-learn)
3. Gradient Boost - Sequential Boosting Regressor (scikit-learn)
4. Stacked LSTM   - Deep Sequence Neural Network (PyTorch 2-layer LSTM)

Zero Data-Leakage Guarantees:
- Strictly chronological train/test partitioning (no random shuffling).
- Feature & target scalers fitted strictly on training partition only.
- Stationary scale-invariant features + log-return target formulation
  prevents non-stationary price-level extrapolation failure.
"""

from datetime import timedelta
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats as scipy_stats
from statsmodels.tsa.arima.model import ARIMA

from src.indicators import enrich_with_indicators

try:
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


TECHNICAL_ONLY_FEATURES = [
    "LogReturn_Lag_1", "LogReturn_Lag_2", "LogReturn_Lag_3", "LogReturn_Lag_5", "LogReturn_Lag_7",
    "Price_vs_SMA20", "EMA_Spread", "RSI_14", "BB_PctB", "MACD_Norm", "MACD_Hist_Norm", "Volume_Ratio",
]

VOLATILITY_FEATURES = [
    "BB_Bandwidth", "ATR_Pct", "HL_Range_Pct", "RealizedVol_24", "ParkinsonVol_24",
]

FULL_FEATURE_COLS = TECHNICAL_ONLY_FEATURES + VOLATILITY_FEATURES


def build_feature_matrix(df, feature_subset=None):
    """
    Constructs a strictly causal, scale-invariant feature matrix from OHLCV data.
    Target: next-bar log return r_{t+1} = ln(Close_{t+1} / Close_t).
    """
    df = enrich_with_indicators(df)

    for lag in [1, 2, 3, 5, 7]:
        df[f"LogReturn_Lag_{lag}"] = df["LogReturn"].shift(lag)

    df["Target_Next_Close"] = df["Close"].shift(-1)
    df["Target_Next_LogReturn"] = np.log(df["Target_Next_Close"] / (df["Close"] + 1e-9))

    feature_cols = list(feature_subset) if feature_subset is not None else list(FULL_FEATURE_COLS)
    clean_df = df.dropna(subset=feature_cols + ["Target_Next_Close", "Target_Next_LogReturn"]).reset_index(drop=True)
    return clean_df, feature_cols


def _ema_array(arr, span):
    """Fast NumPy EMA matching pandas ewm(span=span, adjust=False).mean()."""
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _compute_latest_features_fast(highs, lows, closes, vols, feature_cols):
    """
    Computes the latest causal feature row directly from trailing NumPy OHLCV arrays
    (avoiding DataFrame allocations inside multi-step recursive loops).
    """
    c = closes
    h = highs
    l = lows
    v = vols
    n = len(c)

    log_ret = np.zeros(n, dtype=float)
    log_ret[1:] = np.log(c[1:] / (c[:-1] + 1e-9))

    sma20 = float(np.mean(c[-20:]))
    std20 = float(np.std(c[-20:], ddof=1))
    bb_up = sma20 + 2.0 * std20
    bb_lo = sma20 - 2.0 * std20

    ema9 = _ema_array(c, 9)[-1]
    ema21 = _ema_array(c, 21)[-1]
    ema12 = _ema_array(c, 12)
    ema26 = _ema_array(c, 26)
    macd_arr = ema12 - ema26
    macd_sig = _ema_array(macd_arr, 9)[-1]
    macd_val = macd_arr[-1]
    macd_hist = macd_val - macd_sig

    # Wilder's RSI(14) on trailing window
    period = 14
    delta = np.diff(c)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = float(np.mean(gain[:period]))
    al = float(np.mean(loss[:period]))
    for i in range(period, len(delta)):
        ag = (ag * (period - 1) + gain[i]) / period
        al = (al * (period - 1) + loss[i]) / period
    rsi14 = 100.0 - (100.0 / (1.0 + ag / (al + 1e-9)))

    # ATR(14)
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr14 = float(np.mean(tr[-14:]))

    vol_ma20 = float(np.mean(v[-20:]))
    hl_sq = np.log(h[-24:] / (l[-24:] + 1e-9)) ** 2

    feat_map = {
        "LogReturn_Lag_1": float(log_ret[-2]),
        "LogReturn_Lag_2": float(log_ret[-3]),
        "LogReturn_Lag_3": float(log_ret[-4]),
        "LogReturn_Lag_5": float(log_ret[-6]),
        "LogReturn_Lag_7": float(log_ret[-8]),
        "Price_vs_SMA20": float((c[-1] - sma20) / (sma20 + 1e-9)),
        "EMA_Spread": float((ema9 - ema21) / (c[-1] + 1e-9)),
        "RSI_14": float(rsi14),
        "BB_PctB": float((c[-1] - bb_lo) / ((bb_up - bb_lo) + 1e-9)),
        "BB_Bandwidth": float((bb_up - bb_lo) / (sma20 + 1e-9)),
        "MACD_Norm": float(macd_val / (c[-1] + 1e-9)),
        "MACD_Hist_Norm": float(macd_hist / (c[-1] + 1e-9)),
        "ATR_Pct": float(atr14 / (c[-1] + 1e-9)),
        "Volume_Ratio": float(v[-1] / (vol_ma20 + 1e-9)),
        "HL_Range_Pct": float((h[-1] - l[-1]) / (c[-1] + 1e-9)),
        "RealizedVol_24": float(np.std(log_ret[-24:], ddof=1)),
        "ParkinsonVol_24": float(np.sqrt(np.mean(hl_sq) / (4.0 * np.log(2.0)))),
    }
    return np.array([[feat_map[col] for col in feature_cols]], dtype=float)


def evaluate_predictions(y_true, y_pred, y_prev):
    """
    Computes standard academic and financial evaluation metrics:
    - MAE ($), RMSE ($), MAPE (%), R2 Score, Directional Accuracy (%)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_prev = np.asarray(y_prev, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100.0
    r2 = r2_score(y_true, y_pred)

    actual_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    dir_acc = np.mean(actual_dir == pred_dir) * 100.0

    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "MAPE": round(float(mape), 2),
        "R2": round(float(r2), 4),
        "Directional_Accuracy": round(float(dir_acc), 2),
    }


def evaluate_naive_baseline(raw_df, test_split=0.15):
    """
    Evaluates the Naive Random-Walk Persistence Baseline (P_hat_{t+1} = P_t)
    for price errors (MAE, RMSE, MAPE, R2), and prior-bar momentum persistence
    (sign(Close_t - Close_{t-1})) for directional accuracy.
    """
    clean_df, _ = build_feature_matrix(raw_df)
    split_idx = int(len(clean_df) * (1.0 - test_split))
    test_df = clean_df.iloc[split_idx:].copy().reset_index(drop=True)

    y_true = test_df["Target_Next_Close"].values
    y_prev = test_df["Close"].values
    y_pred = y_prev.copy()
    metrics = evaluate_predictions(y_true, y_pred, y_prev)

    actual_dir = np.sign(y_true - y_prev)
    prev_dir = np.sign(test_df["LogReturn"].values)
    metrics["Directional_Accuracy"] = round(float(np.mean(actual_dir == prev_dir) * 100.0), 2)
    return metrics


def compute_forecast_significance(y_true, y_pred_model, y_prev):
    """
    Runs statistical hypothesis tests on out-of-sample forecast quality vs Naive Random Walk:
    - Diebold-Mariano paired test on squared errors (L_naive - L_model > 0 favors model)
    - Exact Binomial test on directional hits vs 50% coin-flip null hypothesis
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred_model, dtype=float)
    y0 = np.asarray(y_prev, dtype=float)
    n = len(yt)
    if n < 10:
        return {}

    se_naive = (yt - y0) ** 2
    se_model = (yt - yp) ** 2
    d_loss = se_naive - se_model
    dm_stat, dm_p = scipy_stats.ttest_rel(se_naive, se_model)

    actual_dir = np.sign(yt - y0)
    pred_dir = np.sign(yp - y0)
    hits = int(np.sum(actual_dir == pred_dir))
    binom_res = scipy_stats.binomtest(hits, n=n, p=0.5, alternative="greater")

    return {
        "n_obs": n,
        "dir_hits": hits,
        "dir_acc_pct": round(hits / n * 100.0, 2),
        "dir_binom_p": round(float(binom_res.pvalue), 4),
        "dm_t_stat": round(float(dm_stat), 3) if not np.isnan(dm_stat) else 0.0,
        "dm_p_value": round(float(dm_p), 4) if not np.isnan(dm_p) else 1.0,
        "mean_sq_err_reduction": round(float(np.mean(d_loss)), 2),
    }


def evaluate_prediction_intervals(test_results_df, seed_rmse=None):
    """
    Constructs strictly causal 1-step-ahead 95% confidence intervals [CI95_Lower, CI95_Upper]
    for out-of-sample predictions using prior realized residuals floored by prior volatility
    (seeded from prior validation RMSE to eliminate any test-set peeking), and measures:
    - PICP_95_Pct: Empirical Prediction Interval Coverage Probability (target ~95%)
    - MPIW_Pct: Mean Prediction Interval Width as % of spot Close
    - Calibration_Status: Quantitative calibration verdict
    """
    df_out = test_results_df.copy().reset_index(drop=True)
    y_true = df_out["Target_Next_Close"].to_numpy(dtype=float)
    y_pred = df_out["Predicted"].to_numpy(dtype=float)
    y_prev = df_out["Close"].to_numpy(dtype=float)
    n = len(df_out)
    if n < 5:
        df_out["CI95_Lower"] = y_pred
        df_out["CI95_Upper"] = y_pred
        return df_out, {"PICP_95_Pct": 0.0, "MPIW_Pct": 0.0, "Calibration_Status": "Insufficient Bars"}

    prior_rets = np.log(y_prev[1:] / (y_prev[:-1] + 1e-9))
    init_ret_std = float(np.std(prior_rets[: min(24, len(prior_rets))], ddof=1)) if len(prior_rets) > 2 else 0.01
    seed_sigma = float(seed_rmse) if (seed_rmse is not None and seed_rmse > 0) else float(np.mean(y_prev) * init_ret_std)

    lowers = np.empty(n, dtype=float)
    uppers = np.empty(n, dtype=float)
    realized_errs = []

    for i in range(n):
        if len(realized_errs) >= 12:
            win_errs = np.asarray(realized_errs[-48:], dtype=float)
            emp_rmse = float(np.sqrt(np.mean(win_errs ** 2)))
            sigma_i = 0.75 * emp_rmse + 0.25 * seed_sigma
        else:
            sigma_i = seed_sigma
        # Causal floor from prior bar moves (no future bars accessed)
        if i >= 10:
            hist_ret = np.log(y_prev[max(1, i - 48) : i + 1] / (y_prev[max(0, i - 49) : i] + 1e-9))
            ret_floor = float(np.std(hist_ret, ddof=1)) * y_prev[i]
            sigma_i = max(sigma_i, ret_floor)

        margin = 1.96 * sigma_i
        lowers[i] = max(1.0, y_pred[i] - margin)
        uppers[i] = y_pred[i] + margin
        # Observe true error strictly AFTER interval is emitted
        realized_errs.append(float(y_true[i] - y_pred[i]))

    inside = (y_true >= lowers) & (y_true <= uppers)
    picp = float(np.mean(inside) * 100.0)
    mpiw = float(np.mean((uppers - lowers) / (y_prev + 1e-9)) * 100.0)
    if 90.0 <= picp <= 98.5:
        status = "Calibrated (~95%)"
    elif picp > 98.5:
        status = "Conservative (Wide)"
    else:
        status = "Under-Covered"

    df_out["CI95_Lower"] = np.round(lowers, 2)
    df_out["CI95_Upper"] = np.round(uppers, 2)
    return df_out, {
        "PICP_95_Pct": round(picp, 2),
        "MPIW_Pct": round(mpiw, 2),
        "Calibration_Status": status,
    }


if TORCH_AVAILABLE:
    class _StackedLSTMNet(nn.Module):
        """2-layer Stacked LSTM sequence regressor with dropout regularization."""
        def __init__(self, input_size, hidden_size=32, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)


def _create_sequences(X, y, seq_len):
    """Creates strictly causal sliding windows [t - seq_len + 1 .. t] -> y[t]."""
    Xs, ys = [], []
    for i in range(seq_len - 1, len(X)):
        Xs.append(X[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class CryptoPredictor:
    """
    Unified predictor supporting ARIMA, Random Forest, Gradient Boosting, and Stacked LSTM
    with strict chronological splitting, zero data leakage, and multi-step forecasting.
    """

    MODEL_LABELS = {
        "arima": "ARIMA (Econometric)",
        "ar": "ARIMA (Econometric)",
        "rf": "Random Forest Regressor",
        "gb": "Gradient Boosting Regressor",
        "lstm": "Stacked LSTM (PyTorch)",
        "mlp": "Multi-Layer Perceptron (MLP)",
    }

    def __init__(self, model_type="rf", seq_len=24, feature_subset=None):
        self.model_type = model_type.lower()
        if self.model_type == "ar":
            self.model_type = "arima"
        self.seq_len = seq_len
        self.feature_subset = feature_subset
        self.scaler = StandardScaler()
        self.y_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.feature_cols = []
        self.model = None
        self.arima_order = (1, 0, 1)
        self.test_metrics = {}
        self.feature_importances = {}
        self.test_results_df = None
        self.train_history_losses = []

    def _init_sklearn_model(self):
        if self.model_type == "rf":
            return RandomForestRegressor(
                n_estimators=80, max_depth=7, min_samples_leaf=5, random_state=42, n_jobs=1
            )
        elif self.model_type == "gb":
            return GradientBoostingRegressor(
                n_estimators=80, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=42
            )
        else:
            return MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", max_iter=200, random_state=42)

    def _fit_arima(self, train_returns):
        """Fits fast low-order ARIMA(1,0,1) on stationary log-returns with (1,0,0) fallback."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order in [(1, 0, 1), (1, 0, 0)]:
                try:
                    fit = ARIMA(train_returns, order=order).fit()
                    self.arima_order = order
                    return fit
                except Exception:
                    continue
        raise RuntimeError("ARIMA fitting failed on training returns.")

    def _fit_lstm(self, X_train_scaled, y_train_ret):
        """Trains a 2-layer PyTorch Stacked LSTM with fast batching."""
        torch.manual_seed(42)
        np.random.seed(42)

        y_scaled = self.y_scaler.fit_transform(y_train_ret.reshape(-1, 1)).ravel()
        seq_len = min(self.seq_len, max(6, len(X_train_scaled) // 8))
        self.seq_len = seq_len

        X_seq, y_seq = _create_sequences(X_train_scaled, y_scaled, seq_len)
        X_t = torch.from_numpy(X_seq)
        y_t = torch.from_numpy(y_seq)

        net = _StackedLSTMNet(input_size=X_train_scaled.shape[1], hidden_size=16, num_layers=2, dropout=0.15)
        optimizer = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
        criterion = nn.SmoothL1Loss()

        self.train_history_losses = []
        batch_size = 256
        n_samples = len(X_t)
        net.train()
        for _ in range(5):
            epoch_loss = 0.0
            for start in range(0, n_samples, batch_size):
                xb = X_t[start : start + batch_size]
                yb = y_t[start : start + batch_size]
                optimizer.zero_grad()
                pred = net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.item()) * len(xb)
            self.train_history_losses.append(round(epoch_loss / max(1, n_samples), 6))

        net.eval()
        return net

    def train_and_evaluate(self, raw_df, test_split=0.15, purge_gap=2):
        """
        Trains model on strictly chronological train partition with explicit purge gap
        to guarantee Target_Next_Close never overlaps test_df's first Close observation.
        """
        clean_df, feature_cols = build_feature_matrix(raw_df, feature_subset=self.feature_subset)
        n = len(clean_df)
        split_idx = int(n * (1.0 - test_split))
        return self.evaluate_on_split(clean_df, feature_cols, split_idx, n, purge_gap=purge_gap)

    def evaluate_on_split(self, clean_df, feature_cols, split_idx, test_end_idx, purge_gap=2):
        """
        Evaluates model chronologically on clean_df[split_idx:test_end_idx] after training
        exclusively on clean_df[:split_idx - purge_gap] (zero target/boundary overlap).
        """
        self.feature_cols = feature_cols
        train_end = max(30, int(split_idx) - int(purge_gap))
        train_df = clean_df.iloc[:train_end].copy()
        test_df = clean_df.iloc[split_idx:test_end_idx].copy().reset_index(drop=True)

        y_test_true = test_df["Target_Next_Close"].values
        y_prev = test_df["Close"].values

        if self.model_type == "arima":
            train_ret = train_df["Target_Next_LogReturn"].values
            base_fit = self._fit_arima(train_ret)
            self.model = base_fit

            full_ret = clean_df["Target_Next_LogReturn"].iloc[:test_end_idx].values
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                filtered = ARIMA(full_ret, order=self.arima_order).filter(base_fit.params)
                preds_ret = np.asarray(filtered.fittedvalues[split_idx:test_end_idx], dtype=float)

            pred_returns = np.clip(preds_ret, -0.10, 0.10)
            y_pred = y_prev * np.exp(pred_returns)
            self.test_metrics = evaluate_predictions(y_test_true, y_pred, y_prev)
            test_df["Predicted"] = y_pred
            test_df["Predicted_LogReturn"] = pred_returns
            self.test_results_df = test_df[["Date", "Close", "Target_Next_Close", "Predicted", "Predicted_LogReturn"]]
            return self.test_metrics

        X_train = train_df[feature_cols].values
        y_train_ret = train_df["Target_Next_LogReturn"].values
        X_test = test_df[feature_cols].values

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        if self.model_type == "lstm" and TORCH_AVAILABLE:
            self.model = self._fit_lstm(X_train_scaled, y_train_ret)
            tail_raw = clean_df.iloc[max(0, split_idx - (self.seq_len - 1)) : split_idx][feature_cols].values
            tail_scaled = self.scaler.transform(tail_raw)
            combined_X = np.vstack([tail_scaled, X_test_scaled])
            dummy_y = np.zeros(len(combined_X), dtype=np.float32)
            X_test_seq, _ = _create_sequences(combined_X, dummy_y, self.seq_len)

            with torch.no_grad():
                pred_scaled = self.model(torch.from_numpy(X_test_seq)).numpy()
            pred_returns = self.y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
        else:
            self.model = self._init_sklearn_model()
            if self.model_type == "mlp" or (self.model_type == "lstm" and not TORCH_AVAILABLE):
                y_train_scaled = self.y_scaler.fit_transform(y_train_ret.reshape(-1, 1)).ravel()
                self.model.fit(X_train_scaled, y_train_scaled)
                pred_scaled = self.model.predict(X_test_scaled)
                pred_returns = self.y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
            else:
                self.model.fit(X_train_scaled, y_train_ret)
                pred_returns = self.model.predict(X_test_scaled)

        pred_returns = np.clip(np.asarray(pred_returns, dtype=float), -0.10, 0.10)
        y_pred = y_prev * np.exp(pred_returns)
        self.test_metrics = evaluate_predictions(y_test_true, y_pred, y_prev)

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            sorted_idx = np.argsort(importances)[::-1]
            self.feature_importances = {
                feature_cols[i]: round(float(importances[i]), 4) for i in sorted_idx[:10]
            }

        test_df["Predicted"] = y_pred
        test_df["Predicted_LogReturn"] = pred_returns
        self.test_results_df = test_df[["Date", "Close", "Target_Next_Close", "Predicted", "Predicted_LogReturn"]]
        return self.test_metrics

    def forecast_future(self, raw_df, forecast_days=7, forecast_steps=None, interval="1d"):
        """
        Generates fast NumPy-accelerated recursive multi-step forecasts with
        volatility-calibrated 95% confidence bounds.
        """
        steps = int(forecast_steps if forecast_steps is not None else forecast_days)
        is_hourly = str(interval).lower() == "1h"
        step_delta = timedelta(hours=1) if is_hourly else timedelta(days=1)
        dt_fmt = "%Y-%m-%d %H:%M" if is_hourly else "%Y-%m-%d"

        last_date = pd.to_datetime(raw_df["Date"].iloc[-1])
        last_close = float(raw_df["Close"].iloc[-1])

        tail_len = max(120, self.seq_len + 70)
        tail_df = raw_df.tail(tail_len).reset_index(drop=True)
        close_arr = tail_df["Close"].to_numpy(dtype=float)
        high_arr = tail_df["High"].to_numpy(dtype=float)
        low_arr = tail_df["Low"].to_numpy(dtype=float)
        vol_arr = tail_df["Volume"].to_numpy(dtype=float)

        recent_rets = np.log(close_arr[1:] / (close_arr[:-1] + 1e-9))
        recent_ret_std = float(np.std(recent_rets[-48:], ddof=1)) if len(recent_rets) >= 48 else 0.01
        if np.isnan(recent_ret_std) or recent_ret_std <= 0:
            recent_ret_std = 0.008 if is_hourly else 0.03
        rmse = self.test_metrics.get("RMSE", last_close * recent_ret_std)
        max_step_ret = min(0.06, 2.5 * recent_ret_std)

        arima_rets = None
        if self.model_type == "arima" and self.model is not None:
            full_log_rets = np.log(raw_df["Close"].to_numpy(dtype=float)[1:] / (raw_df["Close"].to_numpy(dtype=float)[:-1] + 1e-9))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    full_fit = ARIMA(full_log_rets, order=self.arima_order).filter(self.model.params)
                    arima_rets = np.asarray(full_fit.forecast(steps=steps), dtype=float)
                except Exception:
                    arima_rets = np.zeros(steps, dtype=float)

        # For LSTM, seed initial sliding sequence window cleanly once
        lstm_seq_buf = None
        if self.model_type == "lstm" and TORCH_AVAILABLE:
            enriched_tail, _ = build_feature_matrix(tail_df, feature_subset=self.feature_cols)
            if len(enriched_tail) >= self.seq_len:
                lstm_seq_buf = self.scaler.transform(enriched_tail[self.feature_cols].tail(self.seq_len).values)

        future_records = []
        avg_vol = float(np.mean(vol_arr[-12:]))
        vol_spread = max(0.002, recent_ret_std)

        for step in range(1, steps + 1):
            next_date = last_date + step_delta * step

            if self.model_type == "arima":
                pred_ret = float(arima_rets[step - 1])
            else:
                latest_feats = _compute_latest_features_fast(high_arr, low_arr, close_arr, vol_arr, self.feature_cols)
                scaled_x = self.scaler.transform(latest_feats)

                if self.model_type == "lstm" and TORCH_AVAILABLE and lstm_seq_buf is not None:
                    lstm_seq_buf = np.vstack([lstm_seq_buf[1:], scaled_x]) if step > 1 else lstm_seq_buf
                    x_tensor = torch.from_numpy(lstm_seq_buf.astype(np.float32)).unsqueeze(0)
                    with torch.no_grad():
                        scaled_pred = self.model(x_tensor).numpy()
                    pred_ret = float(self.y_scaler.inverse_transform(scaled_pred.reshape(-1, 1))[0][0])
                elif self.model_type == "mlp" or (self.model_type == "lstm" and not TORCH_AVAILABLE):
                    scaled_pred = self.model.predict(scaled_x)
                    pred_ret = float(self.y_scaler.inverse_transform(scaled_pred.reshape(-1, 1))[0][0])
                elif self.model_type == "rf":
                    # Direct tree-list average avoids sklearn Parallel dispatch overhead on single-row steps
                    pred_ret = float(np.mean([est.predict(scaled_x)[0] for est in self.model.estimators_]))
                else:
                    pred_ret = float(self.model.predict(scaled_x)[0])

            pred_ret = float(np.clip(pred_ret, -max_step_ret, max_step_ret))
            if self.model_type != "arima":
                pred_ret *= float(0.90 ** (step - 1))

            prev_price = float(close_arr[-1])
            pred_price = prev_price * float(np.exp(pred_ret))

            sigma_price = max(rmse, prev_price * recent_ret_std)
            margin = 1.96 * sigma_price * np.sqrt(step)
            lower_bound = max(1.0, pred_price - margin)
            upper_bound = pred_price + margin

            future_records.append({
                "date": next_date.strftime(dt_fmt),
                "forecast_price": round(pred_price, 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "predicted_return_pct": round((np.exp(pred_ret) - 1.0) * 100.0, 4),
            })

            # Slide NumPy buffers in place (keep fixed length tail_len)
            new_h = max(prev_price, pred_price) * (1.0 + vol_spread * 0.5)
            new_l = min(prev_price, pred_price) * (1.0 - vol_spread * 0.5)
            close_arr = np.append(close_arr[1:], pred_price)
            high_arr = np.append(high_arr[1:], new_h)
            low_arr = np.append(low_arr[1:], new_l)
            vol_arr = np.append(vol_arr[1:], avg_vol)

        return future_records


def run_volatility_ablation(raw_df, test_split=0.15):
    """
    Ablation Experiment: Measures the impact of adding Econometric Volatility features
    to Technical-Only indicators across Random Forest and Gradient Boosting.
    """
    rows = []
    for m_type, label in [("rf", "Random Forest"), ("gb", "Gradient Boosting")]:
        p_tech = CryptoPredictor(model_type=m_type, feature_subset=TECHNICAL_ONLY_FEATURES)
        m_tech = p_tech.train_and_evaluate(raw_df, test_split=test_split)

        p_full = CryptoPredictor(model_type=m_type, feature_subset=FULL_FEATURE_COLS)
        m_full = p_full.train_and_evaluate(raw_df, test_split=test_split)

        rows.append({
            "Model": label,
            "Feature_Set": "Technical Only (12 features)",
            **m_tech,
        })
        rows.append({
            "Model": label,
            "Feature_Set": "Technical + Volatility (17 features)",
            **m_full,
        })
    return pd.DataFrame(rows)


def run_train_val_test_pipeline(raw_df, interval="1h", forecast_steps=168, purge_gap=2):
    """
    Leakage-Free 3-Way Chronological Split (70% Train / 15% Validation / 15% Holdout Test):
      - Stage A (Train 0..70% -> Validation 70..85%): Selects Champion model & computes
        Inverse-RMSE^2 Ensemble Weights strictly on Validation (ZERO test-set peeking).
      - Stage B (Purged Train+Val 0..85%-gap -> Untouched Holdout Test 85..100%): Evaluates
        individual models, Validation-weighted Ensemble, causal 95% PICP prediction interval
        coverage, and statistical significance strictly once on the locked Holdout Test slice.
    """
    from concurrent.futures import ThreadPoolExecutor

    clean_df, feature_cols = build_feature_matrix(raw_df)
    n = len(clean_df)
    val_idx = int(n * 0.70)
    test_idx = int(n * 0.85)
    seq_len = 24 if str(interval).lower() == "1h" else 14
    min_7d_steps = 168 if str(interval).lower() == "1h" else 7
    compute_steps = max(int(forecast_steps), min_7d_steps)

    model_specs = [
        ("arima", "ARIMA (Econometric)"),
        ("rf", "Random Forest Regressor"),
        ("gb", "Gradient Boosting Regressor"),
        ("lstm", "Stacked LSTM (PyTorch)" if TORCH_AVAILABLE else "Stacked LSTM (MLP Fallback)"),
    ]

    # Stage A: Validation pass (0..70%-gap trains -> 70..85% validates)
    def _run_val(mk):
        p = CryptoPredictor(model_type=mk, seq_len=seq_len)
        vm = p.evaluate_on_split(clean_df, feature_cols, val_idx, max(val_idx + 10, test_idx - purge_gap), purge_gap=purge_gap)
        return mk, vm

    val_metrics = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for mk, vm in pool.map(lambda s: _run_val(s[0]), model_specs):
            val_metrics[mk] = vm

    inv_sq_val = {k: 1.0 / max(1e-6, val_metrics[k]["RMSE"] ** 2) for k in val_metrics}
    tot_val_w = sum(inv_sq_val.values())
    model_weights = {k: round(inv_sq_val[k] / tot_val_w, 4) for k in val_metrics}
    best_key = min(val_metrics.keys(), key=lambda k: val_metrics[k]["RMSE"])

    # Stage B: Locked Holdout Test + Forward Forecast
    def _run_test(mk, ml):
        p = CryptoPredictor(model_type=mk, seq_len=seq_len)
        tm = p.evaluate_on_split(clean_df, feature_cols, test_idx, n, purge_gap=purge_gap)
        tdf_cov, cov_stats = evaluate_prediction_intervals(p.test_results_df, seed_rmse=val_metrics[mk]["RMSE"])
        full_fc = p.forecast_future(raw_df, forecast_steps=compute_steps, interval=interval)
        return mk, {
            "label": ml,
            "val_metrics": val_metrics[mk],
            "metrics": {**tm, "PICP_95_Pct": cov_stats["PICP_95_Pct"], "MPIW_Pct": cov_stats["MPIW_Pct"]},
            "interval_stats": cov_stats,
            "feature_importances": p.feature_importances,
            "test_results_df": tdf_cov,
            "forecast_7d": full_fc[:min_7d_steps],
            "forecast": full_fc[:forecast_steps],
            "arima_order": p.arima_order if mk == "arima" else None,
        }

    results = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_test, mk, ml) for mk, ml in model_specs]
        for fut in futs:
            mk, data = fut.result()
            results[mk] = data

    # Compute Val-Weighted Ensemble directly on Holdout Test
    ref_df = results[best_key]["test_results_df"].copy()
    ens_preds = sum(model_weights[mk] * results[mk]["test_results_df"]["Predicted"].to_numpy(dtype=float) for mk in results)
    ens_true = ref_df["Target_Next_Close"].to_numpy(dtype=float)
    ens_prev = ref_df["Close"].to_numpy(dtype=float)
    ens_metrics = evaluate_predictions(ens_true, ens_preds, ens_prev)

    ens_df = ref_df[["Date", "Close", "Target_Next_Close"]].copy()
    ens_df["Predicted"] = np.round(ens_preds, 2)
    ens_df["Predicted_LogReturn"] = np.log(ens_preds / (ens_prev + 1e-9))
    val_seed_ens = sum(model_weights[mk] * val_metrics[mk]["RMSE"] for mk in results)
    ens_df_cov, ens_cov = evaluate_prediction_intervals(ens_df, seed_rmse=val_seed_ens)

    ensemble_7d = []
    for i in range(min_7d_steps):
        w_price = sum(model_weights[k] * results[k]["forecast_7d"][i]["forecast_price"] for k in results)
        ref_pt = results["arima"]["forecast_7d"][i]
        ensemble_7d.append({"date": ref_pt["date"], "forecast_price": round(float(w_price), 2)})

    return {
        "models": results,
        "val_metrics": val_metrics,
        "model_weights": model_weights,
        "best_key": best_key,
        "ensemble_test_metrics": {**ens_metrics, "PICP_95_Pct": ens_cov["PICP_95_Pct"], "MPIW_Pct": ens_cov["MPIW_Pct"]},
        "ensemble_test_df": ens_df_cov,
        "ensemble_7d": ensemble_7d,
        "split_info": {
            "total_clean_bars": n,
            "train_bars": max(30, val_idx - purge_gap),
            "val_bars": max(10, (test_idx - purge_gap) - val_idx),
            "test_bars": n - test_idx,
            "purge_gap": purge_gap,
        },
    }


def run_walk_forward_validation(raw_df, interval="1h", n_splits=4, fee_bps=10.0, slippage_bps=5.0, purge_gap=2):
    """
    Expanding-window chronological walk-forward validation across n_splits distinct
    out-of-sample test windows with purge gaps and prior-fold champion selection
    (zero forward-looking selection bias).
    """
    from concurrent.futures import ThreadPoolExecutor
    from src.viability_analyzer import run_cvi_risk_gated_backtest

    clean_df, feature_cols = build_feature_matrix(raw_df)
    n = len(clean_df)
    if n < 300:
        return pd.DataFrame()

    seq_len = 24 if str(interval).lower() == "1h" else 14
    min_train = int(n * 0.45)
    fold_size = max(40, (n - min_train) // n_splits)

    def _fit_fold_model(mk, s_idx, e_idx):
        pred_obj = CryptoPredictor(model_type=mk, seq_len=seq_len)
        m = pred_obj.evaluate_on_split(clean_df, feature_cols, s_idx, e_idx, purge_gap=purge_gap)
        return mk, m, pred_obj.test_results_df

    rows = []
    # Fold 0 uses initial ARIMA prior; each subsequent fold selects model using strictly prior fold OOS RMSE
    active_model_key = "arima"
    for k in range(n_splits):
        split_idx = min_train + k * fold_size
        end_idx = n if k == n_splits - 1 else min(n, split_idx + fold_size)
        if end_idx - split_idx < 30:
            continue

        fold_metrics = {}
        fold_preds = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_fit_fold_model, mk, split_idx, end_idx) for mk in ["arima", "rf", "gb", "lstm"]]
            for fut in futs:
                mk, fm, fdf = fut.result()
                fold_metrics[mk] = fm
                fold_preds[mk] = fdf

        chosen_k = active_model_key
        bm = fold_metrics[chosen_k]
        bt = run_cvi_risk_gated_backtest(
            raw_df, fold_preds[chosen_k], interval=interval, fee_bps=fee_bps, slippage_bps=slippage_bps
        )
        # Update selector strictly AFTER current fold completes for use in next fold
        active_model_key = min(fold_metrics.keys(), key=lambda mk: fold_metrics[mk]["RMSE"])

        bh_m = bt["Buy_and_Hold"]
        fo_m = bt["Forecast_Only"]
        cvi_m = bt["CVI_Risk_Gated"]

        start_d = str(clean_df["Date"].iloc[split_idx])[:10]
        end_d = str(clean_df["Date"].iloc[end_idx - 1])[:10]

        rows.append({
            "Fold": f"Fold {k + 1} ({start_d} → {end_d})",
            "Bars": end_idx - split_idx,
            "Selected (Prior)": chosen_k.upper(),
            "Dir. Acc (%)": bm["Directional_Accuracy"],
            "B&H Return (%)": bh_m["Cumulative_Return_Pct"],
            "FO Net Ret (%)": fo_m["Cumulative_Return_Pct"],
            "CVI Net Ret (%)": cvi_m["Cumulative_Return_Pct"],
            "B&H MaxDD (%)": bh_m["Max_Drawdown_Pct"],
            "FO MaxDD (%)": fo_m["Max_Drawdown_Pct"],
            "CVI MaxDD (%)": cvi_m["Max_Drawdown_Pct"],
            "FO Vol (%)": fo_m["Annualized_Vol_Pct"],
            "CVI Vol (%)": cvi_m["Annualized_Vol_Pct"],
        })
    return pd.DataFrame(rows)
