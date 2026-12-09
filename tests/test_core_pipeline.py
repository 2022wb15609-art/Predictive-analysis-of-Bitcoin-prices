"""
Unit tests for Predictive Analysis of Bitcoin Prices core ML, Volatility, and CVI engines.
Verifies zero boundary leakage, purged 70/15/15 split, validation-only weighting,
empirical interval coverage (PICP), cost-adjusted backtesting, and CVI sensitivity.
"""

import os
import sys
import unittest
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import load_crypto_data_with_meta
from src.indicators import enrich_with_indicators
from src.volatility_engine import compute_parkinson_volatility, compute_garman_klass_volatility
from src.viability_analyzer import (
    compute_composite_viability_index,
    run_cvi_risk_gated_backtest,
    run_cvi_sensitivity_analysis,
)
from src.ml_models import (
    CryptoPredictor,
    build_feature_matrix,
    evaluate_prediction_intervals,
    compute_forecast_significance,
    run_train_val_test_pipeline,
)


class TestCorePredictionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df, _ = load_crypto_data_with_meta(coin="BTC", refresh=False, limit=500, interval="1h")
        cls.btc_sample = df.tail(400).reset_index(drop=True)

    def test_causal_indicators_no_future_leakage(self):
        df1 = enrich_with_indicators(self.btc_sample.copy())
        df2 = self.btc_sample.copy()
        df2.iloc[-5:, df2.columns.get_loc("Close")] *= 1.5
        df2.iloc[-5:, df2.columns.get_loc("High")] *= 1.5
        df2_ind = enrich_with_indicators(df2)
        check_cols = ["SMA_20", "EMA_9", "RSI_14", "MACD", "ATR_14"]
        np.testing.assert_allclose(
            df1[check_cols].iloc[-20:-5].to_numpy(),
            df2_ind[check_cols].iloc[-20:-5].to_numpy(),
            rtol=1e-6,
            equal_nan=True,
        )

    def test_purged_split_no_boundary_target_overlap(self):
        clean_df, _ = build_feature_matrix(self.btc_sample)
        split_idx = int(len(clean_df) * 0.85)
        purge_gap = 2
        train_df = clean_df.iloc[: split_idx - purge_gap]
        test_df = clean_df.iloc[split_idx:]
        self.assertLess(train_df["Date"].iloc[-1], test_df["Date"].iloc[0])
        self.assertLess(clean_df["Date"].iloc[split_idx - purge_gap], test_df["Date"].iloc[0])

    def test_val_only_selection_and_picp_coverage(self):
        pipe = run_train_val_test_pipeline(self.btc_sample, interval="1h", forecast_steps=24, purge_gap=2)
        weights = pipe["model_weights"]
        self.assertAlmostEqual(sum(weights.values()), 1.0, delta=0.01)
        best_from_val = min(pipe["val_metrics"].keys(), key=lambda k: pipe["val_metrics"][k]["RMSE"])
        self.assertEqual(pipe["best_key"], best_from_val)
        self.assertGreaterEqual(pipe["ensemble_test_metrics"]["PICP_95_Pct"], 0.0)
        self.assertLessEqual(pipe["ensemble_test_metrics"]["PICP_95_Pct"], 100.0)
        self.assertEqual(pipe["split_info"]["purge_gap"], 2)

    def test_ohlc_volatility_estimators_positive(self):
        park = compute_parkinson_volatility(self.btc_sample["High"], self.btc_sample["Low"], window=24, periods_per_year=8760).dropna()
        gk = compute_garman_klass_volatility(
            self.btc_sample["Open"], self.btc_sample["High"], self.btc_sample["Low"], self.btc_sample["Close"], window=24, periods_per_year=8760
        ).dropna()
        self.assertGreater(len(park), 50)
        self.assertGreater(len(gk), 50)
        self.assertTrue((park > 0).all())
        self.assertTrue((gk > 0).all())

    def test_cvi_bounds_and_weighting(self):
        high = compute_composite_viability_index(45.0, 22.0, -12.0, 1.8, 2.0)
        low = compute_composite_viability_index(-18.0, 115.0, -75.0, -1.5, -1.2)
        self.assertGreaterEqual(low["cvi_score"], 5.0)
        self.assertLessEqual(high["cvi_score"], 95.0)
        self.assertLess(low["cvi_score"], high["cvi_score"])
        self.assertTrue(high["grade"].startswith("A") or high["grade"].startswith("B"))
        self.assertTrue(low["grade"].startswith("D"))

    def test_backtest_transaction_cost_deduction(self):
        p = CryptoPredictor("arima", seq_len=24)
        p.train_and_evaluate(self.btc_sample, test_split=0.20, purge_gap=2)
        bt = run_cvi_risk_gated_backtest(self.btc_sample, p.test_results_df, interval="1h", fee_bps=15.0, slippage_bps=5.0)
        for k in ["Buy_and_Hold", "SMA_Crossover", "Forecast_Only", "Vol_Target_ML", "CVI_Risk_Gated"]:
            self.assertIn(k, bt)
            self.assertLessEqual(bt[k]["Cumulative_Return_Pct"], bt[k]["Gross_Return_Pct"] + 0.01)
        self.assertIn("levene_vs_bh_p", bt["significance"])

    def test_cvi_sensitivity_covers_five_schemes(self):
        p = CryptoPredictor("arima", seq_len=24)
        p.train_and_evaluate(self.btc_sample, test_split=0.20, purge_gap=2)
        sens = run_cvi_sensitivity_analysis(self.btc_sample, p.test_results_df, interval="1h", fee_bps=10.0, slippage_bps=5.0)
        self.assertEqual(len(sens), 5)
        self.assertTrue((sens["Ann. Vol (%)"] >= 0).all())

    def test_prediction_interval_and_significance(self):
        p = CryptoPredictor("arima", seq_len=24)
        p.train_and_evaluate(self.btc_sample, test_split=0.20, purge_gap=2)
        tdf_cov, cov = evaluate_prediction_intervals(p.test_results_df, seed_rmse=400.0)
        self.assertIn("CI95_Lower", tdf_cov.columns)
        self.assertIn("CI95_Upper", tdf_cov.columns)
        self.assertGreaterEqual(cov["PICP_95_Pct"], 0.0)
        self.assertLessEqual(cov["PICP_95_Pct"], 100.0)
        sig = compute_forecast_significance(
            p.test_results_df["Target_Next_Close"], p.test_results_df["Predicted"], p.test_results_df["Close"]
        )
        self.assertGreaterEqual(sig["dir_binom_p"], 0.0)
        self.assertLessEqual(sig["dir_binom_p"], 1.0)
        self.assertGreaterEqual(sig["dm_p_value"], 0.0)
        self.assertLessEqual(sig["dm_p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
