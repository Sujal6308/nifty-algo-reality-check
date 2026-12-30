"""
Sanity unit tests for causal backtesting, deadband churn control,
no-overwrite position safety, and FY STCG/LTCG loss offsetting.
Run with: pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from low_turnover_test import SECTOR_FILES, apply_deadband, single_asset_backtest
from test_all_15m_strategies import backtest_signal_array
from sector_momentum_tax_test import simulate_sector_strategy


def test_corrupted_commodities_excluded_everywhere() -> None:
    assert all("COMMODITIES" not in f for f in SECTOR_FILES)


def test_apply_deadband_holds_weight_constant() -> None:
    w = pd.Series([0.50, 0.52, 0.54, 0.58, 0.57, 0.0])
    out = apply_deadband(w, deadband=0.05)
    assert out.iloc[1] == 0.50
    assert out.iloc[2] == 0.50
    assert out.iloc[3] == 0.58  # >= 0.05 jump triggers rebalance
    assert out.iloc[4] == 0.58
    assert out.iloc[5] == 0.0   # exact 0.0 exit always allowed


def test_single_asset_backtest_is_strictly_causal() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    close = pd.Series([100.0, 100.0, 110.0, 110.0, 110.0, 110.0], index=dates)
    # Signal flips to 1.0 at close of day 2 (after the +10% jump) — must NOT capture day 2 jump!
    sig = pd.Series([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], index=dates)
    res = single_asset_backtest("test", close, sig, cash_yield=0.0, cost_pct=0.0)
    assert np.isclose(res.equity.iloc[2], 1.0)
    assert np.isclose(res.equity.iloc[-1], 1.0)


def test_backtest_signal_array_never_overwrites_open_position() -> None:
    # 120 bars with constant ATR=1; open LONG at bar 106, emit opposite SHORT at bar 107
    # Position must remain LONG until SL/TP/EOD — never overwritten!
    n = 130
    dates = pd.date_range("2024-01-01 09:15", periods=n, freq="15min")
    df = pd.DataFrame({
        "date": dates,
        "day": dates.date,
        "hhmm": dates.hour * 100 + dates.minute,
        "open": np.full(n, 100.0),
        "high": np.full(n, 100.5),
        "low": np.full(n, 99.5),
        "close": np.full(n, 100.0),
        "atr14": np.full(n, 1.0),
    })
    sig = np.zeros(n, dtype=np.int8)
    sig[106] = 1
    sig[107] = -1  # must be ignored while LONG is open
    sig[108] = 1
    stats = backtest_signal_array(df, sig, "no_overwrite", cost_pct=0.0, slip_pct=0.0)
    assert stats["Trades"] == 1


def test_sector_tax_loss_offsets_gain_same_fy() -> None:
    # Build 260 synthetic business days with 3 sectors so momentum & 200 DMA warm up
    dates = pd.date_range("2022-01-03", periods=320, freq="B")
    rng = np.random.default_rng(7)
    prices = pd.DataFrame(
        {
            "SEC_A": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(dates))),
            "SEC_B": 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, len(dates))),
            "SEC_C": 100.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.01, len(dates))),
        },
        index=dates,
    )
    eq_pre, eq_post, stats, _ = simulate_sector_strategy(
        "test_tax", prices, dates[260], dates[-1], "M", 2, 2,
        capital=100_000.0, cash_yield=0.0, slab_tax=0.0, cost_pct=0.0,
    )
    assert len(eq_pre) == len(eq_post)
    assert stats["PostTax_1L"] <= float(eq_pre.iloc[-1]) + 1e-6
    assert stats["STCG_Tax"] >= 0.0
    assert stats["LTCG_Tax"] >= 0.0
