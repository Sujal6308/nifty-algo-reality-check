"""
Experiment #2: Single-Rule Tester (No Stacking)
-----------------------------------------------
Tests individual trading ideas completely on their own (vs. Buy & Hold benchmark)
on a strict 70% In-Sample / 30% Out-of-Sample split with realistic costs & slippage.

Rules tested independently:
  1. EMA_Trend        : Close crosses above/below EMA 50
  2. RSI_MeanRevert   : Buy when RSI < 30, Short when RSI > 70
  3. SR_Breakout      : Break above 20-bar High / below 20-bar Low
  4. Buy_And_Hold     : Simple passive benchmark
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtester import (
    BacktestConfig,
    add_indicators,
    load_from_csv,
    load_from_yfinance,
)


def run_single_rule(
    df: pd.DataFrame,
    cfg: BacktestConfig,
    rule_name: str,
    segment: str,
) -> dict:
    equity = cfg.initial_capital
    peak = equity
    max_dd = 0.0
    position = None
    trades = []

    start_idx = max(cfg.ema_period, cfg.sr_lookback, cfg.rsi_period) + 2

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        hi = float(row["high"])
        lo = float(row["low"])
        cl = float(row["close"])
        atr = float(row["atr"])
        if atr <= 0 or np.isnan(row["support"]) or np.isnan(row["resistance"]):
            continue

        # Manage open trade
        if position is not None:
            exit_price = None
            if position["side"] == "LONG":
                if lo <= position["sl"]:
                    exit_price = position["sl"] * (1.0 - cfg.slippage_pct_per_side / 100.0)
                elif hi >= position["tp"]:
                    exit_price = position["tp"] * (1.0 - cfg.slippage_pct_per_side / 100.0)
            else:
                if hi >= position["sl"]:
                    exit_price = position["sl"] * (1.0 + cfg.slippage_pct_per_side / 100.0)
                elif lo <= position["tp"]:
                    exit_price = position["tp"] * (1.0 + cfg.slippage_pct_per_side / 100.0)

            if exit_price is not None:
                entry = position["entry"]
                qty = position["qty"]
                gross = (exit_price - entry) * qty if position["side"] == "LONG" else (entry - exit_price) * qty
                cost = (entry * qty) * (cfg.round_trip_cost_pct / 100.0)
                net = gross - cost
                equity += net
                peak = max(peak, equity)
                dd = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
                max_dd = max(max_dd, dd)
                trades.append((gross, cost, net))
                position = None
                continue

        # Check single rule signal (only when flat — NEVER overwrite an open position!)
        if position is not None:
            continue

        signal = None
        if rule_name == "EMA_Trend":
            if float(prev["close"]) <= float(prev["ema"]) and cl > float(row["ema"]):
                signal = "LONG"
            elif float(prev["close"]) >= float(prev["ema"]) and cl < float(row["ema"]):
                signal = "SHORT"
        elif rule_name == "RSI_MeanRevert":
            if float(prev["rsi"]) >= 30.0 and float(row["rsi"]) < 30.0:
                signal = "LONG"
            elif float(prev["rsi"]) <= 70.0 and float(row["rsi"]) > 70.0:
                signal = "SHORT"
        elif rule_name == "SR_Breakout":
            if float(prev["close"]) <= float(prev["resistance"]) and cl > float(row["resistance"]):
                signal = "LONG"
            elif float(prev["close"]) >= float(prev["support"]) and cl < float(row["support"]):
                signal = "SHORT"

        if signal is not None and (signal == "LONG" or cfg.allow_short):
            entry = cl * (1.0 + cfg.slippage_pct_per_side / 100.0 if signal == "LONG" else 1.0 - cfg.slippage_pct_per_side / 100.0)
            stop_dist = cfg.sl_atr_mult * atr
            sl = entry - stop_dist if signal == "LONG" else entry + stop_dist
            tp = entry + stop_dist * cfg.rr_ratio if signal == "LONG" else entry - stop_dist * cfg.rr_ratio
            qty = max((equity * (cfg.risk_per_trade_pct / 100.0)) / stop_dist, 0.0)
            if qty > 0:
                position = {"side": signal, "entry": entry, "sl": sl, "tp": tp, "qty": qty}

    if not trades:
        return {
            "Segment": segment,
            "Rule": rule_name,
            "Trades": 0,
            "Win %": 0.0,
            "Gross P&L": 0.0,
            "Costs": 0.0,
            "Net P&L": 0.0,
            "Return %": 0.0,
            "PF": 0.0,
            "Max DD %": 0.0,
        }

    arr = np.array(trades)
    gross_arr, cost_arr, net_arr = arr[:, 0], arr[:, 1], arr[:, 2]
    wins = net_arr[net_arr > 0]
    losses = net_arr[net_arr <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = (gp / gl) if gl > 0 else 999.0

    return {
        "Segment": segment,
        "Rule": rule_name,
        "Trades": int(len(trades)),
        "Win %": round((len(wins) / len(trades)) * 100.0, 2),
        "Gross P&L": round(float(gross_arr.sum()), 2),
        "Costs": round(float(cost_arr.sum()), 2),
        "Net P&L": round(float(net_arr.sum()), 2),
        "Return %": round((float(net_arr.sum()) / cfg.initial_capital) * 100.0, 2),
        "PF": round(pf, 2),
        "Max DD %": round(max_dd, 2),
    }


def buy_and_hold_row(df: pd.DataFrame, initial_capital: float, segment: str) -> dict:
    start_price = float(df["close"].iloc[0])
    end_price = float(df["close"].iloc[-1])
    ret_pct = ((end_price - start_price) / start_price) * 100.0
    net = initial_capital * (ret_pct / 100.0)
    return {
        "Segment": segment,
        "Rule": "Buy_And_Hold",
        "Trades": 1,
        "Win %": 100.0 if ret_pct > 0 else 0.0,
        "Gross P&L": round(net, 2),
        "Costs": 0.0,
        "Net P&L": round(net, 2),
        "Return %": round(ret_pct, 2),
        "PF": 999.0 if ret_pct > 0 else 0.0,
        "Max DD %": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test single trading rules independently")
    parser.add_argument("--symbol", default="NIFTY")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--cost-pct", type=float, default=0.06)
    parser.add_argument("--slippage-pct", type=float, default=0.02)
    args = parser.parse_args()

    cfg = BacktestConfig(
        round_trip_cost_pct=args.cost_pct,
        slippage_pct_per_side=args.slippage_pct,
    )

    raw_df = load_from_csv(args.csv) if args.csv else load_from_yfinance(args.symbol, args.period, args.interval)
    data = add_indicators(raw_df, cfg)
    split_idx = int(len(data) * cfg.train_split)
    train_df = data.iloc[:split_idx].reset_index(drop=True)
    test_df = data.iloc[split_idx:].reset_index(drop=True)

    print(
        f"\nLoaded {len(data)} candles ({data['date'].iloc[0].date()} -> {data['date'].iloc[-1].date()})\n"
        f"In-Sample: {len(train_df)} bars | Out-of-Sample: {len(test_df)} bars\n"
    )

    rows = []
    for seg_name, seg_df in (("In-Sample (70%)", train_df), ("Out-of-Sample (30%)", test_df)):
        for rule in ("EMA_Trend", "RSI_MeanRevert", "SR_Breakout"):
            rows.append(run_single_rule(seg_df, cfg, rule, seg_name))
        rows.append(buy_and_hold_row(seg_df, cfg.initial_capital, seg_name))

    out_df = pd.DataFrame(rows)
    print("=== EXPERIMENT #2: SINGLE RULES VS BUY & HOLD ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
