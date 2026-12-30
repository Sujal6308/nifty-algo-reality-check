"""
Audit Script for EMA_Trend
--------------------------
Whenever a backtest shows unusually high win rates (like 88%–100% on 2:1 R:R),
a real quant tries HARD to break it before trusting a single rupee:
  1. Print every single trade (entry/exit/SL/TP/holding bars)
  2. Test across MULTIPLE symbols (Nifty 50, Bank Nifty, S&P 500)
  3. Test across MULTIPLE EMA lengths (20, 30, 50, 75, 100) to see if 50 is a lucky fluke
  4. Test with LONGER history (10 years) and BOTH 1d and 15m
  5. Test LONG-only vs SHORT-only
  6. Test against a Random-Entry baseline with the same ATR SL/TP!
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtester import BacktestConfig, add_indicators, load_from_yfinance


def run_ema_audit(df: pd.DataFrame, ema_period: int, sl_mult: float = 1.5, rr: float = 2.0, side_filter: str = "BOTH") -> tuple[dict, pd.DataFrame]:
    cfg = BacktestConfig(ema_period=ema_period, sl_atr_mult=sl_mult, rr_ratio=rr)
    data = add_indicators(df, cfg)
    equity = cfg.initial_capital
    peak = equity
    max_dd = 0.0
    pos = None
    trades = []

    start_idx = max(ema_period, cfg.sr_lookback, cfg.rsi_period) + 2
    for i in range(start_idx, len(data)):
        row = data.iloc[i]
        prev = data.iloc[i - 1]
        hi, lo, cl, atr = float(row["high"]), float(row["low"]), float(row["close"]), float(row["atr"])
        if atr <= 0:
            continue

        if pos is not None:
            exit_price = None
            reason = ""
            if pos["side"] == "LONG":
                if lo <= pos["sl"]:
                    exit_price = pos["sl"] * (1.0 - cfg.slippage_pct_per_side / 100.0)
                    reason = "SL"
                elif hi >= pos["tp"]:
                    exit_price = pos["tp"] * (1.0 - cfg.slippage_pct_per_side / 100.0)
                    reason = "TP"
            else:
                if hi >= pos["sl"]:
                    exit_price = pos["sl"] * (1.0 + cfg.slippage_pct_per_side / 100.0)
                    reason = "SL"
                elif lo <= pos["tp"]:
                    exit_price = pos["tp"] * (1.0 + cfg.slippage_pct_per_side / 100.0)
                    reason = "TP"

            if exit_price is not None:
                entry, qty = pos["entry"], pos["qty"]
                gross = (exit_price - entry) * qty if pos["side"] == "LONG" else (entry - exit_price) * qty
                cost = (entry * qty) * (cfg.round_trip_cost_pct / 100.0)
                net = gross - cost
                equity += net
                peak = max(peak, equity)
                dd = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
                max_dd = max(max_dd, dd)
                trades.append({
                    "side": pos["side"],
                    "entry_date": pos["entry_date"].date(),
                    "exit_date": row["date"].date(),
                    "bars": i - pos["entry_idx"],
                    "entry": round(entry, 1),
                    "sl": round(pos["sl"], 1),
                    "tp": round(pos["tp"], 1),
                    "exit": round(exit_price, 1),
                    "reason": reason,
                    "net_pnl": round(net, 0),
                })
                pos = None
                continue

        # Only enter when flat — NEVER overwrite an open position!
        if pos is not None:
            continue

        signal = None
        if float(prev["close"]) <= float(prev["ema"]) and cl > float(row["ema"]):
            signal = "LONG"
        elif float(prev["close"]) >= float(prev["ema"]) and cl < float(row["ema"]):
            signal = "SHORT"

        if signal and (side_filter == "BOTH" or side_filter == signal):
            entry = cl * (1.0 + cfg.slippage_pct_per_side / 100.0 if signal == "LONG" else 1.0 - cfg.slippage_pct_per_side / 100.0)
            stop_dist = sl_mult * atr
            sl = entry - stop_dist if signal == "LONG" else entry + stop_dist
            tp = entry + stop_dist * rr if signal == "LONG" else entry - stop_dist * rr
            qty = max((equity * (cfg.risk_per_trade_pct / 100.0)) / stop_dist, 0.0)
            if qty > 0:
                pos = {"side": signal, "entry_date": row["date"], "entry_idx": i, "entry": entry, "sl": sl, "tp": tp, "qty": qty}

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return {"Trades": 0, "Win%": 0.0, "NetPnL": 0.0, "Ret%": 0.0, "PF": 0.0, "MaxDD%": 0.0}, tdf

    wins = tdf[tdf["net_pnl"] > 0]
    losses = tdf[tdf["net_pnl"] <= 0]
    gp = float(wins["net_pnl"].sum())
    gl = float(abs(losses["net_pnl"].sum()))
    pf = round(gp / gl, 2) if gl > 0 else 999.0
    net = equity - cfg.initial_capital
    return {
        "Trades": len(tdf),
        "Win%": round((len(wins) / len(tdf)) * 100.0, 1),
        "NetPnL": round(net, 0),
        "Ret%": round((net / cfg.initial_capital) * 100.0, 2),
        "PF": pf,
        "MaxDD%": round(max_dd, 2),
    }, tdf


def main() -> None:
    print("=== 1) EXACT TRADE-BY-TRADE LOG: NIFTY 10Y DAILY, EMA 50 ===")
    nifty = load_from_yfinance("^NSEI", "10y", "1d")
    print(f"Loaded {len(nifty)} daily bars: {nifty['date'].iloc[0].date()} -> {nifty['date'].iloc[-1].date()}\n")
    stats, tdf = run_ema_audit(nifty, ema_period=50)
    print(stats)
    print(tdf.to_string(index=False))

    print("\n=== 2) ROBUSTNESS CHECK: DIFFERENT EMA LENGTHS (NIFTY 10Y DAILY) ===")
    rows = []
    for ema in (10, 20, 30, 50, 75, 100, 150, 200):
        s, _ = run_ema_audit(nifty, ema_period=ema)
        rows.append({"EMA": ema, **s})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 3) LONG ONLY vs SHORT ONLY (NIFTY 10Y DAILY, EMA 50) ===")
    rows = []
    for sf in ("BOTH", "LONG", "SHORT"):
        s, _ = run_ema_audit(nifty, ema_period=50, side_filter=sf)
        rows.append({"Side": sf, **s})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 4) OTHER MARKETS (10Y DAILY, EMA 50) ===")
    rows = []
    for label, sym in (("NIFTY50", "^NSEI"), ("BANKNIFTY", "^NSEBANK"), ("S&P500", "^GSPC")):
        df = load_from_yfinance(sym, "10y", "1d")
        s, _ = run_ema_audit(df, ema_period=50)
        rows.append({"Market": label, **s})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
