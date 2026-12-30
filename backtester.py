"""
Nifty 50 / Bank Nifty Educational Backtester
-------------------------------------------
Compares:
  - 4-Rule Strategy: Trend (EMA) + Key Level (Support/Resistance) + Momentum (RSI) + Risk/Exit
  - 5-Rule Strategy: Same 4 rules + Candlestick Pattern Trigger (Hammer, Inverted Hammer,
                     Shooting Star, Bullish/Bearish Engulfing)

Includes:
  - Strict 70% In-Sample / 30% Out-of-Sample split (to catch overfitting)
  - Configurable Indian transaction costs & slippage
  - Side-by-side comparison table + CSV trade log export

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    risk_per_trade_pct: float = 1.0        # Risk 1% of equity per trade
    ema_period: int = 50                   # Rule 1: Trend filter
    sr_lookback: int = 20                  # Rule 2: Rolling S/R window
    sr_tolerance_pct: float = 0.008        # Within 0.8% of S/R level
    rsi_period: int = 14                   # Rule 3: Momentum
    rsi_long_min: float = 40.0
    rsi_long_max: float = 65.0
    rsi_short_min: float = 35.0
    rsi_short_max: float = 60.0
    atr_period: int = 14                   # Used for volatility-based stop-loss
    sl_atr_mult: float = 1.5               # Rule 4: Stop-loss = 1.5 x ATR
    rr_ratio: float = 2.0                  # Rule 4: Target = 2.0 x Stop-loss
    round_trip_cost_pct: float = 0.06      # Approx % round-trip (STT/brokerage/GST/txn/stamp)
    slippage_pct_per_side: float = 0.02    # Slippage on entry & exit
    train_split: float = 0.70              # 70% In-Sample, 30% Out-of-Sample
    allow_short: bool = True


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

SYMBOL_ALIASES = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "NSEI": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "NSEBANK": "^NSEBANK",
}


def load_from_yfinance(symbol: str, period: str, interval: str) -> pd.DataFrame:
    symbol = SYMBOL_ALIASES.get(symbol.strip().upper(), symbol)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit(
            "yfinance is not installed. Run: pip install -r requirements.txt\n"
            "Or pass your own CSV file using --csv path/to/nifty.csv"
        ) from exc

    print(f"Downloading {symbol} (period={period}, interval={interval})...")
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise SystemExit(f"No data returned for {symbol}. Check symbol/interval/internet.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    date_col = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={date_col: "date"})
    df.columns = [c.lower() for c in df.columns]
    return normalize_ohlc(df)


def load_from_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Map common date column names
    for candidate in ("datetime", "timestamp", "time", "date"):
        if candidate in df.columns:
            df = df.rename(columns={candidate: "date"})
            break

    return normalize_ohlc(df)


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "open", "high", "low", "close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns in data: {missing}. Found: {list(df.columns)}")

    out = df[required + (["volume"] if "volume" in df.columns else [])].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["date", "open", "high", "low", "close"])
    out = out.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Indicators & Rule 5 Candlestick Pattern Recognition
# ---------------------------------------------------------------------------

def add_indicators(df: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    data = df.copy()

    # Rule 1: Trend (EMA)
    data["ema"] = data["close"].ewm(span=cfg.ema_period, adjust=False).mean()

    # Rule 2: Key Level (previous N bars support/resistance, shifted to avoid look-ahead)
    data["resistance"] = data["high"].rolling(cfg.sr_lookback).max().shift(1)
    data["support"] = data["low"].rolling(cfg.sr_lookback).min().shift(1)

    # Rule 3: Momentum (RSI)
    delta = data["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    data["rsi"] = data["rsi"].fillna(50.0)

    # ATR for volatility-aware Stop-Loss (Rule 4)
    prev_close = data["close"].shift(1)
    tr = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - prev_close).abs(),
            (data["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr"] = tr.ewm(alpha=1 / cfg.atr_period, adjust=False).mean()

    # Rule 5: Candlestick Patterns (strictly mathematical, no look-ahead)
    data = add_candlestick_patterns(data)
    return data


def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    candle_range = (h - l).replace(0, np.nan)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l

    prev_o, prev_c = o.shift(1), c.shift(1)

    # Hammer (long lower wick, small upper wick, small body)
    is_hammer = (
        (body > 0)
        & (lower_wick >= 2.0 * body)
        & (upper_wick <= 0.5 * body)
        & ((body / candle_range) <= 0.35)
    )

    # Inverted Hammer ("upper hammer" shape in bullish context)
    is_inverted_hammer = (
        (body > 0)
        & (upper_wick >= 2.0 * body)
        & (lower_wick <= 0.5 * body)
        & ((body / candle_range) <= 0.35)
    )

    # Shooting Star (bearish version of long upper wick after an up candle)
    is_shooting_star = is_inverted_hammer & (prev_c > prev_o)

    # Bullish Engulfing
    is_bull_engulf = (
        (prev_c < prev_o)
        & (c > o)
        & (o <= prev_c)
        & (c >= prev_o)
    )

    # Bearish Engulfing
    is_bear_engulf = (
        (prev_c > prev_o)
        & (c < o)
        & (o >= prev_c)
        & (c <= prev_o)
    )

    df["bull_pattern"] = is_hammer | is_inverted_hammer | is_bull_engulf
    df["bear_pattern"] = is_shooting_star | is_bear_engulf

    # Helpful human-readable label
    labels = np.full(len(df), "", dtype=object)
    labels = np.where(is_hammer, "Hammer", labels)
    labels = np.where(is_inverted_hammer, "InvertedHammer", labels)
    labels = np.where(is_bull_engulf, "BullEngulfing", labels)
    labels = np.where(is_shooting_star, "ShootingStar", labels)
    labels = np.where(is_bear_engulf, "BearEngulfing", labels)
    df["pattern_name"] = labels
    return df


# ---------------------------------------------------------------------------
# Backtest Engine
# ---------------------------------------------------------------------------

def run_backtest(
    df: pd.DataFrame,
    cfg: BacktestConfig,
    use_patterns: bool = False,
    segment_label: str = "ALL",
) -> tuple[dict, pd.DataFrame]:
    equity = cfg.initial_capital
    peak_equity = equity
    max_drawdown_pct = 0.0

    trades: list[dict] = []
    position: Optional[dict] = None

    for i in range(max(cfg.ema_period, cfg.sr_lookback, cfg.rsi_period) + 1, len(df)):
        row = df.iloc[i]
        price_open = float(row["open"])
        price_high = float(row["high"])
        price_low = float(row["low"])
        price_close = float(row["close"])

        # 1) Manage open position first
        if position is not None:
            exit_price: Optional[float] = None
            exit_reason = ""

            if position["side"] == "LONG":
                # Conservative: check stop-loss before take-profit if both hit in same bar
                if price_low <= position["sl"]:
                    exit_price = position["sl"] * (1.0 - cfg.slippage_pct_per_side / 100.0)
                    exit_reason = "SL"
                elif price_high >= position["tp"]:
                    exit_price = position["tp"] * (1.0 - cfg.slippage_pct_per_side / 100.0)
                    exit_reason = "TP"
            else:
                if price_high >= position["sl"]:
                    exit_price = position["sl"] * (1.0 + cfg.slippage_pct_per_side / 100.0)
                    exit_reason = "SL"
                elif price_low <= position["tp"]:
                    exit_price = position["tp"] * (1.0 + cfg.slippage_pct_per_side / 100.0)
                    exit_reason = "TP"

            if exit_price is not None:
                entry = position["entry"]
                qty = position["qty"]
                gross_pnl = (exit_price - entry) * qty if position["side"] == "LONG" else (entry - exit_price) * qty
                notional = entry * qty
                cost = notional * (cfg.round_trip_cost_pct / 100.0)
                net_pnl = gross_pnl - cost

                equity += net_pnl
                peak_equity = max(peak_equity, equity)
                dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
                max_drawdown_pct = max(max_drawdown_pct, dd_pct)

                trades.append(
                    {
                        "segment": segment_label,
                        "mode": "5-Rule(+Patterns)" if use_patterns else "4-Rule(NoPatterns)",
                        "side": position["side"],
                        "entry_date": position["entry_date"],
                        "exit_date": row["date"],
                        "entry": round(entry, 2),
                        "exit": round(exit_price, 2),
                        "sl": round(position["sl"], 2),
                        "tp": round(position["tp"], 2),
                        "qty": round(qty, 4),
                        "pattern": position["pattern"],
                        "reason": exit_reason,
                        "gross_pnl": round(gross_pnl, 2),
                        "cost": round(cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "equity_after": round(equity, 2),
                    }
                )
                position = None
                continue

        # 2) Check for new entry on bar close -> enter at current close (with slippage)
        if position is None:
            ema = float(row["ema"])
            rsi = float(row["rsi"])
            atr = float(row["atr"])
            sup = row["support"]
            res = row["resistance"]
            if np.isnan(sup) or np.isnan(res) or atr <= 0:
                continue

            near_support = price_low <= sup * (1.0 + cfg.sr_tolerance_pct)
            near_resistance = price_high >= res * (1.0 - cfg.sr_tolerance_pct)

            long_trend = price_close > ema
            long_rsi = cfg.rsi_long_min <= rsi <= cfg.rsi_long_max
            long_pattern = bool(row["bull_pattern"]) if use_patterns else True

            short_trend = price_close < ema
            short_rsi = cfg.rsi_short_min <= rsi <= cfg.rsi_short_max
            short_pattern = bool(row["bear_pattern"]) if use_patterns else True

            if long_trend and near_support and long_rsi and long_pattern:
                entry = price_close * (1.0 + cfg.slippage_pct_per_side / 100.0)
                stop_dist = cfg.sl_atr_mult * atr
                sl = entry - stop_dist
                tp = entry + stop_dist * cfg.rr_ratio
                risk_amt = equity * (cfg.risk_per_trade_pct / 100.0)
                qty = max(risk_amt / stop_dist, 0.0)
                if qty > 0:
                    position = {
                        "side": "LONG",
                        "entry_date": row["date"],
                        "entry": entry,
                        "sl": sl,
                        "tp": tp,
                        "qty": qty,
                        "pattern": str(row["pattern_name"]) if use_patterns else "OFF",
                    }
            elif cfg.allow_short and short_trend and near_resistance and short_rsi and short_pattern:
                entry = price_close * (1.0 - cfg.slippage_pct_per_side / 100.0)
                stop_dist = cfg.sl_atr_mult * atr
                sl = entry + stop_dist
                tp = entry - stop_dist * cfg.rr_ratio
                risk_amt = equity * (cfg.risk_per_trade_pct / 100.0)
                qty = max(risk_amt / stop_dist, 0.0)
                if qty > 0:
                    position = {
                        "side": "SHORT",
                        "entry_date": row["date"],
                        "entry": entry,
                        "sl": sl,
                        "tp": tp,
                        "qty": qty,
                        "pattern": str(row["pattern_name"]) if use_patterns else "OFF",
                    }

    trades_df = pd.DataFrame(trades)
    metrics = compute_metrics(trades_df, cfg.initial_capital, equity, max_drawdown_pct, segment_label, use_patterns)
    return metrics, trades_df


def compute_metrics(
    trades_df: pd.DataFrame,
    initial_capital: float,
    final_equity: float,
    max_drawdown_pct: float,
    segment: str,
    use_patterns: bool,
) -> dict:
    mode = "5-Rule (+Patterns)" if use_patterns else "4-Rule (No Patterns)"
    if trades_df.empty:
        return {
            "Segment": segment,
            "Strategy": mode,
            "Trades": 0,
            "Win %": 0.0,
            "Net P&L (INR)": 0.0,
            "Return %": 0.0,
            "Profit Factor": 0.0,
            "Avg Trade (INR)": 0.0,
            "Max DD %": 0.0,
            "Total Costs (INR)": 0.0,
        }

    wins = trades_df[trades_df["net_pnl"] > 0]
    losses = trades_df[trades_df["net_pnl"] <= 0]
    gross_profit = float(wins["net_pnl"].sum())
    gross_loss = float(abs(losses["net_pnl"].sum()))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    net_pnl = final_equity - initial_capital

    return {
        "Segment": segment,
        "Strategy": mode,
        "Trades": int(len(trades_df)),
        "Win %": round((len(wins) / len(trades_df)) * 100.0, 2),
        "Net P&L (INR)": round(net_pnl, 2),
        "Return %": round((net_pnl / initial_capital) * 100.0, 2),
        "Profit Factor": round(profit_factor, 2) if np.isfinite(profit_factor) else 999.0,
        "Avg Trade (INR)": round(float(trades_df["net_pnl"].mean()), 2),
        "Max DD %": round(max_drawdown_pct, 2),
        "Total Costs (INR)": round(float(trades_df["cost"].sum()), 2),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nifty 50 / Bank Nifty 4-Rule vs 5-Rule Backtester")
    parser.add_argument("--symbol", default="^NSEI", help="Yahoo Finance symbol (^NSEI for Nifty 50, ^NSEBANK for Bank Nifty)")
    parser.add_argument("--period", default="5y", help="History period for yfinance (e.g., 2y, 5y, 60d)")
    parser.add_argument("--interval", default="1d", help="Candle interval (1d, 1h, 15m, 5m)")
    parser.add_argument("--csv", type=Path, default=None, help="Optional local CSV path (Date,Open,High,Low,Close)")
    parser.add_argument("--cost-pct", type=float, default=0.06, help="Approx round-trip transaction cost %%")
    parser.add_argument("--slippage-pct", type=float, default=0.02, help="Slippage %% per side")
    parser.add_argument("--out", type=Path, default=Path("trades_log.csv"), help="Output CSV path for trade logs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        f"\nLoaded {len(data)} candles: "
        f"{data['date'].iloc[0].date()} -> {data['date'].iloc[-1].date()}\n"
        f"In-Sample (70%):  {len(train_df)} bars ({train_df['date'].iloc[0].date()} -> {train_df['date'].iloc[-1].date()})\n"
        f"Out-of-Sample (30%): {len(test_df)} bars ({test_df['date'].iloc[0].date()} -> {test_df['date'].iloc[-1].date()})\n"
        f"Costs: {cfg.round_trip_cost_pct}% round-trip | Slippage: {cfg.slippage_pct_per_side}% per side\n"
    )

    results = []
    all_trades = []
    for seg_name, seg_df in (("In-Sample (70%)", train_df), ("Out-of-Sample (30%)", test_df)):
        for use_pat in (False, True):
            metrics, trades = run_backtest(seg_df, cfg, use_patterns=use_pat, segment_label=seg_name)
            results.append(metrics)
            if not trades.empty:
                all_trades.append(trades)

    summary_df = pd.DataFrame(results)
    print("=== BACKTEST COMPARISON (4 Rules vs 5 Rules with Candlestick Patterns) ===")
    print(summary_df.to_string(index=False))

    if all_trades:
        full_log = pd.concat(all_trades, ignore_index=True)
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            full_log.to_csv(args.out, index=False)
            print(f"\nSaved detailed trade log ({len(full_log)} trades) to: {args.out}")
        except OSError as exc:
            print(
                f"\nCould not save trade log to '{args.out}': {exc}\n"
                "Tip: Windows Controlled Folder Access blocks Python from writing inside OneDrive\\Documents.\n"
                "Run with a different output path, e.g.:\n"
                '  python backtester.py --symbol NIFTY --period 5y --interval 1d --out "$env:TEMP\\trades_log.csv"'
            )
    else:
        print("\nNo trades triggered with current parameters.")

    print(
        "\nReminder: Judge the strategy ONLY on the Out-of-Sample (30%) rows.\n"
        "If 5-Rule beats 4-Rule on Out-of-Sample with higher Profit Factor and lower Max DD,\n"
        "the pattern filter helped. If it only drops trade count or hurts returns, leave it off."
    )


if __name__ == "__main__":
    main()
