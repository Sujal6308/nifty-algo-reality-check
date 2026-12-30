"""
Nifty 50 15-Minute Popular Intraday Strategies Tester (2015–2026)
------------------------------------------------------------------
Strictly causal, single-position, EOD square-off (15:15 IST) tester for
the 8 OHLC-testable strategies from the user's 15m strategy list:

  1. ORB_15m              : 09:15-09:30 High/Low breakout (max 1 trade/day)
  2. ORB_15m_Trend        : Same ORB, filtered by 50 EMA trend bias
  3. Supertrend_10_3      : Classic Supertrend(10, 3) flip, EOD flat
  4. Supertrend_10_3_RSI  : Supertrend(10, 3) + RSI(14) momentum filter
  5. PDH_PDL_Breakout     : Previous Day High/Low breakout (max 1 trade/day)
  6. PDH_PDL_Fade         : Failed PDH/PDL breakout reversal (max 1 trade/day)
  7. Gap_And_Go           : |Gap| >= 0.25% + first 15m bar confirms gap direction
  8. Gap_Fade             : |Gap| >= 0.25% + first 15m bar reverses against gap
  9. BB_Squeeze_Breakout  : BB width in bottom 20% (100-bar rolling) + band break

Skipped (noted honestly):
  - VWAP Trend / VWAP Band Mean Reversion (require real intraday volume; spot = 0)
  - Multi-TF 15m+5m/1m (separate multi-file experiment)
  - Subjective S&D zones / proprietary PS Breakout script

Includes strict 2015-2021 (In-Sample) vs 2022-2026 (Out-of-Sample) split
and realistic Indian intraday costs (0.06% round-trip + 0.02%/side slippage).

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data & Indicators
# ---------------------------------------------------------------------------

def load_15m(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df[["date", "open", "high", "low", "close"]].copy()


def compute_supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
    """Standard Supertrend returning direction array: +1 (bullish), -1 (bearish)."""
    n = len(close)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + mult * atr
    basic_lb = hl2 - mult * atr

    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    direction = np.ones(n, dtype=np.int8)

    for i in range(1, n):
        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]) else final_lb[i - 1]

        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < final_lb[i] else 1
        else:
            direction[i] = 1 if close[i] > final_ub[i] else -1
    return direction


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    out["day"] = out["date"].dt.date
    out["hhmm"] = out["date"].dt.hour * 100 + out["date"].dt.minute

    # Daily OHLC shifted by 1 day (strictly previous day PDH / PDL / PDC)
    daily = out.groupby("day").agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
    daily[["pdh", "pdl", "pdc"]] = daily[["dh", "dl", "dc"]].shift(1)
    out["pdh"] = out["day"].map(daily["pdh"])
    out["pdl"] = out["day"].map(daily["pdl"])
    out["pdc"] = out["day"].map(daily["pdc"])

    # Opening bar (09:15-09:30) stats per day
    open_bar = out[out["hhmm"] == 915].groupby("day").first()
    out["orb_open"] = out["day"].map(open_bar["open"])
    out["orb_high"] = out["day"].map(open_bar["high"])
    out["orb_low"] = out["day"].map(open_bar["low"])
    out["orb_close"] = out["day"].map(open_bar["close"])
    out["gap_pct"] = (out["orb_open"] - out["pdc"]) / out["pdc"]

    # EMA 50
    out["ema50"] = c.ewm(span=50, adjust=False).mean()

    # ATR 14
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    # RSI 14
    delta = c.diff()
    ag = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    al = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    out["rsi14"] = (100.0 - 100.0 / (1.0 + ag / al.replace(0, np.nan))).fillna(50.0)

    # Bollinger Bands (20, 2) + causal rolling squeeze threshold
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_width"] = (4.0 * bb_std) / bb_mid.replace(0, np.nan)
    out["bb_squeeze_thr"] = out["bb_width"].rolling(100).quantile(0.20).shift(1)

    # Supertrend (10, 3)
    out["st_dir"] = compute_supertrend(h.to_numpy(), l.to_numpy(), c.to_numpy(), period=10, mult=3.0)
    return out


# ---------------------------------------------------------------------------
# Generic Strict Intraday Backtest Engine (ZERO Overwrite, EOD Square-Off)
# ---------------------------------------------------------------------------

def run_strategy(
    df: pd.DataFrame,
    strategy: str,
    cost_pct: float = 0.06,
    slip_pct: float = 0.02,
    initial_capital: float = 100_000.0,
    risk_pct: float = 1.0,
    sl_atr: float = 1.5,
    rr: float = 2.0,
) -> dict:
    days = df["day"].to_numpy()
    hhmm = df["hhmm"].to_numpy()
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    ema50 = df["ema50"].to_numpy(dtype=np.float64)
    atr14 = df["atr14"].to_numpy(dtype=np.float64)
    rsi14 = df["rsi14"].to_numpy(dtype=np.float64)
    pdh = df["pdh"].to_numpy(dtype=np.float64)
    pdl = df["pdl"].to_numpy(dtype=np.float64)
    pdc = df["pdc"].to_numpy(dtype=np.float64)
    orb_h = df["orb_high"].to_numpy(dtype=np.float64)
    orb_l = df["orb_low"].to_numpy(dtype=np.float64)
    orb_o = df["orb_open"].to_numpy(dtype=np.float64)
    orb_c = df["orb_close"].to_numpy(dtype=np.float64)
    gap_pct = df["gap_pct"].to_numpy(dtype=np.float64)
    bb_u = df["bb_upper"].to_numpy(dtype=np.float64)
    bb_l = df["bb_lower"].to_numpy(dtype=np.float64)
    bb_w = df["bb_width"].to_numpy(dtype=np.float64)
    bb_thr = df["bb_squeeze_thr"].to_numpy(dtype=np.float64)
    st_dir = df["st_dir"].to_numpy()

    equity = initial_capital
    peak = equity
    max_dd = 0.0
    gross_list = []
    cost_list = []
    net_list = []

    pos = 0          # 1 = LONG, -1 = SHORT, 0 = FLAT
    entry = sl = tp = qty = 0.0
    trades_today = 0
    cur_day = None
    in_squeeze_prev = False

    n = len(df)
    for i in range(105, n):
        d = days[i]
        t = hhmm[i]
        if d != cur_day:
            cur_day = d
            trades_today = 0

        # 1) Manage open position first (SL / TP / EOD 15:15 exit)
        if pos != 0:
            exit_px = 0.0
            closed = False
            is_last_bar_of_day = (i == n - 1) or (days[i + 1] != d) or (t >= 1515)

            if pos == 1:
                if lows[i] <= sl:
                    exit_px = sl * (1.0 - slip_pct / 100.0)
                    closed = True
                elif highs[i] >= tp:
                    exit_px = tp * (1.0 - slip_pct / 100.0)
                    closed = True
                elif is_last_bar_of_day:
                    exit_px = closes[i] * (1.0 - slip_pct / 100.0)
                    closed = True
            else:
                if highs[i] >= sl:
                    exit_px = sl * (1.0 + slip_pct / 100.0)
                    closed = True
                elif lows[i] <= tp:
                    exit_px = tp * (1.0 + slip_pct / 100.0)
                    closed = True
                elif is_last_bar_of_day:
                    exit_px = closes[i] * (1.0 + slip_pct / 100.0)
                    closed = True

            if closed:
                gross = (exit_px - entry) * qty if pos == 1 else (entry - exit_px) * qty
                cost = (entry * qty) * (cost_pct / 100.0)
                net = gross - cost
                equity += net
                peak = max(peak, equity)
                dd = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
                max_dd = max(max_dd, dd)
                gross_list.append(gross)
                cost_list.append(cost)
                net_list.append(net)
                pos = 0
                in_squeeze_prev = bool(np.isfinite(bb_w[i]) and np.isfinite(bb_thr[i]) and bb_w[i] <= bb_thr[i])
                continue

        # 2) Check new entry ONLY if flat, not near close, and ATR valid
        if pos != 0 or t >= 1445 or not np.isfinite(atr14[i]) or atr14[i] <= 0 or equity <= 0:
            in_squeeze_prev = bool(np.isfinite(bb_w[i]) and np.isfinite(bb_thr[i]) and bb_w[i] <= bb_thr[i])
            continue

        sig = 0
        custom_sl_dist = sl_atr * atr14[i]

        if strategy == "ORB_15m":
            if trades_today == 0 and t >= 930 and np.isfinite(orb_h[i]):
                if closes[i] > orb_h[i]:
                    sig = 1
                elif closes[i] < orb_l[i]:
                    sig = -1

        elif strategy == "ORB_15m_Trend":
            if trades_today == 0 and t >= 930 and np.isfinite(orb_h[i]):
                if closes[i] > orb_h[i] and closes[i] > ema50[i]:
                    sig = 1
                elif closes[i] < orb_l[i] and closes[i] < ema50[i]:
                    sig = -1

        elif strategy == "Supertrend_10_3":
            if st_dir[i] == 1 and st_dir[i - 1] == -1:
                sig = 1
            elif st_dir[i] == -1 and st_dir[i - 1] == 1:
                sig = -1

        elif strategy == "Supertrend_10_3_RSI":
            if st_dir[i] == 1 and st_dir[i - 1] == -1 and rsi14[i] >= 52.0:
                sig = 1
            elif st_dir[i] == -1 and st_dir[i - 1] == 1 and rsi14[i] <= 48.0:
                sig = -1

        elif strategy == "PDH_PDL_Breakout":
            if trades_today == 0 and np.isfinite(pdh[i]):
                if closes[i - 1] <= pdh[i] and closes[i] > pdh[i]:
                    sig = 1
                elif closes[i - 1] >= pdl[i] and closes[i] < pdl[i]:
                    sig = -1

        elif strategy == "PDH_PDL_Fade":
            if trades_today == 0 and np.isfinite(pdh[i]):
                # Sweep above PDH and close back below PDH -> short fade
                if highs[i] > pdh[i] and closes[i] < pdh[i]:
                    sig = -1
                # Sweep below PDL and close back above PDL -> long fade
                elif lows[i] < pdl[i] and closes[i] > pdl[i]:
                    sig = 1

        elif strategy == "Gap_And_Go":
            if trades_today == 0 and t == 915 and np.isfinite(gap_pct[i]):
                if gap_pct[i] >= 0.0025 and orb_c[i] > orb_o[i]:
                    sig = 1
                    custom_sl_dist = max(closes[i] - orb_l[i], 0.5 * atr14[i])
                elif gap_pct[i] <= -0.0025 and orb_c[i] < orb_o[i]:
                    sig = -1
                    custom_sl_dist = max(orb_h[i] - closes[i], 0.5 * atr14[i])

        elif strategy == "Gap_Fade":
            if trades_today == 0 and t == 915 and np.isfinite(gap_pct[i]):
                if gap_pct[i] >= 0.0025 and orb_c[i] < orb_o[i]:
                    sig = -1
                    custom_sl_dist = max(orb_h[i] - closes[i], 0.5 * atr14[i])
                elif gap_pct[i] <= -0.0025 and orb_c[i] > orb_o[i]:
                    sig = 1
                    custom_sl_dist = max(closes[i] - orb_l[i], 0.5 * atr14[i])

        elif strategy == "BB_Squeeze_Breakout":
            if in_squeeze_prev and np.isfinite(bb_u[i]):
                if closes[i] > bb_u[i]:
                    sig = 1
                elif closes[i] < bb_l[i]:
                    sig = -1

        in_squeeze_prev = bool(np.isfinite(bb_w[i]) and np.isfinite(bb_thr[i]) and bb_w[i] <= bb_thr[i])

        if sig != 0 and custom_sl_dist > 0:
            entry = closes[i] * (1.0 + slip_pct / 100.0 if sig == 1 else 1.0 - slip_pct / 100.0)
            sl = entry - custom_sl_dist if sig == 1 else entry + custom_sl_dist
            tp = entry + custom_sl_dist * rr if sig == 1 else entry - custom_sl_dist * rr
            qty = max((equity * (risk_pct / 100.0)) / custom_sl_dist, 0.0)
            if qty > 0:
                pos = sig
                trades_today += 1

    n_trades = len(net_list)
    if n_trades == 0:
        return {"Strategy": strategy, "Trades": 0, "Win%": 0.0, "Gross": 0.0, "Costs": 0.0, "Net P&L": 0.0, "Ret%": 0.0, "PF": 0.0, "MaxDD%": 0.0}

    net_arr = np.array(net_list)
    wins = net_arr[net_arr > 0]
    losses = net_arr[net_arr <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gp / gl, 2) if gl > 0 else 999.0

    return {
        "Strategy": strategy,
        "Trades": n_trades,
        "Win%": round((len(wins) / n_trades) * 100.0, 2),
        "Gross": round(float(np.sum(gross_list)), 0),
        "Costs": round(float(np.sum(cost_list)), 0),
        "Net P&L": round(equity - initial_capital, 0),
        "Ret%": round(((equity / initial_capital) - 1.0) * 100.0, 2),
        "PF": pf,
        "MaxDD%": round(max_dd, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test 9 popular 15m Nifty intraday strategies (2015–2026)")
    parser.add_argument("--csv", type=Path, default=Path("Data/NIFTY 50_15minute.csv"))
    parser.add_argument("--split-date", default="2022-01-01")
    parser.add_argument("--cost-pct", type=float, default=0.06, help="Round-trip cost %%")
    parser.add_argument("--slippage-pct", type=float, default=0.02, help="Slippage %% per side")
    args = parser.parse_args()

    print(f"Loading {args.csv}...")
    raw = load_15m(args.csv)
    data = prepare_data(raw)

    split_ts = pd.Timestamp(args.split_date)
    train_df = data[data["date"] < split_ts].reset_index(drop=True)
    test_df = data[data["date"] >= split_ts].reset_index(drop=True)

    print(
        f"Loaded {len(data)} candles ({data['date'].iloc[0].date()} -> {data['date'].iloc[-1].date()})\n"
        f"In-Sample  : {len(train_df)} bars ({train_df['date'].iloc[0].date()} -> {train_df['date'].iloc[-1].date()})\n"
        f"Out-Sample : {len(test_df)} bars ({test_df['date'].iloc[0].date()} -> {test_df['date'].iloc[-1].date()})\n"
        f"Costs: {args.cost_pct}% round-trip | Slippage: {args.slippage_pct}%/side | EOD Exit: 15:15 IST\n"
    )

    strategies = [
        "ORB_15m",
        "ORB_15m_Trend",
        "Supertrend_10_3",
        "Supertrend_10_3_RSI",
        "PDH_PDL_Breakout",
        "PDH_PDL_Fade",
        "Gap_And_Go",
        "Gap_Fade",
        "BB_Squeeze_Breakout",
    ]

    for label, seg_df in (("IN-SAMPLE (2015 -> 2021)", train_df), ("OUT-OF-SAMPLE (2022 -> 2026)", test_df)):
        rows = [run_strategy(seg_df, s, args.cost_pct, args.slippage_pct) for s in strategies]
        out_df = pd.DataFrame(rows).sort_values("Net P&L", ascending=False)
        print(f"=== {label} ===")
        print(out_df.to_string(index=False))
        print()


if __name__ == "__main__":
    main()
