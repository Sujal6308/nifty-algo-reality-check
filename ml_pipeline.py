"""
Nifty 50 / Bank Nifty 15-Min ML Pipeline (2015–2021 Train -> 2022–2026 Test)
---------------------------------------------------------------------------
- Uses local Kaggle CSVs from Data/ (NIFTY 50_15minute.csv + INDIA VIX_15minute.csv)
- Strict chronological split with purge gap (ZERO look-ahead leakage)
- Builds 60+ publicly available price/trend/momentum/volatility/structure/session features
  + 20 pure-Python candlestick pattern flags (no TA-Lib install required)
- Uses HistGradientBoostingClassifier (fast, built into scikit-learn)
- Evaluates strictly on UNTOUCHED Out-of-Sample data (2022 -> latest) with realistic
  Indian market costs & slippage and ZERO position-overwrite bugs.

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_ohlc_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"CSV not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    for cand in ("date", "datetime", "timestamp", "time"):
        if cand in df.columns:
            df = df.rename(columns={cand: "date"})
            break
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df[["date", "open", "high", "low", "close"]].copy()


def merge_vix(df: pd.DataFrame, vix_path: Path, is_daily: bool = False) -> pd.DataFrame:
    if is_daily:
        day_vix = vix_path.parent / "INDIA VIX_day.csv"
        if day_vix.exists():
            vix_path = day_vix
    if not vix_path.exists():
        print(f"VIX file not found ({vix_path}), skipping VIX features.")
        return df
    vix = load_ohlc_csv(vix_path)[["date", "close"]].rename(columns={"close": "vix_close"})
    vix = vix.sort_values("date")
    tol = pd.Timedelta("3D") if is_daily else pd.Timedelta("2h")
    merged = pd.merge_asof(
        df.sort_values("date"),
        vix,
        on="date",
        direction="backward",  # strictly past or current timestamp — zero look-ahead
        tolerance=tol,
    )
    merged["vix_close"] = merged["vix_close"].ffill()
    merged["vix_ret_4"] = merged["vix_close"].pct_change(4)
    merged["vix_sma20_ratio"] = merged["vix_close"] / merged["vix_close"].rolling(20).mean() - 1.0
    return merged


# ---------------------------------------------------------------------------
# Feature Engineering (No Volume — Spot Index Volume is 0)
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    eps = 1e-9

    # --- 1) Price, returns & candle geometry ---
    for lag in (1, 2, 4, 8, 16, 32):
        out[f"ret_{lag}"] = c.pct_change(lag)

    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l

    out["body_pct"] = (c - o) / (o + eps)
    out["range_pct"] = (h - l) / (o + eps)
    out["upper_wick_ratio"] = (upper_wick / (rng + eps)).fillna(0.0)
    out["lower_wick_ratio"] = (lower_wick / (rng + eps)).fillna(0.0)
    out["clv"] = ((c - l) / (rng + eps)).fillna(0.5)
    out["gap_pct"] = (o - c.shift(1)) / (c.shift(1) + eps)

    # Previous Day H/L/C (shifted strictly by 1 day)
    day_key = out["date"].dt.date
    daily = out.groupby(day_key).agg(day_high=("high", "max"), day_low=("low", "min"), day_close=("close", "last"))
    daily[["pdh", "pdl", "pdc"]] = daily[["day_high", "day_low", "day_close"]].shift(1)
    out["pdh"] = day_key.map(daily["pdh"])
    out["pdl"] = day_key.map(daily["pdl"])
    out["pdc"] = day_key.map(daily["pdc"])
    out["dist_pdh"] = (c - out["pdh"]) / (c + eps)
    out["dist_pdl"] = (c - out["pdl"]) / (c + eps)
    out["dist_pdc"] = (c - out["pdc"]) / (c + eps)

    # --- 2) Trend indicators ---
    emas = {}
    for p in (9, 20, 50, 100, 200):
        emas[p] = c.ewm(span=p, adjust=False).mean()
        out[f"dist_ema_{p}"] = c / (emas[p] + eps) - 1.0
    out["ema_9_20_spread"] = emas[9] / (emas[20] + eps) - 1.0
    out["ema_20_50_spread"] = emas[20] / (emas[50] + eps) - 1.0
    out["ema_50_200_spread"] = emas[50] / (emas[200] + eps) - 1.0
    out["ema_20_slope"] = emas[20].pct_change(4)
    out["ema_50_slope"] = emas[50].pct_change(8)

    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_pct"] = macd_line / (c + eps)
    out["macd_hist_pct"] = (macd_line - macd_sig) / (c + eps)

    adx, plus_di, minus_di = compute_adx(h, l, c, 14)
    out["adx_14"] = adx
    out["di_diff"] = plus_di - minus_di

    # Aroon (25)
    roll_win = 25
    out["aroon_up"] = h.rolling(roll_win).apply(lambda x: (np.argmax(x) + 1) / roll_win * 100.0, raw=True)
    out["aroon_down"] = l.rolling(roll_win).apply(lambda x: (np.argmin(x) + 1) / roll_win * 100.0, raw=True)

    # --- 3) Momentum oscillators ---
    for p in (7, 14, 21):
        out[f"rsi_{p}"] = compute_rsi(c, p)

    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    stoch_k = 100.0 * (c - low14) / ((high14 - low14) + eps)
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_k.rolling(3).mean()

    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    out["cci_20"] = (tp - tp_sma) / (0.015 * tp_mad + eps)

    out["williams_r"] = -100.0 * (high14 - c) / ((high14 - low14) + eps)
    out["roc_10"] = c.pct_change(10)
    out["roc_20"] = c.pct_change(20)

    # --- 4) Volatility ---
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr_pct"] = out["atr_14"] / (c + eps)

    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    out["bb_width"] = (4.0 * bb_std) / (bb_mid + eps)
    out["bb_pct_b"] = (c - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std + eps)

    ret1 = out["ret_1"]
    out["vol_10"] = ret1.rolling(10).std()
    out["vol_30"] = ret1.rolling(30).std()
    out["vol_ratio"] = out["vol_10"] / (out["vol_30"] + eps)

    # --- 5) Market structure & levels ---
    for w in (20, 50):
        hi_w = h.rolling(w).max().shift(1)
        lo_w = l.rolling(w).min().shift(1)
        out[f"dist_high_{w}"] = (c - hi_w) / (c + eps)
        out[f"dist_low_{w}"] = (c - lo_w) / (c + eps)
        out[f"fib_pos_{w}"] = (c - lo_w) / ((hi_w - lo_w) + eps)  # position inside range (0..1)

    # Round-number proximity (100-point grid on Nifty)
    out["dist_round_100"] = ((c % 100.0) / 100.0) - 0.5

    # --- 6) Session / calendar features ---
    mins = out["date"].dt.hour * 60 + out["date"].dt.minute
    out["mins_since_open"] = mins - (9 * 60 + 15)
    out["day_of_week"] = out["date"].dt.day_of_week
    out["month"] = out["date"].dt.month

    # --- 7) Pure-Python Candlestick Patterns (20 patterns) ---
    po, ph, pl, pc = o.shift(1), h.shift(1), l.shift(1), c.shift(1)
    p2o, p2c = o.shift(2), c.shift(2)
    body_r = (body / (rng + eps)).fillna(0.0)

    is_bull = c > o
    is_bear = c < o
    p_bull = pc > po
    p_bear = pc < po

    out["pat_doji"] = (body_r <= 0.10).astype(int)
    out["pat_dragonfly_doji"] = ((body_r <= 0.10) & (out["lower_wick_ratio"] >= 0.65)).astype(int)
    out["pat_gravestone_doji"] = ((body_r <= 0.10) & (out["upper_wick_ratio"] >= 0.65)).astype(int)
    out["pat_hammer"] = ((body > 0) & (lower_wick >= 2 * body) & (upper_wick <= 0.5 * body) & (body_r <= 0.35)).astype(int)
    out["pat_inv_hammer"] = ((body > 0) & (upper_wick >= 2 * body) & (lower_wick <= 0.5 * body) & (body_r <= 0.35)).astype(int)
    out["pat_shooting_star"] = ((out["pat_inv_hammer"] == 1) & p_bull).astype(int)
    out["pat_hanging_man"] = ((out["pat_hammer"] == 1) & p_bull).astype(int)
    out["pat_spinning_top"] = ((body_r <= 0.30) & (out["upper_wick_ratio"] >= 0.25) & (out["lower_wick_ratio"] >= 0.25)).astype(int)
    out["pat_marubozu_bull"] = (is_bull & (body_r >= 0.85)).astype(int)
    out["pat_marubozu_bear"] = (is_bear & (body_r >= 0.85)).astype(int)

    out["pat_bull_engulf"] = (p_bear & is_bull & (o <= pc) & (c >= po)).astype(int)
    out["pat_bear_engulf"] = (p_bull & is_bear & (o >= pc) & (c <= po)).astype(int)
    out["pat_bull_harami"] = (p_bear & is_bull & (o >= pc) & (c <= po) & (body < (po - pc).abs())).astype(int)
    out["pat_bear_harami"] = (p_bull & is_bear & (o <= pc) & (c >= po) & (body < (pc - po).abs())).astype(int)
    out["pat_piercing"] = (p_bear & is_bull & (o < pl) & (c > (po + pc) / 2.0) & (c < po)).astype(int)
    out["pat_dark_cloud"] = (p_bull & is_bear & (o > ph) & (c < (po + pc) / 2.0) & (c > po)).astype(int)
    out["pat_tweezer_top"] = (p_bull & is_bear & (((h - ph).abs() / (rng + eps)) <= 0.08)).astype(int)
    out["pat_tweezer_bot"] = (p_bear & is_bull & (((l - pl).abs() / (rng + eps)) <= 0.08)).astype(int)

    p_body_small = ((pc - po).abs() / ((ph - pl) + eps)) <= 0.35
    out["pat_morning_star"] = ((p2c < p2o) & p_body_small & is_bull & (c > (p2o + p2c) / 2.0)).astype(int)
    out["pat_evening_star"] = ((p2c > p2o) & p_body_small & is_bear & (c < (p2o + p2c) / 2.0)).astype(int)
    out["pat_three_white"] = ((p2c > p2o) & p_bull & is_bull & (pc > p2c) & (c > pc)).astype(int)
    out["pat_three_black"] = ((p2c < p2o) & p_bear & is_bear & (pc < p2c) & (c < pc)).astype(int)

    drop_cols = {"date", "open", "high", "low", "close", "pdh", "pdl", "pdc", "atr_14"}
    feature_cols = [col for col in out.columns if col not in drop_cols]
    return out, feature_cols


# ---------------------------------------------------------------------------
# Triple-Barrier Labeling (Realistic 2:1 R:R within H bars)
# ---------------------------------------------------------------------------

def make_long_labels(df: pd.DataFrame, horizon: int = 16, sl_mult: float = 1.0, rr: float = 2.0) -> np.ndarray:
    """
    Returns array of labels for LONG entries taken at bar close:
      1 if TP (+sl_mult*rr*ATR) is hit strictly before SL (-sl_mult*ATR) within `horizon` bars
      0 otherwise (SL hit, both hit same bar, or timeout)
    """
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atrs = df["atr_14"].to_numpy(dtype=np.float64)

    n = len(df)
    labels = np.full(n, -1, dtype=np.int8)  # -1 means unusable tail

    for i in range(n - horizon):
        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0:
            continue
        entry = closes[i]
        sl = entry - sl_mult * atr
        tp = entry + sl_mult * rr * atr

        outcome = 0
        for j in range(i + 1, i + 1 + horizon):
            hit_sl = lows[j] <= sl
            hit_tp = highs[j] >= tp
            if hit_sl:
                outcome = 0
                break
            if hit_tp:
                outcome = 1
                break
        labels[i] = outcome
    return labels


# ---------------------------------------------------------------------------
# Backtest Evaluator (Strict Single-Position, ZERO Overwrite Bug)
# ---------------------------------------------------------------------------

def evaluate_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    horizon: int,
    sl_mult: float,
    rr: float,
    cost_pct: float,
    slip_pct: float,
    initial_capital: float = 100_000.0,
    risk_pct: float = 1.0,
) -> tuple[dict, pd.DataFrame]:
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atrs = df["atr_14"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()

    equity = initial_capital
    peak = equity
    max_dd = 0.0
    trades = []

    i = 0
    n = len(df)
    while i < n - 1:
        if probs[i] >= threshold and np.isfinite(atrs[i]) and atrs[i] > 0:
            entry = closes[i] * (1.0 + slip_pct / 100.0)
            stop_dist = sl_mult * atrs[i]
            sl = entry - stop_dist
            tp = entry + stop_dist * rr
            qty = max((equity * (risk_pct / 100.0)) / stop_dist, 0.0)

            exit_idx = min(i + horizon, n - 1)
            exit_price = closes[exit_idx] * (1.0 - slip_pct / 100.0)
            reason = "TIMEOUT"

            for j in range(i + 1, min(i + 1 + horizon, n)):
                if lows[j] <= sl:
                    exit_idx = j
                    exit_price = sl * (1.0 - slip_pct / 100.0)
                    reason = "SL"
                    break
                if highs[j] >= tp:
                    exit_idx = j
                    exit_price = tp * (1.0 - slip_pct / 100.0)
                    reason = "TP"
                    break

            gross = (exit_price - entry) * qty
            cost = (entry * qty) * (cost_pct / 100.0)
            net = gross - cost
            equity += net
            peak = max(peak, equity)
            dd = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

            trades.append({
                "entry_date": dates[i],
                "exit_date": dates[exit_idx],
                "prob": round(float(probs[i]), 4),
                "entry": round(entry, 2),
                "exit": round(exit_price, 2),
                "reason": reason,
                "gross_pnl": round(gross, 2),
                "cost": round(cost, 2),
                "net_pnl": round(net, 2),
                "equity": round(equity, 2),
            })

            # Jump past exit_idx so we NEVER overwrite an open position
            i = exit_idx + 1
        else:
            i += 1

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return {
            "Threshold": threshold,
            "Trades": 0,
            "Win %": 0.0,
            "Gross P&L": 0.0,
            "Costs": 0.0,
            "Net P&L": 0.0,
            "Return %": 0.0,
            "PF": 0.0,
            "Max DD %": 0.0,
        }, tdf

    wins = tdf[tdf["net_pnl"] > 0]
    losses = tdf[tdf["net_pnl"] <= 0]
    gp = float(wins["net_pnl"].sum())
    gl = float(abs(losses["net_pnl"].sum()))
    pf = round(gp / gl, 2) if gl > 0 else 999.0
    net_sum = equity - initial_capital

    return {
        "Threshold": threshold,
        "Trades": int(len(tdf)),
        "Win %": round((len(wins) / len(tdf)) * 100.0, 2),
        "Gross P&L": round(float(tdf["gross_pnl"].sum()), 0),
        "Costs": round(float(tdf["cost"].sum()), 0),
        "Net P&L": round(net_sum, 0),
        "Return %": round((net_sum / initial_capital) * 100.0, 2),
        "PF": pf,
        "Max DD %": round(max_dd, 2),
    }, tdf


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="15m Nifty ML Pipeline (2015–2021 Train -> 2022–2026 Test)")
    parser.add_argument("--csv", type=Path, default=Path("Data/NIFTY 50_15minute.csv"))
    parser.add_argument("--vix-csv", type=Path, default=Path("Data/INDIA VIX_15minute.csv"))
    parser.add_argument("--split-date", default="2022-01-01", help="Strict Out-of-Sample start date")
    parser.add_argument("--horizon", type=int, default=16, help="Max holding bars (16 x 15m = 4 hours)")
    parser.add_argument("--sl-mult", type=float, default=1.0, help="Stop-loss in ATR multiples")
    parser.add_argument("--rr", type=float, default=2.0, help="Reward:Risk ratio")
    parser.add_argument("--cost-pct", type=float, default=0.06, help="Round-trip transaction cost %%")
    parser.add_argument("--slippage-pct", type=float, default=0.02, help="Slippage %% per side")
    parser.add_argument("--out", type=Path, default=Path("ml_trades_oos.csv"))
    args = parser.parse_args()

    print(f"Loading {args.csv}...")
    raw = load_ohlc_csv(args.csv)
    is_daily = "day" in args.csv.name.lower() or "daily" in args.csv.name.lower()
    raw = merge_vix(raw, args.vix_csv, is_daily=is_daily)

    print("Building technical features + 22 candlestick pattern flags...")
    data, feature_cols = build_features(raw)
    data["target"] = make_long_labels(data, horizon=args.horizon, sl_mult=args.sl_mult, rr=args.rr)

    # Drop warmup NaNs and unusable tail rows
    data = data.dropna(subset=feature_cols + ["atr_14"]).copy()
    data = data[data["target"] != -1].reset_index(drop=True)

    split_ts = pd.Timestamp(args.split_date)
    train_df = data[data["date"] < split_ts].copy()
    # Purge last `horizon` bars of train so labels never peek into test period
    if len(train_df) > args.horizon:
        train_df = train_df.iloc[:-args.horizon].reset_index(drop=True)
    test_df = data[data["date"] >= split_ts].reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise SystemExit(
            f"Split resulted in empty set (train={len(train_df)}, test={len(test_df)}). "
            f"Check --split-date ({args.split_date}) or VIX timestamp alignment."
        )

    print(
        f"\nTotal usable bars: {len(data)} | Features: {len(feature_cols)}\n"
        f"TRAIN (In-Sample):      {len(train_df)} bars ({train_df['date'].iloc[0].date()} -> {train_df['date'].iloc[-1].date()}) | Positive rate: {train_df['target'].mean()*100:.2f}%\n"
        f"TEST  (Out-of-Sample):  {len(test_df)} bars ({test_df['date'].iloc[0].date()} -> {test_df['date'].iloc[-1].date()}) | Positive rate: {test_df['target'].mean()*100:.2f}%\n"
        f"Target: LONG +{args.sl_mult*args.rr:.1f}x ATR before -{args.sl_mult:.1f}x ATR within {args.horizon} bars\n"
        f"Costs: {args.cost_pct}% round-trip | Slippage: {args.slippage_pct}%/side\n"
    )

    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    print("Training HistGradientBoostingClassifier (regularized to limit overfitting)...")
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=200,
        l2_regularization=10.0,
        random_state=42,
    )
    model.fit(X_train, y_train)

    train_probs = model.predict_proba(X_train)[:, 1]
    test_probs = model.predict_proba(X_test)[:, 1]

    print(f"In-Sample  ROC-AUC: {roc_auc_score(y_train, train_probs):.4f}  (0.5000 = pure random coin flip)")
    print(f"Out-of-Sample ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}  <-- THE ONLY NUMBER THAT MATTERS!\n")

    print("=== OUT-OF-SAMPLE BACKTEST (2022 -> latest, UNTOUCHED DATA) ===")
    rows = []
    best_tdf = pd.DataFrame()
    best_net = -1e18
    for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        metrics, tdf = evaluate_predictions(
            test_df, test_probs, th, args.horizon, args.sl_mult, args.rr, args.cost_pct, args.slippage_pct
        )
        rows.append(metrics)
        if metrics["Trades"] > 0 and metrics["Net P&L"] > best_net:
            best_net = metrics["Net P&L"]
            best_tdf = tdf

    print(pd.DataFrame(rows).to_string(index=False))

    if not best_tdf.empty:
        best_tdf.to_csv(args.out, index=False)
        print(f"\nSaved best-threshold OOS trade log ({len(best_tdf)} trades) to: {args.out}")

    # Permutation importance strictly on TRAIN sample (keep test set 100% untouched!)
    print("\n=== TOP 15 FEATURES (Train-Set Permutation Importance) ===")
    sample_idx = np.linspace(0, len(X_train) - 1, min(5000, len(X_train)), dtype=int)
    imp = permutation_importance(
        model, X_train.iloc[sample_idx], y_train.iloc[sample_idx],
        scoring="roc_auc", n_repeats=5, random_state=42
    )
    imp_df = pd.DataFrame({"Feature": feature_cols, "Importance": imp.importances_mean})
    imp_df = imp_df.sort_values("Importance", ascending=False).head(15)
    print(imp_df.to_string(index=False))

    print(
        "\nRemember: At 2:1 R:R, you need >33.3% win rate BEFORE costs (and ~38-45% AFTER costs)\n"
        "to be consistently profitable. Compare Gross P&L vs Costs carefully!"
    )


if __name__ == "__main__":
    main()
