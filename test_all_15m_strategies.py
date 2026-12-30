"""
Exhaustive 24-Strategy 15-Min Nifty 50 Tester + Top-K Ensemble Combiner
-----------------------------------------------------------------------
Tests 24 distinct Nifty 50 15-minute strategies/indicators/algorithms
INDIVIDUALLY on 2015-2026 data (strict 15:15 IST EOD exit, zero overwrite bug,
realistic 0.06% round-trip cost + 0.02%/side slippage).

Leak-free combination protocol:
  1. Score and rank ALL 24 strategies strictly on IN-SAMPLE (2015-2021).
  2. Pick the Top-ranked In-Sample strategies (without peeking at 2022-2026!).
  3. Build 3 combined consensus models (Top3 Vote>=2, Top5 Vote>=2, Top5 Vote>=3)
     and evaluate them on untouched OUT-OF-SAMPLE (2022-2026).

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_15m_strategies import compute_supertrend, load_15m


# ---------------------------------------------------------------------------
# Technical Indicators
# ---------------------------------------------------------------------------

def compute_adx(h: pd.Series, l: pd.Series, c: pd.Series, period: int = 14) -> pd.Series:
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=h.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    mdi = 100.0 * pd.Series(mdm, index=h.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def compute_psar(high: np.ndarray, low: np.ndarray, step: float = 0.02, max_af: float = 0.20) -> np.ndarray:
    """Returns direction array: +1 bullish, -1 bearish."""
    n = len(high)
    psar = np.zeros(n)
    bull = np.ones(n, dtype=np.int8)
    af = step
    ep = high[0]
    psar[0] = low[0]

    for i in range(1, n):
        prev_bull = bull[i - 1]
        cand = psar[i - 1] + af * (ep - psar[i - 1])
        if prev_bull == 1:
            if i >= 2:
                cand = min(cand, low[i - 1], low[i - 2])
            if low[i] < cand:
                bull[i] = -1
                psar[i] = ep
                ep = low[i]
                af = step
            else:
                bull[i] = 1
                psar[i] = cand
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + step, max_af)
        else:
            if i >= 2:
                cand = max(cand, high[i - 1], high[i - 2])
            if high[i] > cand:
                bull[i] = 1
                psar[i] = ep
                ep = high[i]
                af = step
            else:
                bull[i] = -1
                psar[i] = cand
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + step, max_af)
    return bull


def compute_rsi(c: pd.Series, period: int = 14) -> pd.Series:
    d = c.diff()
    ag = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    al = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    return (100.0 - 100.0 / (1.0 + ag / al.replace(0, np.nan))).fillna(50.0)


def build_all_signals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Precomputes all indicators and returns causal signal matrix (+1 / -1 / 0) for 24 strategies."""
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    out["day"] = out["date"].dt.date
    out["hhmm"] = out["date"].dt.hour * 100 + out["date"].dt.minute

    # Daily references (shifted by 1 day -> strictly previous day)
    daily = out.groupby("day").agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
    daily[["pdh", "pdl", "pdc"]] = daily[["dh", "dl", "dc"]].shift(1)
    pdh = out["day"].map(daily["pdh"])
    pdl = out["day"].map(daily["pdl"])
    pdc = out["day"].map(daily["pdc"])
    pdr = pdh - pdl
    cam_h3 = pdc + pdr * (1.1 / 4.0)
    cam_h4 = pdc + pdr * (1.1 / 2.0)
    cam_l3 = pdc - pdr * (1.1 / 4.0)
    cam_l4 = pdc - pdr * (1.1 / 2.0)

    # Opening bar (09:15)
    open_bar = out[out["hhmm"] == 915].groupby("day").first()
    orb_o = out["day"].map(open_bar["open"])
    orb_h = out["day"].map(open_bar["high"])
    orb_l = out["day"].map(open_bar["low"])
    orb_c = out["day"].map(open_bar["close"])
    gap_pct = (orb_o - pdc) / pdc.replace(0, np.nan)

    # Core indicators
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    ema9 = c.ewm(span=9, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()

    macd_l = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_s = macd_l.ewm(span=9, adjust=False).mean()

    st_10_3 = pd.Series(compute_supertrend(h.to_numpy(), l.to_numpy(), c.to_numpy(), 10, 3.0), index=out.index)
    st_7_3 = pd.Series(compute_supertrend(h.to_numpy(), l.to_numpy(), c.to_numpy(), 7, 3.0), index=out.index)
    psar_dir = pd.Series(compute_psar(h.to_numpy(), l.to_numpy()), index=out.index)

    # Ichimoku Cloud (current Senkou A/B shifted forward 26 bars as standard)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2.0).shift(26)
    kumo_top = np.maximum(span_a, span_b)
    kumo_bot = np.minimum(span_a, span_b)

    rsi14 = compute_rsi(c, 14)
    rsi_lo14, rsi_hi14 = rsi14.rolling(14).min(), rsi14.rolling(14).max()
    stoch_rsi = ((rsi14 - rsi_lo14) / (rsi_hi14 - rsi_lo14).replace(0, np.nan)).fillna(0.5) * 100.0
    srsi_k = stoch_rsi.rolling(3).mean()
    srsi_d = srsi_k.rolling(3).mean()

    # Vectorized Aroon (fast!)
    def aroon(period: int) -> tuple[pd.Series, pd.Series]:
        up = h.rolling(period).apply(lambda x: (np.argmax(x) + 1) / period * 100.0, raw=True)
        dn = l.rolling(period).apply(lambda x: (np.argmin(x) + 1) / period * 100.0, raw=True)
        return up, dn

    aroon14_u, aroon14_d = aroon(14)
    aroon25_u, aroon25_d = aroon(25)

    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(14).mean()
    # Fast MAD proxy via std * sqrt(2/pi) -> ~50x faster than rolling .apply on 70k bars
    tp_mad = tp.rolling(14).std() * 0.79788456
    cci14 = ((tp - tp_sma) / (0.015 * tp_mad.replace(0, np.nan))).fillna(0.0)

    hh14, ll14 = h.rolling(14).max(), l.rolling(14).min()
    will_r = (-100.0 * (hh14 - c) / (hh14 - ll14).replace(0, np.nan)).fillna(-50.0)

    adx14 = compute_adx(h, l, c, 14)
    don_hi = h.rolling(20).max().shift(1)
    don_lo = l.rolling(20).min().shift(1)

    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_u = bb_mid + 2.0 * bb_std
    bb_l = bb_mid - 2.0 * bb_std
    bb_w = (4.0 * bb_std) / bb_mid.replace(0, np.nan)
    bb_thr = bb_w.rolling(100).quantile(0.20).shift(1)

    kelt_u = ema20 + 1.5 * out["atr14"]
    kelt_l = ema20 - 1.5 * out["atr14"]

    rng = h - l
    is_nr7_or_ib = (rng <= rng.rolling(7).min()) | ((h <= h.shift(1)) & (l >= l.shift(1)))
    setup_nr7 = is_nr7_or_ib.shift(1).fillna(False)

    def sig_from_bool(long_cond: pd.Series, short_cond: pd.Series) -> np.ndarray:
        arr = np.zeros(len(out), dtype=np.int8)
        arr[long_cond.fillna(False).to_numpy()] = 1
        arr[short_cond.fillna(False).to_numpy()] = -1
        return arr

    signals: dict[str, np.ndarray] = {}

    # A. Trend & Crossovers
    signals["EMA_9_21_Cross"] = sig_from_bool((ema9 > ema21) & (ema9.shift(1) <= ema21.shift(1)), (ema9 < ema21) & (ema9.shift(1) >= ema21.shift(1)))
    signals["EMA_20_50_Cross"] = sig_from_bool((ema20 > ema50) & (ema20.shift(1) <= ema50.shift(1)), (ema20 < ema50) & (ema20.shift(1) >= ema50.shift(1)))
    signals["MACD_Cross"] = sig_from_bool((macd_l > macd_s) & (macd_l.shift(1) <= macd_s.shift(1)), (macd_l < macd_s) & (macd_l.shift(1) >= macd_s.shift(1)))
    signals["Supertrend_10_3"] = sig_from_bool((st_10_3 == 1) & (st_10_3.shift(1) == -1), (st_10_3 == -1) & (st_10_3.shift(1) == 1))
    signals["Supertrend_7_3"] = sig_from_bool((st_7_3 == 1) & (st_7_3.shift(1) == -1), (st_7_3 == -1) & (st_7_3.shift(1) == 1))
    signals["Parabolic_SAR"] = sig_from_bool((psar_dir == 1) & (psar_dir.shift(1) == -1), (psar_dir == -1) & (psar_dir.shift(1) == 1))
    signals["Ichimoku_Kumo_Break"] = sig_from_bool((c > kumo_top) & (c.shift(1) <= kumo_top.shift(1)), (c < kumo_bot) & (c.shift(1) >= kumo_bot.shift(1)))

    # B. Momentum & Oscillators
    signals["RSI_14_MeanRevert"] = sig_from_bool((rsi14 > 30) & (rsi14.shift(1) <= 30), (rsi14 < 70) & (rsi14.shift(1) >= 70))
    signals["RSI_14_TrendZone"] = sig_from_bool((rsi14 > 55) & (rsi14.shift(1) <= 55), (rsi14 < 45) & (rsi14.shift(1) >= 45))
    signals["StochRSI_Aroon"] = sig_from_bool(
        (aroon14_u > aroon14_d) & (srsi_k > srsi_d) & (srsi_k.shift(1) <= srsi_d.shift(1)) & (srsi_k < 40),
        (aroon14_d > aroon14_u) & (srsi_k < srsi_d) & (srsi_k.shift(1) >= srsi_d.shift(1)) & (srsi_k > 60),
    )
    signals["CCI_14_Reversal"] = sig_from_bool((cci14 > -100) & (cci14.shift(1) <= -100), (cci14 < 100) & (cci14.shift(1) >= 100))
    signals["Williams_R_Reversal"] = sig_from_bool((will_r > -80) & (will_r.shift(1) <= -80), (will_r < -20) & (will_r.shift(1) >= -20))
    signals["Aroon_Cross"] = sig_from_bool((aroon25_u > aroon25_d) & (aroon25_u.shift(1) <= aroon25_d.shift(1)), (aroon25_d > aroon25_u) & (aroon25_d.shift(1) <= aroon25_u.shift(1)))

    # C. Volatility & Channel Breakouts
    signals["Donchian_20_ADX"] = sig_from_bool((adx14 > 20) & (c > don_hi) & (c.shift(1) <= don_hi.shift(1)), (adx14 > 20) & (c < don_lo) & (c.shift(1) >= don_lo.shift(1)))
    signals["Bollinger_MeanRevert"] = sig_from_bool((c.shift(1) < bb_l.shift(1)) & (c > bb_l), (c.shift(1) > bb_u.shift(1)) & (c < bb_u))
    sqz_prev = (bb_w <= bb_thr).shift(1).fillna(False)
    signals["BB_Squeeze_Breakout"] = sig_from_bool(sqz_prev & (c > bb_u), sqz_prev & (c < bb_l))
    signals["Keltner_Breakout"] = sig_from_bool((c > kelt_u) & (c.shift(1) <= kelt_u.shift(1)), (c < kelt_l) & (c.shift(1) >= kelt_l.shift(1)))
    signals["NR7_InsideBar"] = sig_from_bool(setup_nr7 & (c > h.shift(1)), setup_nr7 & (c < l.shift(1)))

    # D. Session, Pivots & Price Action
    after_orb = out["hhmm"] >= 930
    signals["ORB_15m"] = sig_from_bool(after_orb & (c > orb_h) & (c.shift(1) <= orb_h), after_orb & (c < orb_l) & (c.shift(1) >= orb_l))
    signals["ORB_15m_Trend"] = sig_from_bool(after_orb & (c > orb_h) & (c.shift(1) <= orb_h) & (c > ema50), after_orb & (c < orb_l) & (c.shift(1) >= orb_l) & (c < ema50))
    signals["Camarilla_H3_L3_Fade"] = sig_from_bool((l <= cam_l3) & (c > cam_l3) & (cci14 > -100), (h >= cam_h3) & (c < cam_h3) & (cci14 < 100))
    signals["Camarilla_H4_L4_Break"] = sig_from_bool((c > cam_h4) & (c.shift(1) <= cam_h4), (c < cam_l4) & (c.shift(1) >= cam_l4))
    signals["PDH_PDL_Breakout"] = sig_from_bool((c > pdh) & (c.shift(1) <= pdh), (c < pdl) & (c.shift(1) >= pdl))
    is_open_bar = out["hhmm"] == 915
    signals["Gap_Fade"] = sig_from_bool(is_open_bar & (gap_pct <= -0.0025) & (orb_c > orb_o), is_open_bar & (gap_pct >= 0.0025) & (orb_c < orb_o))

    return out, signals


# ---------------------------------------------------------------------------
# Fast Single-Position Intraday Backtester (EOD 15:15 Square-Off)
# ---------------------------------------------------------------------------

def backtest_signal_array(
    df: pd.DataFrame,
    sig_arr: np.ndarray,
    name: str,
    cost_pct: float = 0.06,
    slip_pct: float = 0.02,
    initial_capital: float = 100_000.0,
    risk_pct: float = 1.0,
    sl_atr: float = 1.5,
    rr: float = 2.0,
) -> dict:
    days = df["day"].to_numpy()
    hhmm = df["hhmm"].to_numpy()
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atrs = df["atr14"].to_numpy(dtype=np.float64)

    equity = initial_capital
    peak = equity
    max_dd = 0.0
    gross_list = []
    cost_list = []
    net_list = []

    pos = 0
    entry = sl = tp = qty = 0.0
    n = len(df)

    for i in range(105, n):
        d = days[i]
        t = hhmm[i]

        if pos != 0:
            exit_px = 0.0
            closed = False
            is_last = (i == n - 1) or (days[i + 1] != d) or (t >= 1515)

            if pos == 1:
                if lows[i] <= sl:
                    exit_px = sl * (1.0 - slip_pct / 100.0)
                    closed = True
                elif highs[i] >= tp:
                    exit_px = tp * (1.0 - slip_pct / 100.0)
                    closed = True
                elif is_last:
                    exit_px = closes[i] * (1.0 - slip_pct / 100.0)
                    closed = True
            else:
                if highs[i] >= sl:
                    exit_px = sl * (1.0 + slip_pct / 100.0)
                    closed = True
                elif lows[i] <= tp:
                    exit_px = tp * (1.0 + slip_pct / 100.0)
                    closed = True
                elif is_last:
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
                continue

        if pos == 0 and t < 1445 and np.isfinite(atrs[i]) and atrs[i] > 0 and equity > 0:
            sig = int(sig_arr[i])
            if sig != 0:
                stop_dist = sl_atr * atrs[i]
                entry = closes[i] * (1.0 + slip_pct / 100.0 if sig == 1 else 1.0 - slip_pct / 100.0)
                sl = entry - stop_dist if sig == 1 else entry + stop_dist
                tp = entry + stop_dist * rr if sig == 1 else entry - stop_dist * rr
                qty = max((equity * (risk_pct / 100.0)) / stop_dist, 0.0)
                if qty > 0:
                    pos = sig

    n_tr = len(net_list)
    if n_tr == 0:
        return {"Strategy": name, "Trades": 0, "Win%": 0.0, "Gross": 0.0, "Costs": 0.0, "Net P&L": 0.0, "Ret%": 0.0, "PF": 0.0, "MaxDD%": 0.0}

    net_arr = np.array(net_list)
    wins = net_arr[net_arr > 0]
    losses = net_arr[net_arr <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gp / gl, 2) if gl > 0 else 999.0

    return {
        "Strategy": name,
        "Trades": n_tr,
        "Win%": round((len(wins) / n_tr) * 100.0, 2),
        "Gross": round(float(np.sum(gross_list)), 0),
        "Costs": round(float(np.sum(cost_list)), 0),
        "Net P&L": round(equity - initial_capital, 0),
        "Ret%": round(((equity / initial_capital) - 1.0) * 100.0, 2),
        "PF": pf,
        "MaxDD%": round(max_dd, 2),
    }


def make_vote_signal(sig_dict: dict[str, np.ndarray], names: list[str], min_votes: int) -> np.ndarray:
    mat = np.column_stack([sig_dict[n] for n in names]).astype(np.int16)
    pos_votes = (mat == 1).sum(axis=1)
    neg_votes = (mat == -1).sum(axis=1)
    out = np.zeros(len(mat), dtype=np.int8)
    out[(pos_votes >= min_votes) & (neg_votes == 0)] = 1
    out[(neg_votes >= min_votes) & (pos_votes == 0)] = -1
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Test 24 Nifty 50 15m strategies individually & combine Top-K")
    parser.add_argument("--csv", type=Path, default=Path("Data/NIFTY 50_15minute.csv"))
    parser.add_argument("--split-date", default="2022-01-01")
    parser.add_argument("--cost-pct", type=float, default=0.06)
    parser.add_argument("--slippage-pct", type=float, default=0.02)
    args = parser.parse_args()

    print(f"Loading {args.csv}...")
    raw = load_15m(args.csv)
    print("Computing indicators & signals for all 24 strategies...")
    df, all_sigs = build_all_signals(raw)

    split_ts = pd.Timestamp(args.split_date)
    tr_mask = (df["date"] < split_ts).to_numpy()
    te_mask = (df["date"] >= split_ts).to_numpy()

    train_df = df[tr_mask].reset_index(drop=True)
    test_df = df[te_mask].reset_index(drop=True)

    print(
        f"Loaded {len(df)} bars ({df['date'].iloc[0].date()} -> {df['date'].iloc[-1].date()})\n"
        f"IN-SAMPLE : {len(train_df)} bars | OUT-OF-SAMPLE: {len(test_df)} bars\n"
        f"Costs: {args.cost_pct}% round-trip | Slippage: {args.slippage_pct}%/side | EOD Exit: 15:15 IST\n"
    )

    is_rows = []
    oos_rows = []
    for name, sig_arr in all_sigs.items():
        is_rows.append(backtest_signal_array(train_df, sig_arr[tr_mask], name, args.cost_pct, args.slippage_pct))
        oos_rows.append(backtest_signal_array(test_df, sig_arr[te_mask], name, args.cost_pct, args.slippage_pct))

    is_df = pd.DataFrame(is_rows).sort_values(["Net P&L", "PF"], ascending=False).reset_index(drop=True)
    oos_df = pd.DataFrame(oos_rows).sort_values(["Net P&L", "PF"], ascending=False).reset_index(drop=True)

    print("=== PART 1: ALL 24 STRATEGIES INDIVIDUALLY (IN-SAMPLE 2015-2021) ===")
    print(is_df.to_string(index=False))

    print("\n=== PART 2: ALL 24 STRATEGIES INDIVIDUALLY (OUT-OF-SAMPLE 2022-2026) ===")
    print(oos_df.to_string(index=False))

    # Pick Top-K strictly from IN-SAMPLE (2015-2021) WITHOUT peeking at 2022-2026!
    # Also ensure selected strategies actually had >= 100 trades in-sample so tiny flukes aren't picked
    eligible_is = is_df[is_df["Trades"] >= 100]["Strategy"].tolist()
    top3 = eligible_is[:3]
    top5 = eligible_is[:5]

    print(f"\nTop 3 selected STRICTLY from In-Sample (>=100 trades): {top3}")
    print(f"Top 5 selected STRICTLY from In-Sample (>=100 trades): {top5}")

    combos = {
        "Combo_Top3_Any1": make_vote_signal(all_sigs, top3, 1),
        "Combo_Top3_Vote2": make_vote_signal(all_sigs, top3, 2),
        "Combo_Top5_Vote2": make_vote_signal(all_sigs, top5, 2),
        "Combo_Top5_Vote3": make_vote_signal(all_sigs, top5, 3),
    }

    combo_rows = []
    for cname, csig in combos.items():
        m_is = backtest_signal_array(train_df, csig[tr_mask], cname, args.cost_pct, args.slippage_pct)
        m_oos = backtest_signal_array(test_df, csig[te_mask], cname, args.cost_pct, args.slippage_pct)
        combo_rows.append({"Segment": "In-Sample (2015-21)", **m_is})
        combo_rows.append({"Segment": "Out-Sample (2022-26)", **m_oos})

    print("\n=== PART 3: COMBINED TOP STRATEGIES (IN-SAMPLE & OUT-OF-SAMPLE) ===")
    print(pd.DataFrame(combo_rows).to_string(index=False))


if __name__ == "__main__":
    main()
