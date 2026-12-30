"""
Low-Turnover Systematic Strategy Tester (2015–2026, Nifty 50 & Sectors)
-----------------------------------------------------------------------
Compares 7 strategies strictly causally (signal at close of day `t` is applied
to day `t+1` return — ZERO look-ahead bias):

  1. FD_7pct                  : Constant 7.0%/yr benchmark (compounded daily)
  2. BuyHold_NIFTY50          : Passive 100% Nifty 50 index
  3. DMA200_Plus_Cash         : 100% Nifty if close > SMA(200), else 6.5%/yr cash
  4. VolTarget_12pct_Cash     : Target 12% ann. vol using 20d realized vol + cash
  5. VolTarget_VIX_Cash       : Target 12% ann. vol using INDIA VIX + cash
  6. SectorMom_Monthly_Top3   : Top 3 sectors (blended 6m/12m risk-adj momentum)
                                + 200 DMA trend filter, monthly rebalance
  7. SectorMom_Quarterly_Top3 : Same as #6, quarterly rebalance (lower churn/tax)

Notes on realism:
  - Turnover is TRUE ONE-WAY equity turnover (cash leg is NOT double-counted!).
  - Deadband (5%) actually holds the previous weight constant to prevent churn.
  - Evaluates separately on Full, In-Sample (2015–2021), and Out-of-Sample (2022–latest).
  - Real-world caveats: equity dividends are NOT in price-only Nifty CSVs (~1.2%/yr),
    and Indian STCG/LTCG taxes on rebalancing/FD interest are not subtracted.

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SECTOR_FILES = [
    "NIFTY BANK_day.csv",
    "NIFTY IT_day.csv",
    "NIFTY AUTO_day.csv",
    "NIFTY PHARMA_day.csv",
    "NIFTY FMCG_day.csv",
    "NIFTY METAL_day.csv",
    "NIFTY ENERGY_day.csv",
    "NIFTY INFRA_day.csv",
    "NIFTY MEDIA_day.csv",
    "NIFTY REALTY_day.csv",
    "NIFTY PSU BANK_day.csv",
    "NIFTY FIN SERVICE_day.csv",
    "NIFTY CONSUMPTION_day.csv",
    "NIFTY MNC_day.csv",
    "NIFTY PSE_day.csv",
]
# NOTE: NIFTY COMMODITIES_day.csv excluded (1,182 corrupted daily spikes >12%, e.g., +51.2% on 2015-11-10).


@dataclass
class StrategyResult:
    name: str
    equity: pd.Series        # Starts at 1.0 on day 0
    turnover: pd.Series      # Daily one-way equity turnover (fraction of portfolio)
    cost_frac: pd.Series     # Daily transaction cost (fraction of portfolio)


# ---------------------------------------------------------------------------
# Data Loading & Helpers
# ---------------------------------------------------------------------------

def load_close(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    # Normalize to date (strip time like 00:00:00) and remove duplicates
    df["date"] = df["date"].dt.normalize()
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    name = path.stem.replace("_day", "")
    return df.set_index("date")["close"].rename(name)


def daily_cash_rate(annual_rate: float) -> float:
    return (1.0 + annual_rate) ** (1.0 / 252.0) - 1.0


def apply_deadband(target_w: pd.Series, deadband: float) -> pd.Series:
    """Actually holds the previous weight constant when |target - current| < deadband."""
    vals = target_w.to_numpy(dtype=np.float64)
    out = np.empty_like(vals)
    cur = vals[0] if len(vals) else 0.0
    out[0] = cur
    for i in range(1, len(vals)):
        if np.isnan(vals[i]):
            out[i] = cur
        elif abs(vals[i] - cur) >= deadband or vals[i] in (0.0, 1.0):
            cur = vals[i]
            out[i] = cur
        else:
            out[i] = cur
    return pd.Series(out, index=target_w.index, name=target_w.name)


def single_asset_backtest(
    name: str,
    close: pd.Series,
    signal_weight: pd.Series,
    cash_yield: float,
    cost_pct: float,
) -> StrategyResult:
    """
    Strictly causal single-asset + cash backtest.
    `signal_weight[t]` is computed at close of day `t`, applied to day `t+1` return.
    Turnover is TRUE one-way turnover: `|w[t] - w[t-1]|` (cash leg NOT double-counted).
    """
    ret = close.pct_change().fillna(0.0)
    w = signal_weight.shift(1).fillna(0.0).clip(0.0, 1.0)
    cash_r = daily_cash_rate(cash_yield)

    # One-way turnover = change in equity weight (excluding initial entry on bar 0)
    dw = w.diff().abs().fillna(0.0)
    cost_frac = dw * cost_pct
    net_ret = w * ret + (1.0 - w) * cash_r - cost_frac

    equity = (1.0 + net_ret).cumprod()
    equity.name = name
    return StrategyResult(name=name, equity=equity, turnover=dw, cost_frac=cost_frac)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

def run_fd_7pct(dates: pd.DatetimeIndex, rate: float = 0.07) -> StrategyResult:
    r = daily_cash_rate(rate)
    eq = pd.Series((1.0 + r) ** np.arange(len(dates)), index=dates, name="FD_7pct")
    zeros = pd.Series(0.0, index=dates)
    return StrategyResult(name="FD_7pct", equity=eq, turnover=zeros, cost_frac=zeros)


def run_buy_hold(close: pd.Series) -> StrategyResult:
    ret = close.pct_change().fillna(0.0)
    eq = (1.0 + ret).cumprod()
    eq.name = "BuyHold_NIFTY50"
    zeros = pd.Series(0.0, index=close.index)
    return StrategyResult(name="BuyHold_NIFTY50", equity=eq, turnover=zeros, cost_frac=zeros)


def run_dma200_cash(close: pd.Series, cash_yield: float, cost_pct: float) -> StrategyResult:
    sma200 = close.rolling(200, min_periods=200).mean()
    sig_w = (close > sma200).astype(float)
    return single_asset_backtest("DMA200_Plus_Cash", close, sig_w, cash_yield, cost_pct)


def run_vol_target(
    name: str,
    close: pd.Series,
    ann_vol_series: pd.Series,
    target_vol: float,
    cash_yield: float,
    cost_pct: float,
    deadband: float,
) -> StrategyResult:
    raw_w = (target_vol / ann_vol_series.replace(0, np.nan)).clip(0.0, 1.0).fillna(0.0)
    adj_w = apply_deadband(raw_w, deadband=deadband)
    return single_asset_backtest(name, close, adj_w, cash_yield, cost_pct)


def run_sector_momentum(
    name: str,
    sector_closes: pd.DataFrame,
    freq: str,           # "M" for monthly, "Q" for quarterly
    top_k: int,
    cash_yield: float,
    cost_pct: float,
) -> tuple[StrategyResult, pd.DataFrame]:
    """
    Cross-sectional sector momentum rotation with 200 DMA safety filter.
    Rebalances on last trading day of each month/quarter; weights take effect
    on the NEXT trading day (`shift(1)` — ZERO look-ahead!).
    """
    rets = sector_closes.pct_change().fillna(0.0)
    sma200 = sector_closes.rolling(200, min_periods=200).mean()

    ret_126 = sector_closes.pct_change(126)
    vol_126 = rets.rolling(126, min_periods=126).std() * np.sqrt(252.0)
    ret_252 = sector_closes.pct_change(252)
    vol_252 = rets.rolling(252, min_periods=252).std() * np.sqrt(252.0)

    score = 0.5 * (ret_126 / vol_126.replace(0, np.nan)) + 0.5 * (ret_252 / vol_252.replace(0, np.nan))

    # Rebalance dates = last trading day of each period (month or quarter)
    period_tag = sector_closes.index.to_period(freq)
    is_rebal = period_tag != pd.Series(period_tag, index=sector_closes.index).shift(-1)
    rebal_dates = sector_closes.index[is_rebal.to_numpy()]

    weights_list = pd.DataFrame(0.0, index=sector_closes.index, columns=sector_closes.columns)
    cur_w = pd.Series(0.0, index=sector_closes.columns)
    latest_picks = pd.DataFrame()

    for dt in sector_closes.index:
        if dt in rebal_dates:
            s = score.loc[dt].dropna()
            if len(s) >= top_k:
                top_sectors = s.sort_values(ascending=False).head(top_k)
                new_w = pd.Series(0.0, index=sector_closes.columns)
                pick_rows = []
                for sec, sc in top_sectors.items():
                    above_200 = bool(sector_closes.loc[dt, sec] > sma200.loc[dt, sec])
                    alloc = (1.0 / top_k) if above_200 else 0.0
                    new_w[sec] = alloc
                    pick_rows.append({
                        "Sector": sec,
                        "Score": round(float(sc), 3),
                        "Close": round(float(sector_closes.loc[dt, sec]), 1),
                        "SMA200": round(float(sma200.loc[dt, sec]), 1),
                        "Above_200DMA": "YES" if above_200 else "NO -> CASH",
                    })
                cur_w = new_w
                latest_picks = pd.DataFrame(pick_rows)
        weights_list.loc[dt] = cur_w

    # Apply weights starting the NEXT trading day
    eff_w = weights_list.shift(1).fillna(0.0)
    cash_w = (1.0 - eff_w.sum(axis=1)).clip(lower=0.0)
    cash_r = daily_cash_rate(cash_yield)

    # True ONE-WAY equity turnover = 0.5 * sum(|Δw_equity|) + 0.5 * |Δcash|
    # Wait: even cleaner -> buys only (sum of positive equity weight changes) + sells/2:
    # Exact one-way turnover for rebalances between equity and cash is:
    #   max(sum(positive equity Δw), sum(negative equity Δw))
    dw_eq = eff_w.diff().fillna(0.0)
    buys = dw_eq.clip(lower=0.0).sum(axis=1)
    sells = (-dw_eq.clip(upper=0.0)).sum(axis=1)
    one_way_turnover = np.maximum(buys, sells)

    cost_frac = one_way_turnover * cost_pct
    net_ret = (eff_w * rets).sum(axis=1) + cash_w * cash_r - cost_frac
    eq = (1.0 + net_ret).cumprod()
    eq.name = name

    return StrategyResult(name=name, equity=eq, turnover=one_way_turnover, cost_frac=cost_frac), latest_picks


# ---------------------------------------------------------------------------
# Metrics & Reporting
# ---------------------------------------------------------------------------

def evaluate_period(
    results: list[StrategyResult],
    start: pd.Timestamp,
    end: pd.Timestamp,
    fd_cagr: float = 7.0,
    capital: float = 100_000.0,
    rf_annual: float = 0.065,
) -> pd.DataFrame:
    rows = []
    for res in results:
        eq = res.equity.loc[start:end].dropna()
        if len(eq) < 2:
            continue
        eq_norm = eq / eq.iloc[0]
        rets = eq_norm.pct_change().dropna()
        years = max((eq_norm.index[-1] - eq_norm.index[0]).days / 365.25, 1e-9)

        cagr = (eq_norm.iloc[-1] ** (1.0 / years) - 1.0) * 100.0
        total_ret = (eq_norm.iloc[-1] - 1.0) * 100.0
        final_val = capital * eq_norm.iloc[-1]

        peak = eq_norm.cummax()
        max_dd = ((eq_norm / peak) - 1.0).min() * 100.0
        ann_vol = rets.std(ddof=1) * np.sqrt(252.0) * 100.0

        rf_daily = daily_cash_rate(rf_annual)
        excess = rets - rf_daily
        sharpe = (excess.mean() / rets.std(ddof=1)) * np.sqrt(252.0) if rets.std(ddof=1) > 0 else 0.0

        to_sub = res.turnover.loc[eq_norm.index[1]:eq_norm.index[-1]]
        cost_sub = res.cost_frac.loc[eq_norm.index[1]:eq_norm.index[-1]]
        avg_to_yr = to_sub.sum() / years
        # Dollar costs relative to 1L invested (scaled along portfolio equity)
        est_costs = (cost_sub * eq_norm.shift(1).fillna(1.0) * capital).sum()

        rows.append({
            "Strategy": res.name,
            "CAGR%": round(cagr, 2),
            "Final_1L": round(final_val, 0),
            "TotRet%": round(total_ret, 2),
            "MaxDD%": round(max_dd, 2),
            "AnnVol%": round(ann_vol, 2),
            "Sharpe": round(sharpe, 2),
            "Turn/Yr": round(avg_to_yr, 2),
            "Costs_INR": round(est_costs, 0),
            "Beat_FD": "YES" if cagr > fd_cagr else "NO",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-turnover systematic Nifty 50 & sector rotation test")
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument("--start-date", default="2015-01-01", help="Common evaluation start date")
    parser.add_argument("--oos-date", default="2022-01-01", help="Out-of-Sample split date")
    parser.add_argument("--cash-yield", type=float, default=0.065, help="Idle cash annual yield (default 6.5%)")
    parser.add_argument("--fd-rate", type=float, default=0.070, help="FD benchmark annual rate (default 7.0%)")
    parser.add_argument("--cost-pct", type=float, default=0.001, help="One-way txn cost (0.001 = 0.10%)")
    parser.add_argument("--target-vol", type=float, default=0.12, help="Annualized volatility target (default 12%)")
    parser.add_argument("--deadband", type=float, default=0.05, help="Vol-target rebalance deadband (default 5%)")
    parser.add_argument("--out", type=Path, default=Path("low_turnover_equity.csv"))
    args = parser.parse_args()

    nifty_path = args.data_dir / "NIFTY 50_day.csv"
    vix_path = args.data_dir / "INDIA VIX_day.csv"
    if not nifty_path.exists():
        raise SystemExit(f"Missing required file: {nifty_path}")

    nifty = load_close(nifty_path)
    vix = load_close(vix_path) if vix_path.exists() else pd.Series(dtype=float)

    # Load all available core sector CSVs
    sectors: dict[str, pd.Series] = {}
    for fname in SECTOR_FILES:
        fpath = args.data_dir / fname
        if fpath.exists():
            sectors[fname.replace("_day.csv", "")] = load_close(fpath)
    sector_df = pd.DataFrame(sectors).reindex(nifty.index).ffill()

    # Align Nifty & VIX on common index for evaluation
    common_idx = nifty.index
    if not vix.empty:
        vix_aligned = vix.reindex(common_idx).ffill()
    else:
        vix_aligned = pd.Series(np.nan, index=common_idx)

    # Compute strategies on FULL available history first (so 200/252-day SMAs are warmed up before 2015!)
    realized_vol20 = nifty.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252.0)

    results: list[StrategyResult] = [
        run_fd_7pct(common_idx, rate=args.fd_rate),
        run_buy_hold(nifty),
        run_dma200_cash(nifty, cash_yield=args.cash_yield, cost_pct=args.cost_pct),
        run_vol_target(
            "VolTarget_12pct_Cash", nifty, realized_vol20, args.target_vol,
            args.cash_yield, args.cost_pct, args.deadband
        ),
        run_vol_target(
            "VolTarget_VIX_Cash", nifty, vix_aligned / 100.0, args.target_vol,
            args.cash_yield, args.cost_pct, args.deadband
        ),
    ]

    latest_monthly_picks = pd.DataFrame()
    if len(sector_df.columns) >= 3:
        m_res, latest_monthly_picks = run_sector_momentum(
            "SectorMom_Monthly_Top3", sector_df, "M", 3, args.cash_yield, args.cost_pct
        )
        q_res, _ = run_sector_momentum(
            "SectorMom_Quarterly_Top3", sector_df, "Q", 3, args.cash_yield, args.cost_pct
        )
        results.extend([m_res, q_res])
    else:
        print("Warning: fewer than 3 sector CSVs found; skipping sector momentum strategies.")

    # Common evaluation window starting >= start_date (with all strategies present)
    eval_start = max(pd.Timestamp(args.start_date), nifty.index[252])
    eval_end = nifty.index[-1]
    oos_ts = pd.Timestamp(args.oos_date)
    is_end = nifty.index[nifty.index < oos_ts][-1]
    oos_start = nifty.index[nifty.index >= oos_ts][0]

    print(
        f"Loaded NIFTY 50 ({len(nifty)} days) + {len(sector_df.columns)} sectors\n"
        f"Eval Window : {eval_start.date()} -> {eval_end.date()}\n"
        f"Cash Yield  : {args.cash_yield*100:.2f}%/yr | FD Benchmark: {args.fd_rate*100:.2f}%/yr\n"
        f"One-way Cost: {args.cost_pct*100:.2f}% | Target Vol: {args.target_vol*100:.0f}% (deadband {args.deadband*100:.0f}%)\n"
    )

    periods = [
        (f"FULL ({eval_start.date()} -> {eval_end.date()})", eval_start, eval_end),
        (f"IN-SAMPLE ({eval_start.date()} -> {is_end.date()})", eval_start, is_end),
        (f"OUT-OF-SAMPLE ({oos_start.date()} -> {eval_end.date()})", oos_start, eval_end),
    ]

    for label, p_start, p_end in periods:
        print(f"=== {label} ===")
        tbl = evaluate_period(results, p_start, p_end, fd_cagr=args.fd_rate * 100.0)
        print(tbl.to_string(index=False))
        print()

    # Export equity curves normalized to INR 1,00,000 at eval_start
    eq_df = pd.DataFrame(
        {r.name: (r.equity.loc[eval_start:eval_end] / r.equity.loc[eval_start:eval_end].iloc[0]) * 100_000.0 for r in results}
    )
    try:
        eq_df.to_csv(args.out)
        print(f"Saved daily equity curves (INR 1,00,000 base) to: {args.out}")
    except OSError as exc:
        print(f"Could not save equity CSV to '{args.out}': {exc}")

    if not latest_monthly_picks.empty:
        print("\n=== LATEST MONTH-END TOP 3 SECTORS (Informational Only — Not Financial Advice) ===")
        print(latest_monthly_picks.to_string(index=False))

    print(
        "\nCaveats: Price-only index CSVs exclude Nifty dividends (~1.2%/yr).\n"
        "Real-world returns also incur Indian STCG/LTCG taxes on rebalancing and tax on FD interest."
    )


if __name__ == "__main__":
    main()
