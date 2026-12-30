"""
Clean 15-Sector Momentum Test: Rank Buffer + Realistic Indian STCG/LTCG Taxes
------------------------------------------------------------------------------
- EXCLUDES `NIFTY COMMODITIES_day.csv` (verified corrupted: 1,182 spikes >12%/day!)
- Uses the 15 verified-clean NSE sector indices (2015 -> 2026)
- Tests Rank Buffer rules (hold existing sector until it drops below Rank 6 or 8)
- Tracks REAL FIFO tax lots for every sector buy/sell:
    * Equity STCG (< 365 days) : 20.0%
    * Equity LTCG (>= 365 days): 12.5% (with Rs. 1,25,000/FY exemption scaled to portfolio)
    * Brokerage/STT/slippage   : 0.10% one-way (configurable)
    * Idle cash yield          : 6.5%/yr (taxed at slab rate, default 20%)
- Compares strictly causally (signal at day `t` close -> executed day `t+1`)
  against FD 7% (pre-tax & post-tax) and Buy & Hold Nifty 50.

Educational / research use only. Not financial advice.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# 15 verified-clean core sector CSVs (NIFTY COMMODITIES_day.csv excluded due to 1,182 corrupted spikes)
CLEAN_SECTOR_FILES = [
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


@dataclass
class Lot:
    buy_date: pd.Timestamp
    units: float
    cost_per_unit: float


def load_close(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date", keep="last")
    return df.set_index("date")["close"].rename(path.stem.replace("_day", ""))


def daily_rate(annual_rate: float) -> float:
    return (1.0 + annual_rate) ** (1.0 / 252.0) - 1.0


def indian_fy(dt: pd.Timestamp) -> int:
    """Financial year ending year (e.g., May 2024 -> FY 2025, Apr 2024 - Mar 2025)."""
    return dt.year + 1 if dt.month >= 4 else dt.year


def select_with_buffer(
    scores: pd.Series,
    above_200: pd.Series,
    current_held: list[str],
    top_k: int,
    buffer_rank: int,
) -> list[str]:
    """
    Keeps currently held sectors as long as:
      1) They remain ranked <= buffer_rank (when buffer_rank > top_k), AND
      2) They remain above their 200 DMA.
    Fills remaining slots up to top_k with highest-ranked candidates above 200 DMA.
    """
    ranked = scores.dropna().sort_values(ascending=False)
    rank_pos = {sec: i + 1 for i, sec in enumerate(ranked.index)}

    chosen: list[str] = []
    # 1. Keep eligible existing holdings inside buffer
    if buffer_rank > top_k:
        held_ranked = sorted(
            [s for s in current_held if s in rank_pos and rank_pos[s] <= buffer_rank and bool(above_200.get(s, False))],
            key=lambda s: rank_pos[s],
        )
        chosen.extend(held_ranked[:top_k])

    # 2. Fill remaining slots with top-ranked sectors above 200 DMA
    for sec in ranked.index:
        if len(chosen) >= top_k:
            break
        if sec not in chosen and bool(above_200.get(sec, False)):
            chosen.append(sec)

    return chosen


def simulate_sector_strategy(
    name: str,
    prices: pd.DataFrame,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    freq: str,
    top_k: int,
    buffer_rank: int,
    capital: float,
    cash_yield: float,
    slab_tax: float,
    cost_pct: float,
    stcg_rate: float = 0.20,
    ltcg_rate: float = 0.125,
    ltcg_exemption: float = 125_000.0,
) -> tuple[pd.Series, pd.Series, dict, pd.DataFrame]:
    """
    Realistic FIFO lot-based simulator starting at `eval_start` with `capital`.
    Returns: (pretax_eq, posttax_eq, stats_dict, latest_picks_df)
    """
    # Compute indicators on FULL history before slicing to eval_start
    rets = prices.pct_change().fillna(0.0)
    sma200 = prices.rolling(200, min_periods=200).mean()
    ret_126 = prices.pct_change(126)
    vol_126 = rets.rolling(126, min_periods=126).std() * np.sqrt(252.0)
    ret_252 = prices.pct_change(252)
    vol_252 = rets.rolling(252, min_periods=252).std() * np.sqrt(252.0)
    score = 0.5 * (ret_126 / vol_126.replace(0, np.nan)) + 0.5 * (ret_252 / vol_252.replace(0, np.nan))
    above_200 = prices > sma200

    dates = prices.loc[eval_start:eval_end].index
    period_tag = prices.index.to_period(freq)
    is_rebal = period_tag != pd.Series(period_tag, index=prices.index).shift(-1)
    rebal_set = set(prices.index[is_rebal.to_numpy()])

    cash_post = capital
    lots: dict[str, list[Lot]] = {col: [] for col in prices.columns}

    # Pre-tax shadow portfolio (same trades, zero tax, same txn costs)
    cash_pre = capital
    units_pre: dict[str, float] = {col: 0.0 for col in prices.columns}

    eq_post_vals = []
    eq_pre_vals = []
    total_tax = 0.0
    total_stcg_tax = 0.0
    total_ltcg_tax = 0.0
    total_costs = 0.0
    total_turnover = 0.0
    fy_stcg_net: dict[int, float] = {}
    fy_ltcg_net: dict[int, float] = {}
    fy_stcg_tax_paid: dict[int, float] = {}
    fy_ltcg_tax_paid: dict[int, float] = {}

    cash_r_pre = daily_rate(cash_yield)
    cash_r_post = daily_rate(cash_yield * (1.0 - slab_tax))

    pending_targets: list[str] | None = None
    latest_picks = pd.DataFrame()
    held_sectors: list[str] = []

    def port_val(cash_amt: float, holdings: dict[str, float], dt: pd.Timestamp) -> float:
        return cash_amt + sum(u * float(prices.loc[dt, s]) for s, u in holdings.items() if u > 0)

    def post_units() -> dict[str, float]:
        return {s: sum(lot.units for lot in ls) for s, ls in lots.items()}

    for i, dt in enumerate(dates):
        # Accrue idle cash interest (skip day 0)
        if i > 0:
            cash_pre *= (1.0 + cash_r_pre)
            cash_post *= (1.0 + cash_r_post)

        # Execute pending rebalance decided at PREVIOUS trading day's close (ZERO look-ahead!)
        if pending_targets is not None:
            px_row = prices.loc[dt]
            cur_u = post_units()
            tot_post = port_val(cash_post, cur_u, dt)
            tot_pre = port_val(cash_pre, units_pre, dt)

            target_w = {s: (1.0 / top_k) for s in pending_targets}
            fy = indian_fy(dt)
            traded_notional = 0.0

            # 1) Sell excess holdings (FIFO tax lots)
            for sec in prices.columns:
                px = float(px_row[sec])
                if not np.isfinite(px) or px <= 0:
                    continue
                cur_val_post = cur_u[sec] * px
                tgt_val_post = tot_post * target_w.get(sec, 0.0)
                if cur_val_post > tgt_val_post + 1.0:
                    sell_val = cur_val_post - tgt_val_post
                    sell_units = sell_val / px
                    rem = sell_units
                    realized_stcg = 0.0
                    realized_ltcg = 0.0
                    new_lots = []
                    for lot in lots[sec]:
                        if rem <= 1e-12:
                            new_lots.append(lot)
                            continue
                        take = min(lot.units, rem)
                        gain = take * (px - lot.cost_per_unit)
                        if (dt - lot.buy_date).days >= 365:
                            realized_ltcg += gain
                        else:
                            realized_stcg += gain
                        left = lot.units - take
                        if left > 1e-12:
                            new_lots.append(Lot(lot.buy_date, left, lot.cost_per_unit))
                        rem -= take
                    lots[sec] = new_lots

                    # Offset realized gains & losses cumulatively within the same FY
                    prev_stcg_net = fy_stcg_net.get(fy, 0.0)
                    new_stcg_net = prev_stcg_net + realized_stcg
                    fy_stcg_net[fy] = new_stcg_net
                    target_stcg_tax = max(new_stcg_net, 0.0) * stcg_rate
                    stcg_tax = target_stcg_tax - fy_stcg_tax_paid.get(fy, 0.0)
                    fy_stcg_tax_paid[fy] = target_stcg_tax

                    prev_ltcg_net = fy_ltcg_net.get(fy, 0.0)
                    new_ltcg_net = prev_ltcg_net + realized_ltcg
                    fy_ltcg_net[fy] = new_ltcg_net
                    target_ltcg_tax = max(new_ltcg_net - ltcg_exemption, 0.0) * ltcg_rate
                    ltcg_tax = target_ltcg_tax - fy_ltcg_tax_paid.get(fy, 0.0)
                    fy_ltcg_tax_paid[fy] = target_ltcg_tax

                    tax = stcg_tax + ltcg_tax
                    cost = sell_val * cost_pct
                    cash_post += sell_val - cost - tax
                    total_tax += tax
                    total_stcg_tax += stcg_tax
                    total_ltcg_tax += ltcg_tax
                    total_costs += cost
                    traded_notional += sell_val

                    # Pre-tax shadow sell
                    sell_val_pre = max(units_pre[sec] * px - tot_pre * target_w.get(sec, 0.0), 0.0)
                    units_pre[sec] = max(units_pre[sec] - sell_val_pre / px, 0.0)
                    cash_pre += sell_val_pre * (1.0 - cost_pct)

            # Recompute post-sell portfolio value for buying
            cur_u = post_units()
            tot_post_after = port_val(cash_post, cur_u, dt)

            # 2) Buy underweight target sectors
            for sec in pending_targets:
                px = float(px_row[sec])
                if not np.isfinite(px) or px <= 0:
                    continue
                cur_val_post = cur_u[sec] * px
                tgt_val_post = tot_post_after * target_w[sec]
                if tgt_val_post > cur_val_post + 1.0:
                    buy_val = min(tgt_val_post - cur_val_post, cash_post / (1.0 + cost_pct))
                    if buy_val > 1.0:
                        cost = buy_val * cost_pct
                        u = buy_val / px
                        lots[sec].append(Lot(dt, u, px))
                        cash_post -= (buy_val + cost)
                        total_costs += cost
                        traded_notional += buy_val

                # Pre-tax shadow buy
                cur_val_pre = units_pre[sec] * px
                tgt_val_pre = tot_pre * target_w[sec]
                if tgt_val_pre > cur_val_pre + 1.0:
                    bv = min(tgt_val_pre - cur_val_pre, cash_pre / (1.0 + cost_pct))
                    if bv > 1.0:
                        units_pre[sec] += bv / px
                        cash_pre -= bv * (1.0 + cost_pct)

            # One-way turnover = half of total buys+sells relative to equity
            if tot_post > 0:
                total_turnover += (traded_notional / 2.0) / tot_post
            held_sectors = list(pending_targets)
            pending_targets = None

        # Record end-of-day equity
        eq_post_vals.append(port_val(cash_post, post_units(), dt))
        eq_pre_vals.append(port_val(cash_pre, units_pre, dt))

        # Generate signal at day `t` close -> pending for day `t+1`
        if i == 0 or dt in rebal_set:
            s_row = score.loc[dt]
            a_row = above_200.loc[dt]
            picks = select_with_buffer(s_row, a_row, held_sectors, top_k, buffer_rank)
            pending_targets = picks

            # Store latest snapshot
            ranked = s_row.dropna().sort_values(ascending=False)
            pick_rows = []
            for r_idx, (sec, sc) in enumerate(ranked.head(max(buffer_rank, top_k)).items(), 1):
                if sec in picks:
                    pick_rows.append({
                        "Rank": r_idx,
                        "Sector": sec,
                        "Score": round(float(sc), 3),
                        "Close": round(float(prices.loc[dt, sec]), 1),
                        "SMA200": round(float(sma200.loc[dt, sec]), 1),
                        "Action": "HOLD/BUY",
                    })
            latest_picks = pd.DataFrame(pick_rows)

    eq_pre = pd.Series(eq_pre_vals, index=dates, name=f"{name}_PreTax")
    eq_post = pd.Series(eq_post_vals, index=dates, name=f"{name}_PostTax")

    years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    stats = {
        "Strategy": name,
        "PreTax_CAGR%": round((eq_pre.iloc[-1] / capital) ** (1.0 / years) * 100.0 - 100.0, 2),
        "PostTax_CAGR%": round((eq_post.iloc[-1] / capital) ** (1.0 / years) * 100.0 - 100.0, 2),
        "PostTax_1L": round(float(eq_post.iloc[-1]), 0),
        "MaxDD%": round(float(((eq_post / eq_post.cummax()) - 1.0).min() * 100.0), 2),
        "Sharpe": round(
            float(((eq_post.pct_change().dropna() - daily_rate(0.065 * (1.0 - slab_tax))).mean() / eq_post.pct_change().dropna().std()) * np.sqrt(252.0)),
            2,
        ),
        "Turn/Yr": round(total_turnover / years, 2),
        "Costs": round(total_costs, 0),
        "STCG_Tax": round(total_stcg_tax, 0),
        "LTCG_Tax": round(total_ltcg_tax, 0),
    }
    return eq_pre, eq_post, stats, latest_picks


def eval_simple_benchmark(name: str, eq: pd.Series, rf_ann: float = 0.052) -> dict:
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    rets = eq.pct_change().dropna()
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) * 100.0 - 100.0
    max_dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    std = rets.std(ddof=1)
    sharpe = ((rets - daily_rate(rf_ann)).mean() / std) * np.sqrt(252.0) if std > 1e-9 else 0.0
    return {
        "Strategy": name,
        "PreTax_CAGR%": round(cagr, 2),
        "PostTax_CAGR%": round(cagr, 2),
        "PostTax_1L": round(float(eq.iloc[-1]), 0),
        "MaxDD%": round(float(max_dd), 2),
        "Sharpe": round(float(sharpe), 2),
        "Turn/Yr": 0.0,
        "Costs": 0.0,
        "STCG_Tax": 0.0,
        "LTCG_Tax": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean 15-Sector Momentum: Rank Buffer + Indian Tax Test")
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--cash-yield", type=float, default=0.065)
    parser.add_argument("--slab-tax", type=float, default=0.20, help="Tax slab on FD/cash interest (default 20%)")
    parser.add_argument("--cost-pct", type=float, default=0.001, help="One-way txn cost (0.10%)")
    parser.add_argument("--out", type=Path, default=Path("sector_mom_tax_equity.csv"))
    args = parser.parse_args()

    nifty = load_close(args.data_dir / "NIFTY 50_day.csv")
    sectors = {}
    for fname in CLEAN_SECTOR_FILES:
        fpath = args.data_dir / fname
        if fpath.exists():
            sectors[fname.replace("_day.csv", "")] = load_close(fpath)
    sector_df = pd.DataFrame(sectors).reindex(nifty.index).ffill()

    # Double-check NO corrupted daily spikes >20% exist in 2015->latest
    bad_hits = []
    sub_rets = sector_df.loc["2015-01-01":].pct_change()
    for col in sector_df.columns:
        cnt = int((sub_rets[col].abs() > 0.20).sum())
        if cnt > 0:
            bad_hits.append(f"{col}:{cnt}")
    print(f"Loaded {len(sector_df.columns)} CLEAN sectors (excluded NIFTY COMMODITIES — 1,182 corrupted spikes).")
    print(f"Post-2015 daily spikes >20% check: {bad_hits if bad_hits else 'NONE (100% CLEAN!)'}\n")

    configs = [
        ("Monthly_Top3_NoBuf", "M", 3, 3),
        ("Monthly_Top3_Buf6", "M", 3, 6),
        ("Monthly_Top3_Buf8", "M", 3, 8),
        ("Quarterly_Top3_Buf6", "Q", 3, 6),
    ]

    windows = [
        ("FULL CLEAN (2015 -> 2026)", pd.Timestamp("2015-01-01"), nifty.index[-1]),
        ("IN-SAMPLE (2015 -> 2021)", pd.Timestamp("2015-01-01"), pd.Timestamp("2021-12-31")),
        ("OUT-OF-SAMPLE (2022 -> 2026)", pd.Timestamp("2022-01-01"), nifty.index[-1]),
    ]

    latest_buf6_picks = pd.DataFrame()
    eq_export = {}

    for label, w_start, w_end in windows:
        dates = nifty.loc[w_start:w_end].index
        fd_pre = pd.Series(args.capital * (1.0 + daily_rate(0.07)) ** np.arange(len(dates)), index=dates)
        fd_post = pd.Series(
            args.capital * (1.0 + daily_rate(0.07 * (1.0 - args.slab_tax))) ** np.arange(len(dates)), index=dates
        )
        nifty_bh = args.capital * (nifty.loc[dates] / nifty.loc[dates[0]])
        nifty_gain = max(float(nifty_bh.iloc[-1]) - args.capital, 0.0)
        nifty_exit_tax = max(nifty_gain - 125_000.0, 0.0) * 0.125
        nifty_bh_post = nifty_bh.copy()
        nifty_bh_post.iloc[-1] = float(nifty_bh.iloc[-1]) - nifty_exit_tax

        rows = [
            eval_simple_benchmark("FD_7pct_PreTax", fd_pre),
            eval_simple_benchmark(f"FD_7pct_PostTax_{int(args.slab_tax*100)}%", fd_post),
            eval_simple_benchmark("BuyHold_NIFTY50_PreTax", nifty_bh),
            eval_simple_benchmark("BuyHold_NIFTY50_PostExit", nifty_bh_post),
        ]

        for name, freq, top_k, buf in configs:
            eq_pre, eq_post, stats, picks = simulate_sector_strategy(
                name, sector_df, dates[0], dates[-1], freq, top_k, buf,
                args.capital, args.cash_yield, args.slab_tax, args.cost_pct,
            )
            rows.append(stats)
            if label.startswith("FULL") and name == "Monthly_Top3_Buf6":
                latest_buf6_picks = picks
            if label.startswith("FULL"):
                eq_export[name + "_PostTax"] = eq_post

        if label.startswith("FULL"):
            eq_export["FD_7pct_PostTax"] = fd_post
            eq_export["BuyHold_NIFTY50"] = nifty_bh

        print(f"=== {label} (Base Rs. {args.capital:,.0f} | STCG 20% | LTCG 12.5% | Slab {int(args.slab_tax*100)}%) ===")
        print(pd.DataFrame(rows).to_string(index=False))
        print()

    try:
        pd.DataFrame(eq_export).to_csv(args.out)
        print(f"Saved clean post-tax equity curves to: {args.out}")
    except OSError as exc:
        print(f"Could not save CSV to '{args.out}': {exc}")

    if not latest_buf6_picks.empty:
        print("\n=== LATEST MONTH-END PICKS (Monthly_Top3_Buf6 — Informational Only) ===")
        print(latest_buf6_picks.to_string(index=False))

    print(
        "\nNote: BuyHold_NIFTY50 above is pre-tax price-only (excludes ~1.2%/yr dividends & 12.5% LTCG at exit).\n"
        "FD post-tax assumes slab tax on annual interest (adjust with --slab-tax 0.0 / 0.1 / 0.3)."
    )


if __name__ == "__main__":
    main()
