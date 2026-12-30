# Nifty Algo Reality Check 📊

An honest, leak-free quantitative research project testing **retail intraday strategies, candlestick patterns, Machine Learning, a 3-layer Neural Network, and Sector Momentum Rotation** on **11–17 years of real Indian market data** (`NIFTY 50`, `BANK NIFTY`, `INDIA VIX`, and 15 clean NSE sector indices) — with realistic **brokerage, STT, GST, slippage, and Indian STCG/LTCG taxes**.

> **Disclaimer:** Educational research project only — not financial advice.

---

## TL;DR — What the Data Actually Showed

| Experiment | Data / Timeframe | Out-of-Sample Result (`2022–2026`) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **24 Famous `15m` Retail Strategies** (`ORB`, `Supertrend`, `PDH/PDL`, `Gap`, `BB Squeeze`, `Camarilla`, `Ichimoku`, `Parabolic SAR`, `RSI`, `MACD`, `Donchian`, `Keltner`, `NR7`, etc.) | `NIFTY 50` `15m` (`2015–2026`, 69,975 bars) | **24 / 24 lost** (`−50.89%` to `−99.89%`) | 23/24 were negative *even before costs*; costs buried the rest. |
| **Top-K Strategy Ensembles** (`Vote ≥ 1 / 2 / 3` from strict In-Sample winners) | `NIFTY 50` `15m` (`2022–2026`) | **4 / 4 lost** (`−3.86%` to `−93.98%`) | Combining losing `15m` rules didn't manufacture edge. |
| **9 Famous `15m` Strategies on Bank Nifty** | `NIFTY BANK` `15m` (`2015–2026`, 69,974 bars) | **9 / 9 lost** (`−59.58%` to `−93.15%`) | Same cost/noise drag as Nifty 50. |
| **Gradient Boosting ML (81 non-volume features + 22 candlestick patterns + VIX)** | `15m` / `60m` / `Daily` (`2009–2026`) | `15m`: `AUC 0.589` (`−35.2%` net)<br>`60m`: `AUC 0.542` (`+23.1%` / `~4.9%/yr`)<br>`Daily`: `AUC 0.516` (`+21.4%` — market drift) | Real tiny gross signal on `15m` (`+₹73.5k`) was wiped out by **`₹154k` in costs**. `0/22` candlestick patterns made the Top 15. |
| **81-Feature Individual Screening** (expanding CV inside Train only) | `NIFTY 50` `60m` | Individual CV AUC ceiling: `0.467 – 0.542` | Top-K combos (`5/10/15/20`) did not break the signal ceiling. |
| **3-Layer Neural Network (`MLP 128→64→32`)** (single-index & all 15 clean indices) | `60m` & `15m` (`2015–2026`) | `60m`: `AUC 0.533` (`−48.9%`)<br>`15m`: `AUC 0.561` (`−98.6%`) | Correlated `OHLC` sector copies caused faster overfitting. |
| **15 Clean Sector Momentum Rotation** *(FIFO Indian STCG 20% / LTCG 12.5%)* | Full Clean `2015–2026` (11.4 yrs) | Pre-tax: `9.98%` → **Post-tax: `6.42%`** (`−44.2%` DD) | **₹54,654 in STCG tax** + `₹10,846` costs dragged it below a `7%` FD pre-tax. |
| **Passive Benchmark: `Buy & Hold NIFTY 50`** | `2015–2026` (11.36 yrs) | **`9.69%` price CAGR** *(+~1.2% div ≈ `~10.9%/yr`)* | ₹0 churn, ₹0 annual STCG, beat every active system over 11.4 yrs. |

---

## Real Bugs & Data Glitches Caught During Audits

1. **Corrupted Kaggle CSV (`NIFTY COMMODITIES_day.csv`):** Scanning all 16 sector CSVs caught **1,182 daily spikes >12%** (e.g., `+51.2%` in a single day on `2015-11-10`). Excluding it immediately dropped inflated 2015–2021 momentum returns from `21.18%` down to reality.
2. **Position-Overwrite Backtest Bug (`single_rule_tester.py` / `audit_ema.py`):** A missing `if pos is not None: continue` silently erased losing `LONG` trades when reversing to `SHORT`, making a losing **`−2.51%` (`33.9%` win)** EMA crossover look like a **`+95.43%` (`83%` win, PF `10.23`)** holy grail. Catching that bug alone explains why many viral backtests look too good to be true.

---

## What's in This Repo

### Backtesting & Research Scripts
- **`test_all_15m_strategies.py`** — Tests 24 popular `15m` Nifty strategies individually + 4 strict In-Sample consensus ensembles (`all_15m_strategies_catalog.md`).
- **`nifty_15m_strategies.py`** — Focused `15m` tester for `ORB`, `Supertrend (10,3)`, `PDH/PDL`, `Gap`, and `BB Squeeze` (EOD `15:15 IST` square-off).
- **`ml_pipeline.py`** — Leak-free `HistGradientBoostingClassifier` pipeline with purge gap, `INDIA VIX` merge, 81 non-volume features, and 22 pure-Python candlestick patterns.
- **`feature_screen.py`** — Expanding Time-Series CV univariate screening of all 81 features (Train-only!) + Top-K combination evaluation.
- **`neural_network_test.py`** — `MLPClassifier (128→64→32)` comparing Nifty-only vs. cross-index sector breadth across 15 clean NSE indices.
- **`low_turnover_test.py`** — Low-turnover systematic test (`FD 7%`, `Buy & Hold Nifty`, `200 DMA + Cash`, `Vol Target 12%`, `VIX Vol Target`, `Sector Momentum`).
- **`sector_momentum_tax_test.py`** — Clean 15-sector momentum tester with Rank Buffers (`6` / `8`) and **FIFO Indian STCG (20%) / LTCG (12.5%) lot tracking**.
- **`backtester.py`**, **`single_rule_tester.py`**, **`audit_ema.py`** — Modular rule-based backtesting and audit scripts (with Yahoo Finance fallback).

### Charting & Extras (`extras/`)
- **`auto_chart_analyzer.py`** — Generates a self-contained offline interactive HTML5 Canvas chart with Swing Highs/Lows, S/R zones, Trendlines, and Entry/SL/TP brackets *(for visual chart review, not backtesting)*.
- **`extras/live_chart_server.py`** — Lightweight stdlib local server (`http://127.0.0.1:8050`) that auto-refreshes Yahoo Finance candles every 60s.
- **`extras/sr_trendlines.lipi`** — Clean, minimal **GoCharting Lipi v2** indicator showing only confirmed **Support, Resistance, and Trendlines** (fast, pivot-triggered, zero timeouts).
- **`extras/paper_journal.csv`** — Sample forward-test paper-trading journal.

### Tests, CI & License
- **`tests/test_sanity.py`** — `pytest` unit tests verifying causality (`shift(1)`), deadband churn control, no-overwrite position safety, corrupted CSV exclusion, and FY STCG/LTCG tax loss offsetting.
- **`.github/workflows/ci.yml`** — GitHub Actions workflow running `pytest` on every push/PR to `main`.
- **`LICENSE`** — MIT License.

### Reference Docs
- **`features_and_patterns.md`** — Reference catalog of non-volume technical metrics and ~61 standard candlestick patterns.
- **`all_15m_strategies_catalog.md`** — Complete catalog of the 24 OHLC-testable `15m` strategies (+ data-limited strategies).

---

## Setup, Data & Tests

```powershell
python -m pip install -r requirements.txt pytest
pytest -q
```

**Historical Dataset (not committed to git):**
Download the Kaggle dataset **[NSE Nifty 50 Minute Data (2015–2026)](https://www.kaggle.com/datasets/debashis74017/nifty-50-minute-data)** by `debashis74017` and extract the CSVs into `Data/`.

Then run any experiment:

```powershell
# 24 popular 15m strategies + Top-K ensembles
python test_all_15m_strategies.py

# ML pipeline (2015–2021 train -> 2022–2026 untouched test)
python ml_pipeline.py --csv "Data/NIFTY 50_60minute.csv"

# Clean 15-sector momentum with Indian FIFO STCG/LTCG taxes
python sector_momentum_tax_test.py

# Interactive offline chart analyzer
python auto_chart_analyzer.py --csv "Data/NIFTY 50_15minute.csv" --bars 180
```

---

## Key Lesson
**Don't trust backtests until you try hard to break them.** Test Out-of-Sample, subtract realistic Indian brokerage/STT/slippage/taxes, audit extreme win rates for bugs, and validate every CSV for data glitches before risking a single rupee.
