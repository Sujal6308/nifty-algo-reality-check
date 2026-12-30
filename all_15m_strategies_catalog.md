# Master Catalog: Nifty 50 15-Minute Strategies, Algorithms & Indicators

Every major public 15-minute Nifty 50 strategy and indicator tested in `test_all_15m_strategies.py` across `Data/NIFTY 50_15minute.csv` (`2015–2026`, ~70,000 candles).

## 1. OHLC-Testable Strategies (All 24 Tested Individually)

### A. Trend & Crossover Systems
1. **`EMA_9_21_Cross`** — Fast EMA(9) crossing EMA(21)
2. **`EMA_20_50_Cross`** — Medium EMA(20) crossing EMA(50)
3. **`MACD_Cross`** — MACD(12, 26, 9) crossing signal line
4. **`Supertrend_10_3`** — Supertrend(period=10, mult=3) direction flip
5. **`Supertrend_7_3`** — Faster Supertrend(period=7, mult=3) direction flip
6. **`Parabolic_SAR`** — Wilder's Parabolic SAR (step=0.02, max=0.20) flip
7. **`Ichimoku_Kumo_Break`** — Close breaking above/below Ichimoku Cloud (`Senkou Span A & B`)

### B. Momentum & Oscillator Systems
8. **`RSI_14_MeanRevert`** — RSI(14) crossing back above 30 (Long) / below 70 (Short)
9. **`RSI_14_TrendZone`** — RSI(14) breaking above 55 (Long) / below 45 (Short)
10. **`StochRSI_Aroon`** — Aroon(14) trend + StochRSI(14,3,3) cross from `<20` / `>80`
11. **`CCI_14_Reversal`** — CCI(14) crossing back inside `-100` / `+100`
12. **`Williams_R_Reversal`** — Williams %R(14) crossing back above `-80` / below `-20`
13. **`Aroon_Cross`** — Aroon-Up(25) crossing Aroon-Down(25)

### C. Volatility & Channel Breakouts
14. **`Donchian_20_ADX`** — Donchian(20) breakout filtered by `ADX(14) > 20`
15. **`Bollinger_MeanRevert`** — Close reverting back inside Bollinger Bands(20, 2)
16. **`BB_Squeeze_Breakout`** — Bollinger bandwidth in bottom 20% (100-bar rolling) + band close break
17. **`Keltner_Breakout`** — Close breaking Keltner Channel (`EMA 20 ± 1.5 × ATR 14`)
18. **`NR7_InsideBar`** — Narrow Range 7 or Inside Bar compression followed by next-bar breakout

### D. Session, Pivot & Price-Action Systems
19. **`ORB_15m`** — `09:15–09:30` Opening Range High/Low breakout (max 1/day)
20. **`ORB_15m_Trend`** — `ORB_15m` filtered by `EMA 50`
21. **`Camarilla_H3_L3_Fade`** — Mean-reversion at Camarilla `L3`/`H3` confirmed by `CCI(14)`
22. **`Camarilla_H4_L4_Break`** — Trend breakout beyond Camarilla `H4`/`L4`
23. **`PDH_PDL_Breakout`** — Previous Day High / Low breakout
24. **`Gap_Fade`** — Opening gap (`|Gap| >= 0.25%`) exhaustion fade on first 15m close

---

## 2. Public Strategies That Cannot Be Tested on Spot `OHLC` Alone
- **VWAP Trend / VWAP Band Mean Reversion:** Requires real traded intraday **volume** (spot Nifty CSV has `volume = 0`).
- **Options Chain / OI / PCR / Straddle-Strangle Systems:** Requires historical NSE options chain & implied volatility data.
- **Institutional Order-Flow / Footprint Charts:** Requires Level 2/3 tick-by-tick order-book data.
- **Proprietary Closed Scripts** (e.g., closed-source TradingView scripts without public formula).
