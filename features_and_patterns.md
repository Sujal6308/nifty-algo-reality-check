# Public Trading Metrics (Features) & Candlestick Patterns Reference

For ML / quantitative experiments on **Nifty 50 / Bank Nifty (`15m` OHLCV)**:
- **Train period:** `2010-01-01` → `2021-12-31`
- **Test period (strictly untouched Out-of-Sample):** `2022-01-01` → today

> **Reminder:** More features does **not** automatically mean better predictions. Always evaluate on **2022–today Out-of-Sample** after realistic Indian transaction costs, STT, and slippage.

---

## Part 1: Publicly Available Trading Metrics / Features

### 1. Price & Return Features
- Log returns / percent returns (`1, 2, 3, 5, 10, 20` bars)
- Candle body size `(Close - Open) / Open`
- Candle range `(High - Low) / Open`
- Upper wick ratio & lower wick ratio
- Close location value `(Close - Low) / (High - Low)`
- Overnight / opening gap `(Open_t - Close_{t-1}) / Close_{t-1}`
- Distance from previous day High, Low, Close (`PDH`, `PDL`, `PDC`)

### 2. Trend Indicators
- `SMA` (Simple Moving Average: `9, 20, 50, 100, 200`)
- `EMA` (Exponential Moving Average: `9, 20, 50, 100, 200`)
- `WMA` / `DEMA` / `TEMA` / `HMA` (Hull Moving Average)
- `VWMA` (Volume-Weighted Moving Average) — *removed (requires volume)*
- `MACD` (`12, 26, 9` line, signal, histogram)
- `ADX` + `+DI` / `-DI` (trend strength & direction)
- `SuperTrend`
- `Ichimoku Cloud` (Tenkan, Kijun, Senkou A/B, Chikou)
- `Parabolic SAR`
- `Aroon Up / Down / Oscillator`
- Linear regression slope & `R²`

### 3. Momentum & Oscillators
- `RSI` (Relative Strength Index: `7, 14, 21`)
- `Stochastic` (`%K`, `%D`)
- `Stochastic RSI`
- `CCI` (Commodity Channel Index)
- `Williams %R`
- `ROC` (Rate of Change)
- `MFI` (Money Flow Index) — *removed (requires volume)*
- `Ultimate Oscillator`
- `Awesome Oscillator`
- `TRIX`
- `CMO` (Chande Momentum Oscillator)
- `PPO` (Percentage Price Oscillator)

### 4. Volatility Indicators
- `ATR` (Average True Range) & normalized `ATR / Close`
- `Bollinger Bands` (width, `%B`, distance from upper/lower)
- `Keltner Channels`
- `Donchian Channels`
- Historical / realized volatility (rolling std dev of returns)
- `Chaikin Volatility`
- `Ulcer Index`
- Intraday range expansion vs. 20-day average range

### 5. Volume & Order-Flow Features *(Removed — Spot Index `volume = 0`)*
> Excluded because `NIFTY 50` and `NIFTY BANK` spot index CSVs have `volume = 0` on every bar. Only price-based features (`OHLC` + `INDIA VIX` + session time) are tested in `feature_screen.py`.

### 6. Market Structure & Levels
- Rolling Swing High / Swing Low (`N = 10, 20, 50`)
- Classic Pivot Points (`PP, R1–R3, S1–S3`), Camarilla Pivots
- Fibonacci retracements (`0.236, 0.382, 0.5, 0.618, 0.786`) from swing high/low
- Opening Range Breakout (`ORB` high/low of first 15m/30m/60m)
- Distance to nearest round number (e.g., every 100 / 500 points on Nifty)

### 7. Time & Session Context *(often underrated in intraday!)*
- Bar index / minutes since `09:15 IST` market open
- Minutes until `15:30 IST` close
- Day of week (`Mon–Fri`)
- Expiry day flag (weekly/monthly expiry)
- Month / quarter / first-or-last week of month

---

## Part 2: Classic Candlestick Patterns (All Standard TA-Lib Patterns)

In Python, `TA-Lib` includes **61 standard candlestick patterns** (`CDL*` functions). You can also write clean math rules in `pandas`/`numpy` without `TA-Lib`.

### Single-Candle Patterns
- Doji, Long-Legged Doji, Dragonfly Doji, Gravestone Doji, Rickshaw Man
- Hammer, Hanging Man, Inverted Hammer, Shooting Star
- Spinning Top
- Marubozu, Closing Marubozu
- Belt Hold
- High-Wave Candle
- Takuri (Dragonfly Doji with very long lower shadow)

### Two-Candle Patterns
- Bullish Engulfing, Bearish Engulfing
- Bullish Harami, Bearish Harami, Harami Cross
- Piercing Pattern (bullish)
- Dark Cloud Cover (bearish)
- Tweezer Top, Tweezer Bottom *(custom rule; not a separate TA-Lib fn)*
- Counterattack Lines
- Kicking / Kicking by Length
- Matching Low, Homing Pigeon
- In-Neck, On-Neck, Thrusting Line
- Separating Lines
- Doji Star

### Three-Candle Patterns
- Morning Star, Morning Doji Star
- Evening Star, Evening Doji Star
- Three White Soldiers, Three Black Crows
- Three Inside Up / Down
- Three Outside Up / Down
- Three Advancing White Soldiers / Identical Three Crows
- Three-Line Strike
- Abandoned Baby (Bullish / Bearish)
- Advance Block
- Stalled Pattern (Deliberation)
- Stick Sandwich
- Tristar
- Tasuki Gap (Upside / Downside)
- Two Crows, Upside Gap Two Crows
- Unique 3 River

### Four-to-Five+ Candle Patterns
- Rising Three Methods, Falling Three Methods
- Concealing Baby Swallow
- Ladder Bottom
- Breakaway (Bullish / Bearish)
- Mat Hold
- Gap Side-by-Side White Lines
- Hikkake & Modified Hikkake
- Long Line / Short Line / X-Side Gap Three Methods

### Multi-Bar Chart Patterns *(harder to automate objectively)*
- Head & Shoulders / Inverse Head & Shoulders
- Double Top / Double Bottom, Triple Top / Triple Bottom
- Ascending / Descending / Symmetrical Triangles
- Falling / Rising Wedges, Flags & Pennants
- Cup & Handle
- Diamond Top / Diamond Bottom

---

## Where to Get `2010–2026` 15-Minute Nifty / Bank Nifty Data

`yfinance` only provides **~60 days** of free `15m` intraday data. For 16+ years of `15m` candles:
1. **Free CSV datasets:** Search Kaggle for *"NIFTY 50 minute data"* or *"NIFTY 50 15min historical CSV"* (you can resample `1m` CSVs down to `15m` in Python!).
2. **Broker Historical APIs:** Zerodha Kite Connect, Upstox, Dhan, or Angel One SmartAPI (usually go back several years for intraday indices/futures).
3. **Paid clean exchange data:** TrueData or Global Datafeeds (for reliable tick/`1m`/`15m` history with fewer gaps).

Once you place your CSV (e.g., `nifty_15m_2010_2026.csv` with `datetime, open, high, low, close, volume`) in this folder, we can build the **2010–2022 train → 2022–2026 Out-of-Sample ML pipeline** right away.
