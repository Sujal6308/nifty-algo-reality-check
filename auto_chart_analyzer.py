"""
Auto Trendline, Support/Resistance & Entry/Exit Chart Analyzer
--------------------------------------------------------------
Generates a self-contained interactive HTML candlestick chart (`chart_analysis.html`)
with ZERO external CDN/library dependencies (works 100% offline in any browser):

  1. Confirmed Swing Highs & Swing Lows (fractal pivots, confirmed at i + right)
  2. Support & Resistance Zones (clustered pivots ranked by touch count)
  3. Automatic Uptrend (support) & Downtrend (resistance) Trendlines
  4. Candidate Entry, Stop-Loss (ATR-based) & Take-Profit (2:1 R:R) markers

Note: Historical Entry/SL/TP overlays use S/R zones and trendlines fitted
across the full displayed window for visual review — NOT for backtesting.

Works with:
  - Any local CSV in `Data/` (default: Data/NIFTY 50_15minute.csv)
  - Live/recent data via Yahoo Finance using `--live --symbol NIFTY --interval 15m`

Educational / visualization tool only. Not financial advice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtester import load_from_yfinance


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close"])
    return df.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def detect_swings(df: pd.DataFrame, left: int = 4, right: int = 4) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """
    Finds confirmed swing highs & swing lows.
    A pivot at index `i` is only confirmed at bar `i + right` (strictly causal in live use).
    """
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    for i in range(left, len(df) - right):
        h_win = highs[i - left : i + right + 1]
        l_win = lows[i - left : i + right + 1]
        if highs[i] == h_win.max() and np.sum(h_win == highs[i]) == 1:
            swing_highs.append((i, float(highs[i])))
        if lows[i] == l_win.min() and np.sum(l_win == lows[i]) == 1:
            swing_lows.append((i, float(lows[i])))
    return swing_highs, swing_lows


def cluster_sr_levels(
    pivots: list[tuple[int, float]],
    tol_pct: float,
    kind: str,
    max_levels: int = 4,
) -> list[dict]:
    """Groups nearby pivot prices into Support/Resistance zones ranked by touch count."""
    if not pivots:
        return []
    prices = sorted(p[1] for p in pivots)
    clusters: list[list[float]] = []

    for px in prices:
        placed = False
        for cl in clusters:
            mean_px = float(np.mean(cl))
            if abs(px - mean_px) / mean_px <= tol_pct:
                cl.append(px)
                placed = True
                break
        if not placed:
            clusters.append([px])

    levels = []
    for cl in clusters:
        if len(cl) >= 2:
            levels.append({
                "kind": kind,
                "price": round(float(np.mean(cl)), 2),
                "low": round(float(min(cl)), 2),
                "high": round(float(max(cl)), 2),
                "touches": len(cl),
            })

    levels.sort(key=lambda x: x["touches"], reverse=True)
    return levels[:max_levels]


def fit_trendline(pivots: list[tuple[int, float]], n_bars: int, kind: str) -> dict | None:
    """Connects the last 2-3 significant swing pivots into a clean projected trendline."""
    if len(pivots) < 2:
        return None
    recent = pivots[-3:] if len(pivots) >= 3 else pivots[-2:]
    xs = np.array([p[0] for p in recent], dtype=np.float64)
    ys = np.array([p[1] for p in recent], dtype=np.float64)

    # Simple least-squares slope + intercept through recent swing points
    if xs[-1] == xs[0]:
        return None
    slope, intercept = np.polyfit(xs, ys, 1)
    x1 = int(xs[0])
    x2 = n_bars - 1
    return {
        "kind": kind,
        "x1": x1,
        "y1": round(float(slope * x1 + intercept), 2),
        "x2": x2,
        "y2": round(float(slope * x2 + intercept), 2),
        "slope": float(slope),
        "anchors": [{"idx": int(x), "price": round(float(y), 2)} for x, y in recent],
    }


def find_signals(
    df: pd.DataFrame,
    sr_levels: list[dict],
    sup_line: dict | None,
    res_line: dict | None,
    atr: np.ndarray,
    rr: float = 2.0,
) -> list[dict]:
    """Marks candidate breakout/bounce setups with ATR Stop-Loss and 2:1 Target."""
    closes = df["close"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    signals: list[dict] = []
    last_sig_idx = -10

    def line_val(line: dict | None, idx: int) -> float | None:
        if line is None or idx < line["x1"]:
            return None
        return line["y1"] + line["slope"] * (idx - line["x1"])

    sup_prices = [lv["price"] for lv in sr_levels if lv["kind"] == "SUPPORT"]
    res_prices = [lv["price"] for lv in sr_levels if lv["kind"] == "RESISTANCE"]

    for i in range(15, len(df)):
        if i - last_sig_idx < 8 or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        c, prev_c, h, l = closes[i], closes[i - 1], highs[i], lows[i]
        a = atr[i]
        reason = None
        side = None

        # Check horizontal breakout above resistance
        for rp in res_prices:
            if prev_c <= rp and c > rp:
                side, reason = "BUY", f"Breakout > R ({rp:.0f})"
                break

        # Check horizontal bounce off support
        if side is None:
            for sp in sup_prices:
                if l <= sp * 1.0015 and c > sp and c > prev_c:
                    side, reason = "BUY", f"Bounce @ S ({sp:.0f})"
                    break

        # Check horizontal breakdown below support
        if side is None:
            for sp in sup_prices:
                if prev_c >= sp and c < sp:
                    side, reason = "SELL", f"Breakdown < S ({sp:.0f})"
                    break

        # Check horizontal rejection at resistance
        if side is None:
            for rp in res_prices:
                if h >= rp * 0.9985 and c < rp and c < prev_c:
                    side, reason = "SELL", f"Rejection @ R ({rp:.0f})"
                    break

        # Check trendline breaks
        if side is None:
            rl = line_val(res_line, i)
            rl_p = line_val(res_line, i - 1)
            sl_v = line_val(sup_line, i)
            sl_p = line_val(sup_line, i - 1)
            if rl is not None and rl_p is not None and prev_c <= rl_p and c > rl:
                side, reason = "BUY", "Trendline Break UP"
            elif sl_v is not None and sl_p is not None and prev_c >= sl_p and c < sl_v:
                side, reason = "SELL", "Trendline Break DN"

        if side is not None:
            sl_dist = 1.5 * a
            sl_px = c - sl_dist if side == "BUY" else c + sl_dist
            tp_px = c + sl_dist * rr if side == "BUY" else c - sl_dist * rr
            signals.append({
                "idx": i,
                "date": str(df["date"].iloc[i]),
                "side": side,
                "entry": round(float(c), 2),
                "sl": round(float(sl_px), 2),
                "tp": round(float(tp_px), 2),
                "reason": reason,
            })
            last_sig_idx = i

    return signals


def build_html(title: str, payload: dict) -> str:
    data_json = json.dumps(payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #111827;
    --border: #1f2937;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --bull: #22c55e;
    --bear: #ef4444;
    --sup: #38bdf8;
    --res: #f59e0b;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh; padding: 16px;
  }}
  .header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 12px; padding: 12px 16px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  }}
  .title {{ font-size: 18px; font-weight: 700; }}
  .subtitle {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; align-items: center; }}
  label {{ display: flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }}
  .chart-wrap {{
    position: relative; background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; height: 540px;
  }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  .tooltip {{
    position: absolute; top: 10px; left: 14px; font-size: 12px; color: var(--text);
    background: rgba(15, 23, 42, 0.85); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 6px; pointer-events: none;
  }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px; margin-top: 12px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }}
  .card h3 {{ font-size: 13px; color: var(--muted); margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.04em; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .buy {{ color: var(--bull); font-weight: 600; }}
  .sell {{ color: var(--bear); font-weight: 600; }}
  .sup {{ color: var(--sup); font-weight: 600; }}
  .res {{ color: var(--res); font-weight: 600; }}
  .disclaimer {{ font-size: 11px; color: var(--muted); margin-top: 10px; text-align: center; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title">{title}</div>
      <div class="subtitle" id="meta"></div>
    </div>
    <div class="controls">
      <label><input type="checkbox" id="chkSR" checked /> S/R Zones</label>
      <label><input type="checkbox" id="chkTL" checked /> Trendlines</label>
      <label><input type="checkbox" id="chkSwings" checked /> Swing Points</label>
      <label><input type="checkbox" id="chkSig" checked /> Entry / SL / TP</label>
    </div>
  </div>

  <div class="chart-wrap">
    <canvas id="chart"></canvas>
    <div class="tooltip" id="tip">Hover over chart to inspect candles</div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Key Support &amp; Resistance Zones</h3>
      <table id="srTable"><thead><tr><th>Type</th><th>Price</th><th>Range</th><th>Touches</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h3>Latest Candidate Signals (Entry / SL / TP)</h3>
      <table id="sigTable"><thead><tr><th>Date</th><th>Side</th><th>Entry</th><th>SL</th><th>TP</th><th>Reason</th></tr></thead><tbody></tbody></table>
    </div>
  </div>
  <div class="disclaimer">Educational chart-structure visualizer only — not financial advice. Past patterns do not guarantee future profits.</div>

<script>
const DATA = {data_json};
document.getElementById("meta").textContent =
  `${{DATA.candles.length}} candles | ${{DATA.candles[0].d}} -> ${{DATA.candles[DATA.candles.length - 1].d}} | Last Close: ${{DATA.candles[DATA.candles.length - 1].c.toFixed(2)}}`;

// Populate tables
const srBody = document.querySelector("#srTable tbody");
DATA.sr.forEach(z => {{
  const tr = document.createElement("tr");
  tr.innerHTML = `<td class="${{z.kind === 'SUPPORT' ? 'sup' : 'res'}}">${{z.kind}}</td><td>${{z.price.toFixed(1)}}</td><td>${{z.low.toFixed(0)}} - ${{z.high.toFixed(0)}}</td><td>${{z.touches}}</td>`;
  srBody.appendChild(tr);
}});

const sigBody = document.querySelector("#sigTable tbody");
DATA.signals.slice(-6).reverse().forEach(s => {{
  const tr = document.createElement("tr");
  tr.innerHTML = `<td>${{s.date.slice(5, 16)}}</td><td class="${{s.side === 'BUY' ? 'buy' : 'sell'}}">${{s.side}}</td><td>${{s.entry.toFixed(1)}}</td><td>${{s.sl.toFixed(1)}}</td><td>${{s.tp.toFixed(1)}}</td><td>${{s.reason}}</td>`;
  sigBody.appendChild(tr);
}});

const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");
const tip = document.getElementById("tip");
let hoverIdx = -1;

function draw() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const W = rect.width, H = rect.height;
  const pad = {{ l: 16, r: 74, t: 24, b: 30 }};
  const cw = W - pad.l - pad.r;
  const ch = H - pad.t - pad.b;

  const candles = DATA.candles;
  const n = candles.length;
  let minP = Infinity, maxP = -Infinity;
  for (const c of candles) {{
    if (c.l < minP) minP = c.l;
    if (c.h > maxP) maxP = c.h;
  }}
  const margin = (maxP - minP) * 0.06 || 1;
  minP -= margin; maxP += margin;

  const xOf = i => pad.l + (i + 0.5) * (cw / n);
  const yOf = p => pad.t + ((maxP - p) / (maxP - minP)) * ch;

  // Grid + price axis
  ctx.strokeStyle = "#1f2937"; ctx.lineWidth = 1;
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#9ca3af";
  for (let k = 0; k <= 6; k++) {{
    const p = minP + (k / 6) * (maxP - minP);
    const y = yOf(p);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(p.toFixed(0), W - pad.r + 6, y + 4);
  }}

  // Date labels
  const step = Math.max(1, Math.floor(n / 6));
  for (let i = 0; i < n; i += step) {{
    ctx.fillText(candles[i].d.slice(5, 16), xOf(i) - 24, H - 10);
  }}

  // S/R zones
  if (document.getElementById("chkSR").checked) {{
    DATA.sr.forEach(z => {{
      const y = yOf(z.price);
      const yLo = yOf(z.low), yHi = yOf(z.high);
      ctx.fillStyle = z.kind === "SUPPORT" ? "rgba(56,189,248,0.10)" : "rgba(245,158,11,0.10)";
      ctx.fillRect(pad.l, yHi, cw, Math.max(2, yLo - yHi));
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = z.kind === "SUPPORT" ? "#38bdf8" : "#f59e0b";
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = z.kind === "SUPPORT" ? "#38bdf8" : "#f59e0b";
      ctx.fillText(`${{z.kind[0]}} ${{z.price.toFixed(0)}} (${{z.touches}})`, pad.l + 4, y - 4);
    }});
  }}

  // Trendlines
  if (document.getElementById("chkTL").checked) {{
    [DATA.supLine, DATA.resLine].forEach(line => {{
      if (!line) return;
      ctx.strokeStyle = line.kind === "SUPPORT" ? "#34d399" : "#fb7185";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xOf(line.x1), yOf(line.y1));
      ctx.lineTo(xOf(line.x2), yOf(line.y2));
      ctx.stroke();
    }});
  }}

  // Candlesticks
  const bw = Math.max(1.5, (cw / n) * 0.62);
  for (let i = 0; i < n; i++) {{
    const c = candles[i];
    const x = xOf(i);
    const col = c.c >= c.o ? "#22c55e" : "#ef4444";
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.h)); ctx.lineTo(x, yOf(c.l)); ctx.stroke();
    const yTop = yOf(Math.max(c.o, c.c));
    const yBot = yOf(Math.min(c.o, c.c));
    ctx.fillRect(x - bw / 2, yTop, bw, Math.max(1.5, yBot - yTop));
  }}

  // Swing points
  if (document.getElementById("chkSwings").checked) {{
    DATA.swingHighs.forEach(([i, p]) => {{
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath(); ctx.arc(xOf(i), yOf(p) - 5, 3, 0, Math.PI * 2); ctx.fill();
    }});
    DATA.swingLows.forEach(([i, p]) => {{
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(xOf(i), yOf(p) + 5, 3, 0, Math.PI * 2); ctx.fill();
    }});
  }}

  // Entry / SL / TP signals
  if (document.getElementById("chkSig").checked) {{
    DATA.signals.forEach(s => {{
      const x = xOf(s.idx);
      const y = yOf(s.entry);
      ctx.fillStyle = s.side === "BUY" ? "#22c55e" : "#ef4444";
      ctx.beginPath();
      if (s.side === "BUY") {{
        ctx.moveTo(x, y + 8); ctx.lineTo(x - 6, y + 18); ctx.lineTo(x + 6, y + 18);
      }} else {{
        ctx.moveTo(x, y - 8); ctx.lineTo(x - 6, y - 18); ctx.lineTo(x + 6, y - 18);
      }}
      ctx.closePath(); ctx.fill();
    }});

    // Draw SL & TP bracket for the very latest signal
    const last = DATA.signals[DATA.signals.length - 1];
    if (last) {{
      const xStart = xOf(last.idx), xEnd = W - pad.r;
      const drawLvl = (price, color, label) => {{
        const y = yOf(price);
        ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = color;
        ctx.beginPath(); ctx.moveTo(xStart, y); ctx.lineTo(xEnd, y); ctx.stroke();
        ctx.restore();
        ctx.fillStyle = color; ctx.fillText(`${{label}} ${{price.toFixed(0)}}`, xStart + 4, y - 3);
      }};
      drawLvl(last.entry, "#e5e7eb", "ENTRY");
      drawLvl(last.sl, "#ef4444", "SL");
      drawLvl(last.tp, "#22c55e", "TP");
    }}
  }}

  // Hover crosshair
  if (hoverIdx >= 0 && hoverIdx < n) {{
    const x = xOf(hoverIdx);
    ctx.strokeStyle = "rgba(229,231,235,0.28)";
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    const c = candles[hoverIdx];
    tip.textContent = `${{c.d}}  |  O: ${{c.o.toFixed(2)}}  H: ${{c.h.toFixed(2)}}  L: ${{c.l.toFixed(2)}}  C: ${{c.c.toFixed(2)}}`;
  }}
}}

canvas.addEventListener("mousemove", e => {{
  const rect = canvas.getBoundingClientRect();
  const cw = rect.width - 16 - 74;
  const idx = Math.floor(((e.clientX - rect.left - 16) / cw) * DATA.candles.length);
  hoverIdx = (idx >= 0 && idx < DATA.candles.length) ? idx : -1;
  draw();
}});
canvas.addEventListener("mouseleave", () => {{ hoverIdx = -1; tip.textContent = "Hover over chart to inspect candles"; draw(); }});
["chkSR", "chkTL", "chkSwings", "chkSig"].forEach(id => document.getElementById(id).addEventListener("change", draw));
window.addEventListener("resize", draw);
draw();
</script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate interactive Auto-Trendline & S/R chart HTML")
    parser.add_argument("--csv", type=Path, default=Path("Data/NIFTY 50_15minute.csv"))
    parser.add_argument("--live", action="store_true", help="Fetch latest candles from Yahoo Finance instead of CSV")
    parser.add_argument("--symbol", default="NIFTY", help="Symbol when using --live (NIFTY, BANKNIFTY, etc.)")
    parser.add_argument("--period", default="10d", help="Period when using --live (e.g. 5d, 10d, 60d)")
    parser.add_argument("--interval", default="15m", help="Interval when using --live (e.g. 5m, 15m, 1h, 1d)")
    parser.add_argument("--bars", type=int, default=180, help="Number of latest candles to analyze & draw")
    parser.add_argument("--pivot", type=int, default=4, help="Pivot strength (left/right bars)")
    parser.add_argument("--sr-tol", type=float, default=0.0025, help="S/R clustering tolerance (0.0025 = 0.25%)")
    parser.add_argument("--out", type=Path, default=Path("chart_analysis.html"))
    args = parser.parse_args()

    if args.live:
        df = load_from_yfinance(args.symbol, args.period, args.interval)
        title = f"{args.symbol.upper()} ({args.interval}) — Live Auto Trendlines & S/R"
    else:
        df = load_csv(args.csv)
        title = f"{args.csv.stem} — Auto Trendlines & S/R"

    df = df.tail(args.bars).reset_index(drop=True)
    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)

    swing_highs, swing_lows = detect_swings(df, left=args.pivot, right=args.pivot)
    res_levels = cluster_sr_levels(swing_highs, args.sr_tol, "RESISTANCE", max_levels=3)
    sup_levels = cluster_sr_levels(swing_lows, args.sr_tol, "SUPPORT", max_levels=3)
    sr_levels = res_levels + sup_levels

    res_line = fit_trendline(swing_highs, len(df), "RESISTANCE")
    sup_line = fit_trendline(swing_lows, len(df), "SUPPORT")
    signals = find_signals(df, sr_levels, sup_line, res_line, atr)

    payload = {
        "candles": [
            {"d": str(r.date)[:16], "o": float(r.open), "h": float(r.high), "l": float(r.low), "c": float(r.close)}
            for r in df.itertuples(index=False)
        ],
        "swingHighs": swing_highs,
        "swingLows": swing_lows,
        "sr": sr_levels,
        "supLine": sup_line,
        "resLine": res_line,
        "signals": signals,
    }

    html = build_html(title, payload)
    args.out.write_text(html, encoding="utf-8")
    print(f"Detected {len(swing_highs)} swing highs, {len(swing_lows)} swing lows, {len(sr_levels)} S/R zones, {len(signals)} signals.")
    print(f"Saved interactive chart to: {args.out}")
    print(f"Open it in your browser: start {args.out}")


if __name__ == "__main__":
    main()
