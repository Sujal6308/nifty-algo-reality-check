"""
Live Auto-Refreshing Trendline & S/R Chart Server
-------------------------------------------------
Starts a lightweight local web server (stdlib only — no Flask/FastAPI needed!)
at http://127.0.0.1:8050 that fetches fresh candles from Yahoo Finance every
`--refresh` seconds and updates the interactive candlestick chart automatically.

Usage:
  python live_chart_server.py --symbol NIFTY --interval 15m --period 10d --refresh 60
  python live_chart_server.py --symbol BANKNIFTY --interval 5m --period 5d --refresh 30

Note: Yahoo Finance data is free and convenient for learning/visualization;
for exchange-grade live ticks, connect a broker WebSocket API (Zerodha/Upstox/Dhan).
Educational / visualization tool only — NOT financial advice.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from auto_chart_analyzer import (
    build_html,
    cluster_sr_levels,
    detect_swings,
    find_signals,
    fit_trendline,
)
from backtester import load_from_yfinance


def compute_payload(symbol: str, period: str, interval: str, bars: int, pivot: int, sr_tol: float) -> dict:
    df = load_from_yfinance(symbol, period, interval)
    df = df.tail(bars).reset_index(drop=True)
    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)

    swing_highs, swing_lows = detect_swings(df, left=pivot, right=pivot)
    sr_levels = (
        cluster_sr_levels(swing_highs, sr_tol, "RESISTANCE", max_levels=3)
        + cluster_sr_levels(swing_lows, sr_tol, "SUPPORT", max_levels=3)
    )
    res_line = fit_trendline(swing_highs, len(df), "RESISTANCE")
    sup_line = fit_trendline(swing_lows, len(df), "SUPPORT")
    signals = find_signals(df, sr_levels, sup_line, res_line, atr)

    return {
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
        "updatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def make_live_html(title: str, payload: dict, refresh_sec: int) -> str:
    html = build_html(title, payload)
    # Inject auto-refresh meta notice + polling fetch to /data.json
    auto_js = f"""
<script>
const REFRESH_MS = {refresh_sec * 1000};
const metaEl = document.getElementById("meta");
function updateMeta(data) {{
  if (!data.candles.length) return;
  const last = data.candles[data.candles.length - 1];
  metaEl.textContent = `${{data.candles.length}} candles | ${{data.candles[0].d}} -> ${{last.d}} | Last: ${{last.c.toFixed(2)}} | LIVE (refreshes every {refresh_sec}s, updated ${{data.updatedAt || 'now'}})`;
}}
updateMeta(DATA);
setInterval(async () => {{
  try {{
    const res = await fetch("/data.json");
    if (!res.ok) return;
    const fresh = await res.json();
    DATA.candles = fresh.candles;
    DATA.swingHighs = fresh.swingHighs;
    DATA.swingLows = fresh.swingLows;
    DATA.sr = fresh.sr;
    DATA.supLine = fresh.supLine;
    DATA.resLine = fresh.resLine;
    DATA.signals = fresh.signals;
    updateMeta(fresh);
    // Refresh tables
    const srBody = document.querySelector("#srTable tbody");
    srBody.innerHTML = "";
    DATA.sr.forEach(z => {{
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="${{z.kind === 'SUPPORT' ? 'sup' : 'res'}}">${{z.kind}}</td><td>${{z.price.toFixed(1)}}</td><td>${{z.low.toFixed(0)}} - ${{z.high.toFixed(0)}}</td><td>${{z.touches}}</td>`;
      srBody.appendChild(tr);
    }});
    const sigBody = document.querySelector("#sigTable tbody");
    sigBody.innerHTML = "";
    DATA.signals.slice(-6).reverse().forEach(s => {{
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${{s.date.slice(5, 16)}}</td><td class="${{s.side === 'BUY' ? 'buy' : 'sell'}}">${{s.side}}</td><td>${{s.entry.toFixed(1)}}</td><td>${{s.sl.toFixed(1)}}</td><td>${{s.tp.toFixed(1)}}</td><td>${{s.reason}}</td>`;
      sigBody.appendChild(tr);
    }});
    draw();
  }} catch (e) {{
    console.warn("Refresh failed:", e);
  }}
}}, REFRESH_MS);
</script>
</body>"""
    return html.replace("</body>", auto_js)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live auto-refreshing S/R & Trendline chart server")
    parser.add_argument("--symbol", default="NIFTY")
    parser.add_argument("--period", default="10d")
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--bars", type=int, default=180)
    parser.add_argument("--pivot", type=int, default=4)
    parser.add_argument("--sr-tol", type=float, default=0.0025)
    parser.add_argument("--refresh", type=int, default=60, help="Auto-refresh interval in seconds")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    state: dict = {"payload": compute_payload(args.symbol, args.period, args.interval, args.bars, args.pivot, args.sr_tol)}
    title = f"{args.symbol.upper()} ({args.interval}) — LIVE Auto Trendlines & S/R"
    lock = threading.Lock()

    def refresher() -> None:
        while True:
            time.sleep(max(15, args.refresh))
            try:
                fresh = compute_payload(args.symbol, args.period, args.interval, args.bars, args.pivot, args.sr_tol)
                with lock:
                    state["payload"] = fresh
                print(f"[{fresh['updatedAt']}] Refreshed {args.symbol.upper()} ({len(fresh['candles'])} candles).")
            except Exception as exc:
                print(f"Refresh error (will retry): {exc}")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/data.json"):
                with lock:
                    body = json.dumps(state["payload"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                with lock:
                    body = make_live_html(title, state["payload"], args.refresh).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return  # keep console clean

    t = threading.Thread(target=refresher, daemon=True)
    t.start()

    url = f"http://127.0.0.1:{args.port}"
    print(f"LIVE chart running at {url} (refreshes every {args.refresh}s). Press Ctrl+C to stop.")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
