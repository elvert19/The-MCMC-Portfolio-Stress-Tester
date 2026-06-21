import os
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

from pipeline import run_pipeline, TICKERS

warnings.filterwarnings("ignore")

LIVE_SYMBOLS = {
    "GC=F":     "Gold (XAU/USD)",
    "CL=F":     "Oil (WTI)",
    "^GSPC":    "S&P 500",
    "^DJI":     "Wall Street 30",
    "^VIX":     "VIX",
    "EURUSD=X": "EUR/USD",
    "JPY=X":    "USD/JPY",
}

DEMO_BALANCE = 10000


def get_live_prices():
    try:
        raw   = yf.download(
            list(LIVE_SYMBOLS.keys()),
            period="2d", interval="1h",
            auto_adjust=True, progress=False,
        )
        close  = raw["Close"]
        prices = {}
        for sym in LIVE_SYMBOLS:
            if sym in close.columns:
                vals = close[sym].dropna()
                if len(vals) >= 2:
                    current  = float(vals.iloc[-1])
                    previous = float(vals.iloc[-2])
                    change   = (current - previous) / previous * 100
                    prices[sym] = {
                        "name":   LIVE_SYMBOLS[sym],
                        "price":  current,
                        "change": change,
                    }
        return prices
    except Exception as e:
        print(f"Live price fetch failed: {e}")
        return {}


def get_signal():
    print("Running pipeline...")
    D = run_pipeline(n_sims=2000)
    return {
        "p_crisis":      D["current_p_crisis"],
        "p_crisis_mom":  D["current_p_crisis_momentum"],
        "p_crisis_dual": D["current_p_crisis_dual"],
        "momentum":      D["momentum_score"],
        "regime":        "CRISIS" if D["current_p_crisis_dual"] > 0.5 else "CALM",
        "weights":       dict(zip(D["valid_tickers"], D["current_weights_dual"])),
        "vix":           float(D["vix"].iloc[-1]),
    }


def build_deriv_instructions(signal, live_prices):
    p       = signal["p_crisis_dual"]
    mom     = signal["momentum"]
    lines   = []

    gold_chg = live_prices.get("GC=F",  {}).get("change", 0)
    oil_chg  = live_prices.get("CL=F",  {}).get("change", 0)
    spx_chg  = live_prices.get("^GSPC", {}).get("change", 0)
    dji_chg  = live_prices.get("^DJI",  {}).get("change", 0)

    if signal["regime"] == "CALM":
        lines.append(f"REGIME: CALM  |  P(Crisis): {p:.1%}  |  Momentum: {mom:.1%}")
        lines.append("")
        lines.append("WHAT TO DO ON DERIV DEMO:")
        lines.append("")
        w30_usd  = int(DEMO_BALANCE * 0.20)
        gold_usd = int(DEMO_BALANCE * 0.03)
        oil_usd  = int(DEMO_BALANCE * 0.04)
        lines.append(f"  BUY  Wall Street 30   ${w30_usd:,}  (trending {'UP' if dji_chg >= 0 else 'DOWN'}: {dji_chg:+.2f}%)")
        lines.append(f"  BUY  Gold (XAU/USD)   ${gold_usd:,}  (defensive hedge)")
        if oil_chg >= 0:
            lines.append(f"  BUY  Oil (WTI)        ${oil_usd:,}  (trending UP: {oil_chg:+.2f}%)")
        else:
            lines.append(f"  SKIP Oil (WTI)        trending DOWN {oil_chg:+.2f}% — wait")
        lines.append("")
        lines.append("STOP LOSS:")
        lines.append("  Set stop loss 2% below entry on each position")
        lines.append("  If VIX rises above 20 — reduce Wall Street 30 immediately")
        lines.append("")
        lines.append("WATCH FOR:")
        lines.append("  Momentum falling below 0.5 — start reducing equities")
        lines.append("  P(Crisis) rising above 0.4 — prepare to rotate defensive")
    else:
        lines.append(f"REGIME: CRISIS  |  P(Crisis): {p:.1%}  |  Momentum: {mom:.1%}")
        lines.append("")
        lines.append("WHAT TO DO ON DERIV DEMO:")
        lines.append("")
        gold_usd = int(DEMO_BALANCE * 0.08)
        w30_usd  = int(DEMO_BALANCE * 0.02)
        lines.append(f"  BUY  Gold (XAU/USD)   ${gold_usd:,}  (safe haven, gold: {gold_chg:+.2f}%)")
        lines.append(f"  HOLD Wall Street 30   ${w30_usd:,}  (minimal — capital preservation)")
        lines.append(f"  SKIP Oil (WTI)        avoid in risk-off environment")
        if spx_chg < -0.5:
            short_usd = int(DEMO_BALANCE * 0.03)
            lines.append(f"  CONSIDER SHORT Wall Street 30  ${short_usd:,}  (S&P falling {spx_chg:+.2f}%)")
            lines.append(f"  Keep short size small — max 1:2 leverage")
        lines.append("")
        lines.append("STOP LOSS:")
        lines.append("  Set stop loss 1.5% below gold entry")
        lines.append("  Gold can reverse fast on Fed announcements")
        lines.append("")
        lines.append("WATCH FOR:")
        lines.append("  P(Crisis) falling below 0.4 for 3 days — rotate back to equities")
        lines.append("  Momentum rising above 0.6 — recovery signal")

    return lines


def sep(char="=", width=60):
    print(char * width)


def show_prices(live_prices):
    sep()
    print(f"  LIVE MARKET PRICES  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    sep()
    print()
    for sym, data in live_prices.items():
        direction = "+" if data["change"] >= 0 else ""
        trend     = "^" if data["change"] >= 0 else "v"
        print(f"  {data['name']:<22}  {data['price']:>10,.2f}   {trend} {direction}{data['change']:.2f}%")
    print()


def show_signal(signal, live_prices):
    sep()
    print("  MCMC PORTFOLIO STRESS-TESTER — DERIV SIGNAL")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    sep()
    print()
    print("  Model Signals")
    print(f"  {'─'*40}")
    print(f"  VIX (live):              {signal['vix']:.1f}")
    print(f"  P(Crisis) — VIX/HMM:    {signal['p_crisis']:.1%}")
    print(f"  P(Crisis) — Momentum:   {signal['p_crisis_mom']:.1%}")
    print(f"  P(Crisis) — Dual:       {signal['p_crisis_dual']:.1%}")
    print(f"  Momentum Score:         {signal['momentum']:.1%}")
    print()
    print("  Top Portfolio Weights (Dual Channel)")
    print(f"  {'─'*40}")
    sorted_w = sorted(signal["weights"].items(), key=lambda x: x[1], reverse=True)
    for ticker, w in sorted_w[:10]:
        bar = "|" * int(w * 60)
        print(f"  {ticker:<8}  {w:.1%}  {bar}")
    print()
    sep("-")
    print()
    for line in build_deriv_instructions(signal, live_prices):
        print(f"  {line}")
    print()
    sep()


def show_status():
    live_prices = get_live_prices()
    show_prices(live_prices)
    signal = get_signal()
    show_signal(signal, live_prices)


def watch(interval_minutes=60):
    print(f"Watch mode — refreshing every {interval_minutes} minute(s)")
    print("Press Ctrl+C to stop")
    print()
    while True:
        try:
            show_status()
            print(f"Next refresh in {interval_minutes} minutes...")
            time.sleep(interval_minutes * 60)
        except KeyboardInterrupt:
            print("\nStopped.")
            break


def show_journal():
    live_prices = get_live_prices()
    signal      = get_signal()
    date        = datetime.now().strftime("%Y-%m-%d %H:%M")
    sep()
    print("  TRADING JOURNAL ENTRY")
    sep()
    print()
    print(f"  Date:        {date}")
    print(f"  Regime:      {signal['regime']}")
    print(f"  P(Crisis):   {signal['p_crisis_dual']:.1%}")
    print(f"  Momentum:    {signal['momentum']:.1%}")
    print(f"  VIX:         {signal['vix']:.1f}")
    print()
    for sym in ["GC=F", "CL=F", "^DJI"]:
        if sym in live_prices:
            d = live_prices[sym]
            print(f"  {d['name']:<22}  {d['price']:,.2f}  ({d['change']:+.2f}%)")
    print()
    print("  What I observed on Yahoo Finance:")
    print("    ...")
    print()
    print("  What I did on Deriv demo:")
    print("    Instrument:   ...")
    print("    Direction:    BUY / SELL")
    print("    Size ($):     ...")
    print("    Entry price:  ...")
    print("    Stop loss:    ...")
    print()
    print("  Outcome (fill in later):")
    print("    Exit price:   ...")
    print("    P&L ($):      ...")
    print("    What I learned:")
    print("    ...")
    print()
    sep()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MCMC Portfolio Stress-Tester — Deriv Signal Reader"
    )
    parser.add_argument(
        "--mode",
        choices=["status", "prices", "signal", "watch", "journal"],
        default="status",
        help=(
            "status  — live prices + model signal + Deriv instructions\n"
            "prices  — live market prices only\n"
            "signal  — model signal and Deriv instructions only\n"
            "watch   — refresh every N minutes continuously\n"
            "journal — print a journal entry template for today"
        )
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Watch mode refresh interval in minutes (default: 60)"
    )
    args = parser.parse_args()

    if args.mode == "status":
        show_status()
    elif args.mode == "prices":
        show_prices(get_live_prices())
    elif args.mode == "signal":
        live_prices = get_live_prices()
        show_signal(get_signal(), live_prices)
    elif args.mode == "watch":
        watch(interval_minutes=args.interval)
    elif args.mode == "journal":
        show_journal()