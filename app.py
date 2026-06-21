import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from datetime import datetime, timedelta

from streamlit_autorefresh import st_autorefresh
from pipeline import run_pipeline, TICKERS, SECTORS

st.set_page_config(
    page_title="MCMC Portfolio Stress-Tester",
    layout="wide",
)

st.markdown("""
<style>
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1.2rem 0 0.4rem;
    }
    .signal-box-calm {
        background: #1a3a2a;
        border-left: 5px solid #2ecc71;
        border-radius: 8px;
        padding: 18px 24px;
        margin: 10px 0;
    }
    .signal-box-crisis {
        background: #3a1a1a;
        border-left: 5px solid #e74c3c;
        border-radius: 8px;
        padding: 18px 24px;
        margin: 10px 0;
    }
    .signal-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .signal-body {
        font-size: 0.95rem;
        color: #cbd5e0;
        line-height: 1.7;
    }
    .live-price {
        font-size: 1.1rem;
        font-weight: 600;
        color: #f0f0f0;
    }
    .price-up   { color: #2ecc71; }
    .price-down { color: #e74c3c; }
</style>
""", unsafe_allow_html=True)

st.title("MCMC Portfolio Stress-Tester")
st.caption("Live market regime detection with Deriv trading signals")

st.sidebar.title("Configuration")

mode = st.sidebar.radio(
    "Data interval",
    ["Daily (2015-present)", "Hourly (last 60 days)"],
    index=0,
)
interval = "1h" if "Hourly" in mode else "1d"

if interval == "1d":
    start_date = st.sidebar.date_input(
        "Data start date",
        value=datetime(2015, 1, 1),
        min_value=datetime(2010, 1, 1),
    )
    end_date = st.sidebar.date_input(
        "Data end date",
        value=datetime.today().date(),
    )
else:
    end_date   = datetime.today().date()
    start_date = end_date - timedelta(days=59)
    st.sidebar.info(
        f"Hourly mode: {start_date} to {end_date}\n\n"
        "yfinance provides max 60 days of hourly data."
    )

n_simulations   = st.sidebar.slider("Monte Carlo paths",         1000, 10000, 5000, 1000)
n_days          = st.sidebar.slider("Simulation horizon (days)", 63,   504,   252,   63)
persistence_thr = st.sidebar.slider("Persistence filter (days)", 1,    10,    3)
conf_level      = st.sidebar.selectbox(
    "VaR confidence level", [0.90, 0.95, 0.99], index=1
)

st.sidebar.markdown("---")
st.sidebar.subheader("Dual Channel Tuning")
channel_alpha = st.sidebar.slider("Channel 1 weight (VIX)",  0.1, 0.9, 0.5, 0.05)
channel_beta  = round(1.0 - channel_alpha, 2)
st.sidebar.caption(f"Channel 2 weight (Momentum): {channel_beta:.2f}")
decay_alpha   = st.sidebar.slider("Momentum decay rate",     0.01, 0.30, 0.10, 0.01)
momentum_lb   = st.sidebar.slider("Momentum lookback (days)", 5,    60,   20,   5)

st.sidebar.markdown("---")
refresh_mins = st.sidebar.selectbox(
    "Auto-refresh every",
    [1, 2, 4, 6, 12, 24],
    index=2,
    format_func=lambda x: f"{x} hour{'s' if x > 1 else ''}",
)

st.sidebar.button("Refresh Now", use_container_width=True)
st.sidebar.caption(
    f"Next refresh in ~{refresh_mins}h\n\n"
    "Data: Yahoo Finance\n"
    "Signals: For use on Deriv demo account"
)

st_autorefresh(interval=refresh_mins * 3600 * 1000, key="refresh")

LIVE_SYMBOLS = {
    "GC=F":  "Gold (XAU)",
    "CL=F":  "Oil (WTI)",
    "^GSPC": "S&P 500",
    "^DJI":  "Dow Jones",
    "^VIX":  "VIX",
    "EURUSD=X": "EUR/USD",
    "JPY=X": "USD/JPY",
}

@st.cache_data(ttl=900, show_spinner=False)
def get_live_prices():
    prices = {}
    try:
        raw = yf.download(
            list(LIVE_SYMBOLS.keys()),
            period="2d", interval="1h",
            auto_adjust=True, progress=False,
        )
        close = raw["Close"]
        for sym in LIVE_SYMBOLS:
            if sym in close.columns:
                vals = close[sym].dropna()
                if len(vals) >= 2:
                    current  = float(vals.iloc[-1])
                    previous = float(vals.iloc[-2])
                    change   = (current - previous) / previous * 100
                    prices[sym] = {
                        "name":    LIVE_SYMBOLS[sym],
                        "price":   current,
                        "change":  change,
                    }
    except Exception:
        pass
    return prices

@st.cache_data(ttl=refresh_mins * 3600, show_spinner=False)
def load(start, end, n_sims, n_d, pers, intv,
         c_alpha, c_beta, d_alpha, mlb):
    return run_pipeline(
        start=str(start), end=str(end),
        n_sims=n_sims, n_days=n_d,
        persistence_thr=pers,
        interval=intv,
        momentum_lookback=mlb,
        decay_alpha=d_alpha,
        channel_alpha=c_alpha,
        channel_beta=c_beta,
    )

with st.spinner("Running pipeline..."):
    D = load(
        start_date, end_date,
        n_simulations, n_days, persistence_thr,
        interval, channel_alpha, channel_beta,
        decay_alpha, momentum_lb,
    )

live_prices   = get_live_prices()
p_crisis      = D["current_p_crisis"]
p_crisis_mom  = D["current_p_crisis_momentum"]
p_crisis_dual = D["current_p_crisis_dual"]
mom_score     = D["momentum_score"]
cur_dual_w    = D["current_weights_dual"]
final_vals    = D["final_vals"]
cheby_vars    = D["cheby_vars"]
emp_vars      = D["emp_vars"]
vt            = D["valid_tickers"]
is_crisis     = p_crisis_dual > 0.5
regime_label  = "CRISIS" if is_crisis else "CALM"

st.caption(
    f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
    f"Refreshes every {refresh_mins} hour(s)  |  "
    f"Interval: {interval}  |  {n_simulations:,} Monte Carlo paths"
)

st.markdown('<p class="section-header">Live Market Prices</p>',
            unsafe_allow_html=True)

if live_prices:
    price_cols = st.columns(len(live_prices))
    for col, (sym, data) in zip(price_cols, live_prices.items()):
        direction = "+" if data["change"] >= 0 else ""
        col.metric(
            label    = data["name"],
            value    = f"{data['price']:,.2f}",
            delta    = f"{direction}{data['change']:.2f}%",
        )
else:
    st.warning("Live prices unavailable — check internet connection.")

st.markdown("---")

st.markdown('<p class="section-header">Deriv Trading Signal</p>',
            unsafe_allow_html=True)

vix_now = live_prices.get("^VIX", {}).get("price", None)
gold_chg = live_prices.get("GC=F", {}).get("change", 0)
oil_chg  = live_prices.get("CL=F", {}).get("change", 0)
spx_chg  = live_prices.get("^GSPC", {}).get("change", 0)

if not is_crisis:
    signal_color = "calm"
    signal_emoji = "CALM MARKET"
    deriv_instructions = f"""
**Regime: CALM**
P(Crisis) dual channel: {p_crisis_dual:.1%}
Momentum score: {mom_score:.1%} — markets trending positively

**What to do on Deriv demo:**
- Go LONG on Wall Street 30 (tracks S&P 500 / SPY weight: high)
- Go LONG on Gold (XAU/USD) with a small position (defensive hedge)
- Go LONG on Oil (WTI) if Oil is trending up ({'+' if oil_chg >= 0 else ''}{oil_chg:.2f}% today)
- Avoid shorts — momentum is positive

**Position sizing suggestion (out of $10,000 demo):**
- Wall Street 30: ~$2,000 (20% — mirrors SPY weight)
- Gold: ~$300 (3% — light defensive hedge)
- Oil: ~$400 (4% — mirrors energy weight)
- Keep remaining cash — do not over-leverage

**Stop loss suggestion:**
- Set stop loss 2% below your entry on each position
- If VIX rises above 20 unexpectedly — reduce equity positions
"""
else:
    signal_color = "crisis"
    signal_emoji = "CRISIS — DEFENSIVE MODE"
    deriv_instructions = f"""
**Regime: CRISIS**
P(Crisis) dual channel: {p_crisis_dual:.1%}
Momentum score: {mom_score:.1%} — markets deteriorating

**What to do on Deriv demo:**
- REDUCE or CLOSE long positions on Wall Street 30
- Go LONG on Gold (XAU/USD) — increase position significantly
- AVOID Oil longs — oil falls in risk-off environments
- Consider SHORT on Wall Street 30 if S&P 500 is falling ({'+' if spx_chg >= 0 else ''}{spx_chg:.2f}% today)

**Position sizing suggestion (out of $10,000 demo):**
- Gold: ~$800 (8% — primary safe haven)
- Wall Street 30: ~$200 (reduce to 2%)
- Oil: $0 (exit energy positions)
- Hold rest as cash — capital preservation is the goal

**Stop loss suggestion:**
- Set stop loss 1.5% below gold entry (gold can reverse fast)
- If VIX drops below 20 for 3 days — start rotating back to equities
- Do not short aggressively — use small positions only
"""

box_class = f"signal-box-{signal_color}"
st.markdown(
    f'<div class="{box_class}">'
    f'<div class="signal-title">{signal_emoji}</div>'
    f'<div class="signal-body">{deriv_instructions}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

st.markdown("---")

st.markdown('<p class="section-header">Model Signals</p>',
            unsafe_allow_html=True)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Regime",               regime_label)
c2.metric("P(Crisis) — VIX",     f"{p_crisis:.1%}")
c3.metric("P(Crisis) — Momentum", f"{p_crisis_mom:.1%}")
c4.metric("P(Crisis) — Dual",    f"{p_crisis_dual:.1%}")
c5.metric("Momentum Score",       f"{mom_score:.1%}")
c6.metric(
    f"Empirical {conf_level:.0%} VaR",
    f"${emp_vars[conf_level]:.3f}",
    delta=f"Chebyshev: ${cheby_vars[conf_level]:.3f}",
    delta_color="inverse",
)

st.markdown("---")

col_chart, col_weights = st.columns([2, 1])

with col_chart:
    st.markdown('<p class="section-header">VIX and Dual Channel P(Crisis)</p>',
                unsafe_allow_html=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5),
                                   sharex=True, facecolor="#0e1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="#a0aec0")
        for sp in ax.spines.values():
            sp.set_color("#2d3748")

    ax1.plot(D["vix"].index, D["vix"].values,
             color="#e74c3c", linewidth=0.8, label="VIX")
    ax1.fill_between(D["vix"].index, D["vix"].values, 20,
                     where=(D["vix"].values > 20),
                     color="#e74c3c", alpha=0.25)
    ax1.axhline(20, color="#f39c12", linewidth=1,
                linestyle="--", label="VIX = 20")
    if vix_now:
        ax1.axhline(vix_now, color="white", linewidth=1.5,
                    linestyle="-", alpha=0.6,
                    label=f"Current VIX: {vix_now:.1f}")
    ax1.set_ylabel("VIX", color="#a0aec0")
    ax1.legend(fontsize=8, labelcolor="white",
               facecolor="#1e1e2e", edgecolor="none")

    ax2.plot(D["cp_series"].index, D["cp_series"].values,
             color="#e74c3c", linewidth=0.8, alpha=0.6,
             label="Channel 1 — VIX/HMM")
    ax2.plot(D["dual_cp_series"].index, D["dual_cp_series"].values,
             color="#3498db", linewidth=1.1,
             label="Dual Channel")
    ax2.fill_between(D["dual_cp_series"].index, 0,
                     D["dual_cp_series"].values,
                     color="#3498db", alpha=0.15)
    ax2.axhline(0.6, color="white", linewidth=0.8,
                linestyle="--", alpha=0.4,
                label="Persistence threshold")
    ax2.axhline(p_crisis_dual, color="#f1c40f", linewidth=1.5,
                linestyle="-", label=f"Current: {p_crisis_dual:.1%}")
    ax2.set_ylabel("P(Crisis)", color="#a0aec0")
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=8, labelcolor="white",
               facecolor="#1e1e2e", edgecolor="none")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col_weights:
    st.markdown('<p class="section-header">Current Portfolio Weights</p>',
                unsafe_allow_html=True)

    n  = len(vt)
    ws = pd.Series(cur_dual_w[:n], index=vt).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(5, 7), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    def_set = {"GLD","IAU","GDX","TLT","IEF","BND",
               "LMT","RTX","NOC","GD","HII","VNQ"}
    colors  = ["#2ecc71" if t in def_set else "#3498db"
               for t in ws.index]

    bars = ax.barh(ws.index, ws.values, color=colors,
                   edgecolor="none", alpha=0.85)
    for bar, val in zip(bars, ws.values):
        ax.text(val + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center",
                color="white", fontsize=7)

    ax.set_xlim(0, max(ws.values) * 1.4)
    ax.set_xlabel("Weight", color="#a0aec0")
    ax.tick_params(colors="#a0aec0", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#2d3748")
    ax.set_title(
        f"Dual P(Crisis): {p_crisis_dual:.1%}",
        color="#a0aec0", fontsize=9,
    )

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")

st.markdown('<p class="section-header">Intraday Charts — Key Deriv Assets</p>',
            unsafe_allow_html=True)

@st.cache_data(ttl=900, show_spinner=False)
def get_intraday(symbol, period="5d", interval="1h"):
    try:
        raw = yf.download(symbol, period=period,
                          interval=interval,
                          auto_adjust=True, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.index = close.index.tz_localize(None) \
                      if close.index.tz is None \
                      else close.index.tz_convert(None)
        return close.dropna()
    except Exception:
        return pd.Series(dtype=float)

col_gold, col_oil, col_spx = st.columns(3)

for col, sym, label, color in [
    (col_gold, "GC=F",  "Gold (XAU/USD) — 5 days hourly", "#f1c40f"),
    (col_oil,  "CL=F",  "Oil (WTI) — 5 days hourly",      "#e67e22"),
    (col_spx,  "^GSPC", "S&P 500 — 5 days hourly",         "#2ecc71"),
]:
    with col:
        data = get_intraday(sym)
        if len(data) > 1:
            fig, ax = plt.subplots(figsize=(5, 3), facecolor="#0e1117")
            ax.set_facecolor("#0e1117")

            first = float(data.iloc[0])
            clr   = "#2ecc71" if float(data.iloc[-1]) >= first else "#e74c3c"
            ax.plot(data.index, data.values,
                    color=clr, linewidth=1.2)
            ax.fill_between(data.index, data.values,
                            float(data.min()),
                            color=clr, alpha=0.15)
            ax.axhline(float(data.iloc[-1]),
                       color="white", linewidth=0.8,
                       linestyle="--", alpha=0.5)

            current_val = float(data.iloc[-1])
            pct_change  = (current_val - first) / first * 100
            direction   = "+" if pct_change >= 0 else ""
            ax.set_title(
                f"{label}\n"
                f"{current_val:,.2f}  ({direction}{pct_change:.2f}% 5d)",
                color="white", fontsize=8,
            )
            ax.tick_params(colors="#a0aec0", labelsize=6)
            for sp in ax.spines.values():
                sp.set_color("#2d3748")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        else:
            st.caption(f"{label} — data unavailable")

st.markdown("---")

col_mc, col_cheby = st.columns(2)

with col_mc:
    st.markdown('<p class="section-header">Monte Carlo Fan Chart</p>',
                unsafe_allow_html=True)
    paths = D["paths"]
    days  = np.arange(D["n_days"] + 1)
    p5    = np.percentile(paths, 5,  axis=0)
    p25   = np.percentile(paths, 25, axis=0)
    p50   = np.percentile(paths, 50, axis=0)
    p75   = np.percentile(paths, 75, axis=0)
    p95   = np.percentile(paths, 95, axis=0)

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    ax.fill_between(days, p5,  p95, color="#e74c3c",
                    alpha=0.15, label="5th-95th pct")
    ax.fill_between(days, p25, p75, color="#2ecc71",
                    alpha=0.20, label="25th-75th pct")
    ax.plot(days, p50, color="#2ecc71", linewidth=2,
            linestyle="--", label=f"Median ${p50[-1]:.3f}")
    ax.axhline(1.0, color="white", linewidth=1,
               linestyle=":", alpha=0.5, label="Break-even")
    ax.set_xlabel("Trading Days", color="#a0aec0")
    ax.set_ylabel("Portfolio Value", color="#a0aec0")
    ax.tick_params(colors="#a0aec0")
    for sp in ax.spines.values():
        sp.set_color("#2d3748")
    ax.legend(fontsize=8, labelcolor="white",
              facecolor="#1e1e2e", edgecolor="none")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col_cheby:
    st.markdown('<p class="section-header">Chebyshev vs Empirical VaR</p>',
                unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    ax.hist(final_vals, bins=80, color="#3498db",
            edgecolor="none", density=True, alpha=0.7)
    colors_var = {0.90: "#f39c12", 0.95: "#e67e22", 0.99: "#e74c3c"}
    for c in [0.90, 0.95, 0.99]:
        col_c = colors_var[c]
        ax.axvline(cheby_vars[c], color=col_c, linewidth=2,
                   linestyle="--",
                   label=f"Cheby {c:.0%}: ${cheby_vars[c]:.3f}")
        ax.axvline(emp_vars[c],   color=col_c, linewidth=1.5,
                   linestyle=":",
                   label=f"Empir  {c:.0%}: ${emp_vars[c]:.3f}")
    ax.axvline(1.0, color="white", linewidth=1,
               linestyle="-", alpha=0.4)
    ax.set_xlabel("Final Portfolio Value ($)", color="#a0aec0")
    ax.set_ylabel("Density", color="#a0aec0")
    ax.tick_params(colors="#a0aec0")
    for sp in ax.spines.values():
        sp.set_color("#2d3748")
    ax.legend(fontsize=7.5, labelcolor="white",
              facecolor="#1e1e2e", edgecolor="none")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")

st.markdown('<p class="section-header">Weight Evolution — Dual Channel</p>',
            unsafe_allow_html=True)

wdf           = D["dual_weight_df"]
plot_tickers  = [t for t in vt if t in wdf.columns]
eq_t          = [t for t in ["AAPL","MSFT","NVDA","GOOGL","META","SPY","EEM"]
                 if t in vt]
def_t         = [t for t in ["GLD","IAU","TLT","IEF","BND","LMT","RTX","NOC"]
                 if t in vt]

asset_colors = [
    "#e74c3c","#c0392b","#8e44ad","#2471a3","#1a5276",
    "#117a65","#0b5345","#f39c12","#7d6608","#795548",
    "#4a235a","#1b2631","#2e4053","#0e6655","#1a5276",
    "#6e2f1a","#154360","#0d5016","#784212","#1c2833",
    "#2980b9","#1abc9c","#27ae60","#e67e22","#7f8c8d",
    "#e74c3c","#c0392b","#8e44ad","#2471a3","#1a5276",
    "#117a65","#0b5345","#f39c12","#7d6608","#795548",
    "#4a235a","#1b2631",
]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6),
                                 sharex=True, facecolor="#0e1117")
for ax in (ax1, ax2):
    ax.set_facecolor("#0e1117")
    ax.tick_params(colors="#a0aec0")
    for sp in ax.spines.values():
        sp.set_color("#2d3748")

ax1.stackplot(
    wdf.index,
    [wdf[t] for t in plot_tickers],
    labels=plot_tickers,
    colors=asset_colors[:len(plot_tickers)],
    alpha=0.85,
)
ax1.set_ylabel("Weight", color="#a0aec0")
ax1.set_ylim(0, 1)
ax1.legend(loc="upper left", ncol=6, fontsize=6,
           labelcolor="white", facecolor="#1e1e2e", edgecolor="none")
ax1.set_title("All 37 Assets", color="#a0aec0", fontsize=9)

if eq_t and def_t:
    eq_w  = wdf[eq_t].sum(axis=1)
    def_w = wdf[def_t].sum(axis=1)
    ax2.fill_between(wdf.index, eq_w,
                     color="#3498db", alpha=0.7, label="Equity / Growth")
    ax2.fill_between(wdf.index, def_w,
                     color="#f1c40f", alpha=0.7,
                     label="Defensive / Gold / Bonds")
    ax2.set_ylabel("Weight", color="#a0aec0")
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=8, labelcolor="white",
               facecolor="#1e1e2e", edgecolor="none")
    ax2.set_title("Growth vs Defensive", color="#a0aec0", fontsize=9)

plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close()

st.markdown("---")
st.caption(
    "MCMC Portfolio Stress-Tester  |  University of Nairobi  |  "
    "HMM + Monte Carlo + Chebyshev VaR + Bayesian Inference + "
    "Dual-Channel Circularly Polarized Attention  |  "
    f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
)