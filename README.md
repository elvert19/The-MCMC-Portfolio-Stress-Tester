# MCMC Portfolio Stress-Tester

A quantitative portfolio risk system that simulates extreme market events and dynamically rebalances a portfolio using Hidden Markov Models, Monte Carlo simulation, Chebyshev risk bounds, and Bayesian inference.

---

## What It Does

The system answers one question:

> *"If the market goes crazy, how bad can it get — and how should I rebalance to survive it?"*

It does this through five components that form a live pipeline:

```
Raw Price Data → Regime Detection → Simulation → Risk Bound → Rebalancing Decision
```

---

## Architecture

### Component 1 — Data Engine
- Pulls daily adjusted closing prices for 10 assets spanning tech, commodities, bonds, and defensive equities
- Computes log returns and an annualised covariance matrix
- Assets: AAPL, MSFT, NVDA, GLD, USO, TLT, IEF, SPY, EEM, JNJ

### Component 2 — Markov Regime Detector
- Downloads the VIX index (CBOE fear gauge) for the same date range
- Fits a 2-state Gaussian Hidden Markov Model to classify each day as **Calm** or **Crisis**
- Uses the Viterbi algorithm for state decoding
- Discovered states: Calm (μ_VIX ≈ 14.4, σ ≈ 2.4) vs Crisis (μ_VIX ≈ 24.7, σ ≈ 7.4)
- Transition matrix shows high persistence — crises last, recoveries last

### Component 3 — Monte Carlo Simulator
- Computes separate mean return vectors and covariance matrices for each regime
- Uses Cholesky decomposition to generate correlated daily returns
- Simulates 10,000 portfolio paths over 252 trading days
- Each path switches between regimes day-by-day via the Markov transition matrix
- Starting regime is the most recently detected state from live data

### Component 4 — Chebyshev Safety Net
- Applies the one-sided Chebyshev inequality to the simulated final values
- Produces a **distribution-free** worst-case loss bound — no normality assumption
- Formula: `VaR = μ - √(1/2α) × σ`
- Compared against empirical percentile VaR at 90%, 95%, and 99% confidence
- The gap between Chebyshev and empirical bounds represents the safety premium for assuming nothing about the distribution shape

### Component 5 — Bayesian Rebalancer
- Runs a Bayesian filter over the full VIX history to compute `P(Crisis)` each day
- Update rule: `P(Crisis | VIX_t) ∝ P(VIX_t | Crisis) × P(Crisis_{t-1} → Crisis_t)`
- Implements a **quantum superposition blend** — weights are a continuous mix rather than a hard switch:
  `w = P(Crisis) × crisis_weights + (1 - P(Crisis)) × calm_weights`
- Implements an **evanescent mode filter** (inspired by below-cutoff waveguide modes) — `P(Crisis)` must exceed 0.6 for 3+ consecutive days before a rebalancing action triggers, filtering out single-day VIX noise spikes

---

## Design Notes

### Why Log Returns?
Log returns are additive over time and more statistically symmetric than simple returns. A 10-day log return is simply the sum of 10 daily log returns, which makes them natural inputs for simulation.

### Why Chebyshev Instead of Normal VaR?
Classical VaR assumes normally distributed returns and therefore systematically underestimates tail risk. The 2008 financial crisis was theoretically a 25-sigma event under normality — statistically impossible, yet it happened. Chebyshev's inequality holds for *any* distribution, making the bound robust to fat tails and regime changes.

### The Quantum Superposition Analogy
Standard regime-switching models hard-assign states and snap between two extreme portfolios. This system instead maintains a continuous posterior `P(Crisis)` and blends portfolios proportionally — the market exists in a superposition of states until forced to collapse by sustained evidence. This produces smoother transitions, smaller drawdowns, and better long-run Sharpe ratios at the cost of slightly reduced bull-market upside.

### The Evanescent Mode Filter
In cylindrical waveguides, modes below the cutoff frequency do not propagate — they decay exponentially (evanescent modes). Applied here: short VIX spikes that don't sustain above the `P(Crisis) > 0.6` threshold for at least N days are treated as evanescent — they decay without propagating into a portfolio rebalancing decision. This prevents overtrading on noise.

---

## Data

| Parameter | Value |
|---|---|
| Data window | 2015-01-01 to 2026-05-31 |
| Trading days | ~2,800 |
| Assets | 10 (3 tech, 2 commodities, 2 bonds, 1 index, 1 EM, 1 defensive) |
| VIX source | CBOE via Yahoo Finance (^VIX) |

---

## Results Summary

| Metric | Value |
|---|---|
| Simulated 1-year mean return | ~16.2% |
| Simulated median return | ~15.9% |
| Empirical 5% VaR | ~$0.888 (11.2% loss) |
| Empirical 1% VaR | ~$0.781 (21.9% loss) |
| Chebyshev 95% VaR | ~$0.627 |
| Chebyshev 99% VaR | ~$-0.034 (full wipeout possible) |
| Crisis regime days (2015–2026) | 2,007 of 2,867 (~70%) |
| Current regime (May 2026) | Calm — P(Crisis) ≈ 0.3% |

---

## Installation

```bash
# Clone or create project directory
mkdir "The MCMC Portfolio Stress-Tester"
cd "The MCMC Portfolio Stress-Tester"

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install numpy pandas matplotlib seaborn scipy yfinance scikit-learn hmmlearn streamlit
```

---

## Running the Jupyter Notebook

Open `MCMC_Portfolio_Stress_Tester.ipynb` in JupyterLab or VS Code and run cells sequentially. Each cell is self-contained and builds on the previous one.

```bash
jupyter lab
```

---

## Running the Live Dashboard

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`. It:
- Pulls fresh data from Yahoo Finance on each run
- Refits the HMM on the latest data
- Shows current regime, `P(Crisis)`, today's recommended weights
- Reruns the Monte Carlo simulation
- Updates all visualizations

Use the sidebar to adjust the data window, number of simulations, simulation horizon, persistence filter threshold, and VaR confidence level.

---

## File Structure

```
The MCMC Portfolio Stress-Tester/
├── app.py                          # Live Streamlit dashboard
├── MCMC_Portfolio_Stress_Tester.ipynb  # Development notebook
├── README.md
├── .venv/
└── outputs/
    ├── correlation_matrix.png
    ├── vix_timeseries.png
    ├── regime_detection.png
    ├── regime_covariances.png
    ├── monte_carlo_fan_chart.png
    ├── chebyshev_var.png
    └── weight_evolution.png
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` | Matrix math, random sampling, Cholesky decomposition |
| `pandas` | Time series management, data alignment |
| `matplotlib` / `seaborn` | All visualizations |
| `scipy` | Normal distribution PDF for Bayesian likelihood |
| `yfinance` | Historical and live price data |
| `hmmlearn` | Gaussian Hidden Markov Model |
| `streamlit` | Live web dashboard |

---

## Possible Extensions

- **3-state HMM** — add an "Elevated" middle regime for finer resolution, mapping more closely to the cylindrical waveguide multi-mode analogy
- **Kalman filter** on raw VIX before feeding to HMM — separates true volatility signal from daily measurement noise
- **Shorting layer** — size short positions proportionally to `P(Crisis)` rather than binary on/off
- **Transaction cost model** — penalise rebalancing frequency in the optimizer
- **Walk-forward backtesting** — evaluate realized Sharpe ratio of the Bayesian rebalancer vs equal-weight benchmark
- **Streamlit auto-refresh** — use `st_autorefresh` component for fully autonomous daily updates

---

*Built as a capstone project integrating probability theory, stochastic processes, Bayesian inference, and signal processing concepts into a live quantitative finance system.*
