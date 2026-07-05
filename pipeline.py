import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

TICKERS = [
    "AAPL",  "MSFT",  "NVDA",  "GOOGL", "META",  "TSM",   "ASML",  "AMD",
    "LMT",   "RTX",   "NOC",   "BA",    "GD",    "HII",
    "XOM",   "CVX",   "COP",   "SLB",   "USO",   "XLE",
    "JNJ",   "UNH",   "PFE",   "ABBV",  "MRK",   "LLY",   "MDT",
    "GLD",   "IAU",   "GDX",   "PDBC",
    "TLT",   "IEF",   "BND",   "SPY",   "EEM",   "VNQ",
]

SECTORS = {
    "Tech":       ["AAPL","MSFT","NVDA","GOOGL","META","TSM","ASML","AMD"],
    "Defence":    ["LMT","RTX","NOC","BA","GD","HII"],
    "Energy":     ["XOM","CVX","COP","SLB","USO","XLE"],
    "Healthcare": ["JNJ","UNH","PFE","ABBV","MRK","LLY","MDT"],
    "Gold":       ["GLD","IAU","GDX","PDBC"],
    "Defensive":  ["TLT","IEF","BND","SPY","EEM","VNQ"],
}

CALM_WEIGHTS = np.array([
    0.06, 0.06, 0.05, 0.04, 0.04, 0.03, 0.03, 0.03,
    0.02, 0.02, 0.02, 0.02, 0.01, 0.01,
    0.02, 0.02, 0.02, 0.02, 0.02, 0.02,
    0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01,
    0.01, 0.01, 0.01, 0.01,
    0.04, 0.03, 0.03, 0.05, 0.02, 0.01,
])

CRISIS_WEIGHTS = np.array([
    0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
    0.05, 0.05, 0.04, 0.03, 0.03, 0.02,
    0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
    0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02,
    0.05, 0.04, 0.03, 0.02,
    0.08, 0.07, 0.05, 0.02, 0.01, 0.01,
])

assert len(TICKERS)      == len(CALM_WEIGHTS)
assert len(CALM_WEIGHTS) == len(CRISIS_WEIGHTS)

CALM_WEIGHTS   = CALM_WEIGHTS   / CALM_WEIGHTS.sum()
CRISIS_WEIGHTS = CRISIS_WEIGHTS / CRISIS_WEIGHTS.sum()

CRISIS_STATE = 0
CALM_STATE   = 1


def _safe_series(df_or_series, name):
    if isinstance(df_or_series, pd.DataFrame):
        return df_or_series.iloc[:, 0].rename(name)
    return df_or_series.rename(name)


def _fit_hmm(vix_values):
    hmm = GaussianHMM(
        n_components=2, covariance_type="full",
        n_iter=1000, random_state=42,
    )
    hmm.fit(vix_values.reshape(-1, 1))
    crisis_state = int(np.argmax([hmm.means_[0][0], hmm.means_[1][0]]))
    calm_state   = 1 - crisis_state
    return hmm, crisis_state, calm_state


def _bayesian_filter(vix_series, hmm, crisis_state, calm_state,
                     start_regime, persistence_thr,
                     calm_w, crisis_w):
    crisis_vix_mean = hmm.means_[crisis_state][0]
    calm_vix_mean   = hmm.means_[calm_state][0]
    crisis_vix_std  = np.sqrt(hmm.covars_[crisis_state][0][0])
    calm_vix_std    = np.sqrt(hmm.covars_[calm_state][0][0])
    p_stay_crisis   = hmm.transmat_[crisis_state, crisis_state]
    p_stay_calm     = hmm.transmat_[calm_state,   calm_state]

    p_c      = 1.0 if start_regime == crisis_state else 0.0
    counter  = 0
    c_probs  = []
    b_weights = []
    act_c    = []

    for v in vix_series.values:
        p_pred = p_c * p_stay_crisis + (1 - p_c) * (1 - p_stay_calm)
        lc     = norm.pdf(v, crisis_vix_mean, crisis_vix_std)
        lk     = norm.pdf(v, calm_vix_mean,   calm_vix_std)
        num    = lc * p_pred
        den    = num + lk * (1 - p_pred)
        p_c    = num / den if den > 0 else p_pred
        counter = counter + 1 if p_c > 0.6 else max(0, counter - 1)
        act_c.append(counter >= persistence_thr)
        w = p_c * crisis_w + (1 - p_c) * calm_w
        c_probs.append(p_c)
        b_weights.append(w)

    return np.array(c_probs), np.array(b_weights), np.array(act_c)


# ─────────────────────────────────────────────
# CHANNEL 2 — MOMENTUM WITH EXPONENTIAL DECAY
# ─────────────────────────────────────────────

def compute_momentum_score(returns_window, decay_alpha=0.1):
    """
    Computes a momentum score from 0 to 1 using exponential decay weighting.
    Recent days have full amplitude; older days have decayed amplitude.
    This is the transmission line attenuation function applied to time.

    decay_alpha controls the attenuation rate:
        0.05 = slow decay (long memory, ~300m analog)
        0.10 = medium decay (default)
        0.20 = fast decay (short memory, high attenuation)

    Returns:
        score  -- float 0 to 1 (1 = strong upward momentum)
        p_crisis_momentum -- inverted score used as regime probability
    """
    n = len(returns_window)
    if n == 0:
        return 0.5, 0.5

    decay_weights = np.exp(-decay_alpha * np.arange(n)[::-1])
    decay_weights = decay_weights / decay_weights.sum()

    weighted_returns  = returns_window.multiply(decay_weights, axis=0)
    asset_momentum    = weighted_returns.sum()
    positive_fraction = (asset_momentum > 0).mean()
    score             = float(positive_fraction)
    p_crisis_momentum = 1.0 - score

    return score, p_crisis_momentum


def jones_matrix_blend(p_crisis_vix, p_crisis_momentum,
                       alpha=0.5, beta=0.5,
                       calm_w=None, crisis_w=None):
    """
    Dual-channel weight blending using Jones matrix rotation.
    Analogous to combining RHCP and LHCP polarization channels.

    Channel 1 (RHCP analog): VIX / HMM regime
    Channel 2 (LHCP analog): Momentum with exponential decay

    alpha -- weight of VIX channel
    beta  -- weight of momentum channel
    alpha + beta should equal 1.0

    The Jones rotation matrix keeps the two channels orthogonal,
    preventing them from interfering the same way circular polarization
    prevents multipath interference.
    """
    assert calm_w   is not None
    assert crisis_w is not None

    w_vix = p_crisis_vix      * crisis_w + (1 - p_crisis_vix)      * calm_w
    w_mom = p_crisis_momentum * crisis_w + (1 - p_crisis_momentum)  * calm_w

    theta   = np.arctan2(beta, alpha)
    cos_t   = np.cos(theta)
    sin_t   = np.sin(theta)

    w_final = cos_t * w_vix + sin_t * w_mom
    w_final = np.abs(w_final)
    w_final = w_final / w_final.sum()

    return w_final, float(alpha * p_crisis_vix + beta * p_crisis_momentum)


def compute_dual_channel_series(returns, vix_aligned, c_probs,
                                calm_w, crisis_w,
                                lookback=20, decay_alpha=0.1,
                                alpha=0.5, beta=0.5):
    """
    Runs the dual-channel Jones matrix blend over the full history.
    Returns weight_df and combined p_crisis series.
    """
    dual_weights  = []
    dual_p_crisis = []

    dates = vix_aligned.index

    for i, date in enumerate(dates):
        p_crisis_vix = float(c_probs[i])

        ret_window = returns.loc[returns.index <= date].iloc[-lookback:]
        if len(ret_window) < 5:
            w_final       = calm_w.copy()
            p_crisis_comb = p_crisis_vix
        else:
            _, p_crisis_mom = compute_momentum_score(ret_window, decay_alpha)
            w_final, p_crisis_comb = jones_matrix_blend(
                p_crisis_vix, p_crisis_mom,
                alpha=alpha, beta=beta,
                calm_w=calm_w, crisis_w=crisis_w,
            )

        dual_weights.append(w_final)
        dual_p_crisis.append(p_crisis_comb)

    dual_weight_df = pd.DataFrame(
        dual_weights,
        index=dates,
        columns=returns.columns[:len(calm_w)],
    )
    dual_cp_series = pd.Series(dual_p_crisis, index=dates)

    return dual_weight_df, dual_cp_series


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(
    start="2015-01-01",
    end="2026-05-31",
    n_sims=5000,
    n_days=252,
    persistence_thr=3,
    interval="1d",
    momentum_lookback=20,
    decay_alpha=0.1,
    channel_alpha=0.5,
    channel_beta=0.5,
):
    """
    interval: "1d" for daily, "1h" for hourly
    Hourly data gives intraday regime updates.
    Note: yfinance only provides 60 days of hourly data.
    For hourly mode start is automatically adjusted.
    """
    if interval == "1h":
        from datetime import datetime, timedelta
        end_dt   = pd.Timestamp(end)
        start_dt = end_dt - timedelta(days=59)
        start    = str(start_dt.date())

    raw = yf.download(
        TICKERS, start=start, end=end,
        auto_adjust=True, progress=False,
        interval=interval,
    )
    prices = raw["Close"][TICKERS].ffill().dropna()

    if interval == "1h":
        prices.index = prices.index.tz_localize(None) if prices.index.tz is None \
                       else prices.index.tz_convert(None)

    returns = np.log(prices / prices.shift(1)).dropna()

    valid_tickers = [t for t in TICKERS if t in returns.columns]
    returns       = returns[valid_tickers]
    n_assets      = len(valid_tickers)

    calm_w   = CALM_WEIGHTS[:n_assets]   / CALM_WEIGHTS[:n_assets].sum()
    crisis_w = CRISIS_WEIGHTS[:n_assets] / CRISIS_WEIGHTS[:n_assets].sum()

    vix_raw = yf.download(
        "^VIX", start=start, end=end,
        auto_adjust=True, progress=False,
        interval="1d",
    )
    vix_close = _safe_series(vix_raw["Close"], "VIX")

    if vix_close.empty:
        raise ValueError(
            "VIX data returned empty. Check your date range and internet connection."
        )

    if interval == "1h":
        vix_daily = vix_close.copy()
        vix_daily.index = pd.to_datetime(vix_daily.index).tz_localize(None) \
                          if vix_daily.index.tz is None \
                          else pd.to_datetime(vix_daily.index).tz_convert(None)
        vix_daily.index = vix_daily.index.normalize()

        ret_dates_normalized = pd.to_datetime(
            [str(d)[:10] for d in returns.index]
        )
        vix_mapped = [
            vix_daily.asof(d) if d >= vix_daily.index[0] else np.nan
            for d in ret_dates_normalized
        ]
        vix_close = pd.Series(vix_mapped, index=returns.index, name="VIX")
    else:
        vix_close = vix_close.reindex(returns.index, method="ffill")

    vix_aligned = vix_close.ffill().dropna()

    if len(vix_aligned) == 0:
        raise ValueError(
            "VIX alignment produced 0 rows. "
            "In hourly mode yfinance only provides 60 days — "
            "switch to daily mode for longer date ranges."
        )

    returns     = returns.reindex(vix_aligned.index).dropna()
    vix_aligned = vix_aligned.reindex(returns.index).dropna()
    returns     = returns.reindex(vix_aligned.index).dropna()

    if len(vix_aligned) < 10:
        raise ValueError(
            f"Only {len(vix_aligned)} aligned rows after processing. "
            "Not enough data to fit HMM — use a wider date range."
        )

    hmm, crisis_state, calm_state = _fit_hmm(vix_aligned.values)
    states = hmm.predict(vix_aligned.values.reshape(-1, 1))

    regime_s       = pd.Series(states, index=vix_aligned.index)
    regime_aligned = regime_s.reindex(returns.index).dropna().astype(int)
    current_regime = int(regime_aligned.iloc[-1])

    calm_ret    = returns[regime_aligned == calm_state]
    crisis_ret  = returns[regime_aligned == crisis_state]
    calm_mean   = calm_ret.mean().values
    crisis_mean = crisis_ret.mean().values
    calm_cov    = calm_ret.cov().values   * 252
    crisis_cov  = crisis_ret.cov().values * 252

    L_calm   = np.linalg.cholesky(calm_cov   / 252)
    L_crisis = np.linalg.cholesky(crisis_cov / 252)

    p_crisis_to_crisis = hmm.transmat_[crisis_state, crisis_state]
    p_calm_to_crisis   = hmm.transmat_[calm_state,   crisis_state]
    weights_eq         = np.ones(n_assets) / n_assets

    paths = np.ones((n_sims, n_days + 1))
    for sim in range(n_sims):
        reg = current_regime
        for day in range(1, n_days + 1):
            if reg == crisis_state:
                reg = crisis_state if np.random.rand() < p_crisis_to_crisis \
                      else calm_state
            else:
                reg = calm_state if np.random.rand() > p_calm_to_crisis \
                      else crisis_state
            mu_d = crisis_mean if reg == crisis_state else calm_mean
            L_d  = L_crisis    if reg == crisis_state else L_calm
            dr   = mu_d + L_d @ np.random.standard_normal(n_assets)
            paths[sim, day] = paths[sim, day-1] * (
                1 + np.dot(weights_eq, dr)
            )

    final_vals = paths[:, -1]
    mu_f       = final_vals.mean()
    sigma_f    = final_vals.std()

    cheby_vars = {}
    emp_vars   = {}
    for c in [0.90, 0.95, 0.99]:
        alpha_c       = 1 - c
        k             = np.sqrt(1 / (2 * alpha_c))
        cheby_vars[c] = mu_f - k * sigma_f
        emp_vars[c]   = np.percentile(final_vals, alpha_c * 100)

    c_probs, b_weights, act_c = _bayesian_filter(
        vix_aligned, hmm, crisis_state, calm_state,
        current_regime, persistence_thr, calm_w, crisis_w,
    )

    weight_df = pd.DataFrame(b_weights, index=vix_aligned.index,
                              columns=valid_tickers)
    cp_series = pd.Series(c_probs, index=vix_aligned.index)

    dual_weight_df, dual_cp_series = compute_dual_channel_series(
        returns, vix_aligned, c_probs,
        calm_w, crisis_w,
        lookback=momentum_lookback,
        decay_alpha=decay_alpha,
        alpha=channel_alpha,
        beta=channel_beta,
    )

    latest_ret   = returns.iloc[-momentum_lookback:]
    mom_score, p_crisis_mom = compute_momentum_score(latest_ret, decay_alpha)
    w_dual_now, p_dual_now  = jones_matrix_blend(
        float(c_probs[-1]), p_crisis_mom,
        alpha=channel_alpha, beta=channel_beta,
        calm_w=calm_w, crisis_w=crisis_w,
    )

    return {
        "prices":            prices,
        "returns":           returns,
        "vix":               vix_aligned,
        "hmm":               hmm,
        "crisis_state":      crisis_state,
        "calm_state":        calm_state,
        "states":            pd.Series(states, index=vix_aligned.index),
        "regime_aligned":    regime_aligned,
        "valid_tickers":     valid_tickers,
        "calm_mean":         calm_mean,
        "crisis_mean":       crisis_mean,
        "calm_cov":          calm_cov,
        "crisis_cov":        crisis_cov,
        "paths":             paths,
        "final_vals":        final_vals,
        "mu_f":              mu_f,
        "sigma_f":           sigma_f,
        "cheby_vars":        cheby_vars,
        "emp_vars":          emp_vars,
        "weight_df":         weight_df,
        "cp_series":         cp_series,
        "act_c":             act_c,
        "dual_weight_df":    dual_weight_df,
        "dual_cp_series":    dual_cp_series,
        "current_p_crisis":  float(c_probs[-1]),
        "current_p_crisis_momentum": float(p_crisis_mom),
        "current_p_crisis_dual":     float(p_dual_now),
        "current_weights":           b_weights[-1],
        "current_weights_dual":      w_dual_now,
        "momentum_score":            float(mom_score),
        "n_days":            n_days,
        "n_sims":            n_sims,
        "interval":          interval,
        "crisis_vix_mean":   float(hmm.means_[crisis_state][0]),
        "calm_vix_mean":     float(hmm.means_[calm_state][0]),
        "crisis_vix_std":    float(np.sqrt(hmm.covars_[crisis_state][0][0])),
        "calm_vix_std":      float(np.sqrt(hmm.covars_[calm_state][0][0])),
    }


# ─────────────────────────────────────────────
# WALK-FORWARD BACKTEST
# ─────────────────────────────────────────────

def walk_forward_backtest(
    start="2015-01-01",
    end="2026-05-31",
    test_years=1,
    persistence_thr=3,
    decay_alpha=0.1,
    channel_alpha=0.5,
    channel_beta=0.5,
    momentum_lookback=20,
):
    raw     = yf.download(TICKERS, start=start, end=end,
                          auto_adjust=True, progress=False)
    prices  = raw["Close"][TICKERS].ffill().dropna()
    returns = np.log(prices / prices.shift(1)).dropna()

    vix_raw     = yf.download("^VIX", start=start, end=end,
                               auto_adjust=True, progress=False)
    vix_close   = _safe_series(vix_raw["Close"], "VIX")
    vix_aligned = vix_close.reindex(returns.index).ffill().dropna()
    returns     = returns.reindex(vix_aligned.index).dropna()

    valid_tickers = [t for t in TICKERS if t in returns.columns]
    returns       = returns[valid_tickers]
    n_assets      = len(valid_tickers)
    calm_w        = CALM_WEIGHTS[:n_assets]   / CALM_WEIGHTS[:n_assets].sum()
    crisis_w      = CRISIS_WEIGHTS[:n_assets] / CRISIS_WEIGHTS[:n_assets].sum()
    eq_w          = np.ones(n_assets) / n_assets

    all_dates = returns.index
    test_size = int(test_years * 252)
    results   = []

    for window in range(6):
        train_end_idx = len(all_dates) - (window * test_size + test_size)
        if train_end_idx < 252 * 3:
            break

        train_idx = all_dates[:train_end_idx]
        test_idx  = all_dates[train_end_idx: train_end_idx + test_size]
        if len(test_idx) < 20:
            break

        ret_train = returns.loc[train_idx]
        ret_test  = returns.loc[test_idx]
        vix_train = vix_aligned.loc[train_idx]
        vix_test  = vix_aligned.loc[test_idx]

        hmm, crisis_state, calm_state = _fit_hmm(vix_train.values)
        states_train  = hmm.predict(vix_train.values.reshape(-1, 1))
        start_regime  = int(states_train[-1])

        c_probs, _, _ = _bayesian_filter(
            vix_test, hmm, crisis_state, calm_state,
            start_regime, persistence_thr, calm_w, crisis_w,
        )

        strategy_rets    = []
        dual_rets        = []
        benchmark_rets   = []

        for i, (date, row) in enumerate(ret_test.iterrows()):
            p_vix = float(c_probs[i])

            ret_window = ret_train.iloc[-momentum_lookback:] if i == 0 \
                         else pd.concat([ret_train, ret_test.iloc[:i]]).iloc[-momentum_lookback:]
            _, p_mom = compute_momentum_score(ret_window, decay_alpha)

            w_single, _    = jones_matrix_blend(p_vix, p_vix,
                                                 alpha=1.0, beta=0.0,
                                                 calm_w=calm_w, crisis_w=crisis_w)
            w_dual, _      = jones_matrix_blend(p_vix, p_mom,
                                                 alpha=channel_alpha,
                                                 beta=channel_beta,
                                                 calm_w=calm_w, crisis_w=crisis_w)

            strategy_rets.append(np.dot(w_single,  row.values))
            dual_rets.append(np.dot(w_dual,        row.values))
            benchmark_rets.append(np.dot(eq_w,     row.values))

        def sharpe(r):
            r = np.array(r)
            return (r.mean() * 252) / (r.std() * np.sqrt(252)) if r.std() > 0 else 0

        def max_dd(r):
            r  = np.array(r)
            c  = np.cumprod(1 + r)
            pk = np.maximum.accumulate(c)
            return float(((c - pk) / pk).min())

        def calmar(r):
            ann = np.array(r).mean() * 252
            mdd = abs(max_dd(r))
            return ann / mdd if mdd > 0 else 0

        results.append({
            "window":           window + 1,
            "train_end":        str(train_idx[-1].date()),
            "test_start":       str(test_idx[0].date()),
            "test_end":         str(test_idx[-1].date()),
            "single_sharpe":    round(sharpe(strategy_rets), 3),
            "dual_sharpe":      round(sharpe(dual_rets),     3),
            "benchmark_sharpe": round(sharpe(benchmark_rets),3),
            "single_return":    round(np.mean(strategy_rets) * 252, 4),
            "dual_return":      round(np.mean(dual_rets)     * 252, 4),
            "benchmark_return": round(np.mean(benchmark_rets)* 252, 4),
            "single_mdd":       round(max_dd(strategy_rets), 4),
            "dual_mdd":         round(max_dd(dual_rets),     4),
            "benchmark_mdd":    round(max_dd(benchmark_rets),4),
            "single_calmar":    round(calmar(strategy_rets), 3),
            "dual_calmar":      round(calmar(dual_rets),     3),
            "benchmark_calmar": round(calmar(benchmark_rets),3),
            "dual_beats_single":    sharpe(dual_rets) > sharpe(strategy_rets),
            "dual_beats_benchmark": sharpe(dual_rets) > sharpe(benchmark_rets),
        })

    return pd.DataFrame(results)