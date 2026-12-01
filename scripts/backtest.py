# -*- coding: utf-8 -*-
"""
Backtest & historical factor validation.

Methodology (kept reproducible and free of look-ahead bias):
  - Monthly rebalance on month-end closes, using only price history available at that date.
  - Historical stock selection uses the two price/volume factors that are reproducible from
    history: Momentum (12m - 0.3*1m) and Low Vol (negative 60d annualized vol). Value/Quality
    need historical fundamentals which Yahoo does not provide here, so they are NOT used in the
    historical backtest (they remain snapshot-only in the current cross-section view).
  - Portfolio: equal-weight top 30% by composite score (min 5 names) each period.
  - Benchmark per market: US=SPY, CA=XIC.TO, EU=IEUR, Gold=GLD.
  - Historical IC: monthly Spearman rank correlation between factor score and next-month return.
  - Risk-free rate: Sharpe is computed net of the latest ^IRX (13-week T-bill) annualized
    yield, fetched via yfinance at run time; on any fetch failure it falls back to 0.04
    (4%). The old Rf=0 Sharpe is kept as "sharpe_rf0" in metrics for transparency.
  - Robustness: the returned dict carries a "robustness" block with a first/second-half
    split of monthly excess returns and an ann_excess sensitivity to the top_pct
    selection threshold (20% / 30% / 40%). Price data is downloaded once and reused
    across the sensitivity runs; only the selection loop re-runs per top_pct.

Caveat: this is a factor-research backtest, not investment advice. Costs, taxes and
slippage are not modeled.
"""

import math
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

TRADING_DAYS = 252
MIN_NAMES = 5
TOP_PCT = 0.30
LOOKBACK_MONTHS = 36  # ~3 years
RISK_FREE_FALLBACK = 0.04  # 4% annualized, used only if ^IRX cannot be fetched

# Base note text (the small-sample part is appended dynamically with the
# actual period count, so no period count is hard-coded here).
BASE_NOTE = (
    "Historical selection uses Momentum & Low-Vol only — NOT the displayed "
    "4-factor score (Value/Quality are snapshot-only; no historical "
    "fundamentals from Yahoo). Costs, taxes and slippage are not modeled."
)


def _get_risk_free() -> float:
    """Latest ^IRX (13-week T-bill) annualized yield as a decimal.

    Fetches the last 5 days of ^IRX history and takes the most recent close
    (quoted in percent, e.g. 4.0 means 4% p.a.). On any failure — network
    error, empty history, or a non-numeric/NaN close — falls back to
    RISK_FREE_FALLBACK (0.04).
    """
    try:
        hist = yf.Ticker("^IRX").history(period="5d")
        if hist is None or len(hist) == 0:
            return RISK_FREE_FALLBACK
        last = hist["Close"].dropna()
        if len(last) == 0:
            return RISK_FREE_FALLBACK
        value = float(last.iloc[-1]) / 100.0
        if math.isnan(value) or value < 0:
            return RISK_FREE_FALLBACK
        return value
    except Exception:  # noqa: BLE001 - any ^IRX failure falls back silently
        return RISK_FREE_FALLBACK


def _zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu, sd = s.mean(), s.std()
    if sd is None or math.isnan(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / sd).clip(-3, 3)


def _spearman(x: pd.Series, y: pd.Series) -> float:
    """Rank-based Spearman via Pearson on ranks; avoids a scipy dependency."""
    return x.rank().corr(y.rank())


def _perf_metrics(port: pd.Series, bench: pd.Series, risk_free: float = 0.0) -> dict:
    port = port.dropna()
    bench = bench.reindex(port.index).dropna()
    if len(port) < 3:
        return {}
    n = len(port)
    cum_port = (1 + port).prod() - 1
    cum_bench = (1 + bench).prod() - 1
    # Monthly return series -> annualize with 12 periods per year.
    ann_port = (1 + port).prod() ** (12 / n) - 1
    ann_bench = (1 + bench).prod() ** (12 / len(bench)) - 1
    vol_port = port.std() * math.sqrt(12)
    vol_bench = bench.std() * math.sqrt(12)
    sharpe_rf0 = ann_port / vol_port if vol_port > 0 else None
    sharpe = (ann_port - risk_free) / vol_port if vol_port > 0 else None
    # Max drawdown on compounded equity curve.
    eq = (1 + port).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    excess = ann_port - ann_bench
    winrate = float((port > bench).mean()) if len(bench) else None
    return {
        "periods": int(len(port)),
        "cum_return": round(float(cum_port) * 100, 2),
        "bench_cum_return": round(float(cum_bench) * 100, 2),
        "ann_return": round(float(ann_port) * 100, 2),
        "bench_ann_return": round(float(ann_bench) * 100, 2),
        "ann_vol": round(float(vol_port) * 100, 2),
        "bench_ann_vol": round(float(vol_bench) * 100, 2),
        "risk_free": round(float(risk_free), 4),
        "sharpe": None if sharpe is None else round(float(sharpe), 2),
        "sharpe_rf0": None if sharpe_rf0 is None else round(float(sharpe_rf0), 2),
        "max_drawdown": round(float(dd) * 100, 2),
        "ann_excess": round(float(excess) * 100, 2),
        "monthly_winrate": None if winrate is None else round(winrate * 100, 1),
    }


def _factor_at(hist: pd.Series) -> dict:
    """Momentum and low-vol from a price history ending at the signal date."""
    h = hist.dropna()
    mom = None
    if len(h) >= 252:
        mom = h.iloc[-1] / h.iloc[-252] - 1 - 0.3 * h.pct_change().tail(21).sum()
    elif len(h) >= 60:
        mom = h.iloc[-1] / h.iloc[-60] - 1
    vol = None
    if len(h) >= 60:
        vol = -h.pct_change().tail(60).std() * math.sqrt(TRADING_DAYS)
    return {"momentum": mom, "low_vol": vol}


def _run_selection(close, me, rets, months, valid, benchmark, top_pct,
                   collect_ic=False):
    """One selection pass over already-downloaded price data.

    Monthly rebalance on month-end closes, Momentum + Low-Vol composite
    (0.6*z(mom) + 0.4*z(lowvol)), equal-weight top `top_pct` (min 5 names).
    No price look-ahead: factors use only history up to the signal date.
    Returns (port_rets, bench_rets, nav_port, nav_bench, ic_records,
    picks_count). IC is recorded only when collect_ic is True (the main run);
    sensitivity runs skip it because the factor scores are identical.
    """
    port_rets, bench_rets = [], []
    nav_port, nav_bench = [1.0], [1.0]
    ic_records = {"momentum": [], "low_vol": []}
    picks_count = []

    for i in range(13, len(months) - 1):
        sig = months[i]
        nxt = months[i + 1]
        factors = {t: _factor_at(close[t].loc[:sig]) for t in valid}
        mom = pd.Series({t: f["momentum"] for t, f in factors.items()}).dropna()
        lowv = pd.Series({t: f["low_vol"] for t, f in factors.items()}).dropna()
        if len(mom) < MIN_NAMES or len(lowv) < MIN_NAMES:
            continue

        score = _zscore(mom).reindex(lowv.index).fillna(0) * 0.6 + _zscore(lowv) * 0.4
        score = score.dropna()
        k = max(MIN_NAMES, int(math.ceil(len(score) * top_pct)))
        picks = score.sort_values(ascending=False).head(k).index.tolist()
        picks_count.append(len(picks))

        p_ret = rets.loc[nxt, picks].mean()
        b_ret = rets.loc[nxt, benchmark]
        if pd.isna(p_ret) or pd.isna(b_ret):
            continue
        port_rets.append(float(p_ret))
        bench_rets.append(float(b_ret))
        nav_port.append(nav_port[-1] * (1 + float(p_ret)))
        nav_bench.append(nav_bench[-1] * (1 + float(b_ret)))

        # Historical IC vs next-month return.
        if collect_ic:
            fwd = rets.loc[nxt]
            for fac, ser in [("momentum", mom), ("low_vol", lowv)]:
                common = ser.index.intersection(fwd.dropna().index)
                if len(common) >= MIN_NAMES:
                    ic = _spearman(ser.loc[common], fwd.loc[common])
                    if not pd.isna(ic):
                        ic_records[fac].append(float(ic))

    return port_rets, bench_rets, nav_port, nav_bench, ic_records, picks_count


def _ann_excess_pct(port_rets, bench_rets, risk_free=0.0):
    """Annualized excess return in percent, or None if not computable."""
    m = _perf_metrics(pd.Series(port_rets), pd.Series(bench_rets), risk_free)
    return m.get("ann_excess") if m else None


def _empty_result(benchmark):
    """Shape-compatible empty result (download failure / too little data)."""
    return {
        "benchmark": benchmark,
        "metrics": {},
        "nav": [],
        "ic": {},
        "robustness": {
            "split_half": {
                "first_half_ann_excess": None,
                "second_half_ann_excess": None,
            },
            "top_pct_sensitivity": {"20": None, "30": None, "40": None},
        },
        "note": BASE_NOTE + " No backtest periods were produced "
                "(insufficient data).",
    }


def run_backtest(market: str, tickers: list, benchmark: str, top_pct: float = TOP_PCT) -> dict:
    tickers = list(tickers)
    if not isinstance(top_pct, (int, float)) or not (0 < top_pct <= 1):
        top_pct = TOP_PCT
    try:
        # Price data is downloaded ONCE here and reused by every selection
        # pass below (main run + top_pct sensitivity runs).
        data = yf.download(
            tickers + [benchmark], period=f"{LOOKBACK_MONTHS}mo", interval="1d",
            progress=False, group_by="ticker", auto_adjust=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[warn] backtest download {market}: {e}")
        return _empty_result(benchmark)

    try:
        close = data.xs("Close", axis=1, level=1)
    except Exception:  # noqa: BLE001
        close = data["Close"] if "Close" in data.columns else data

    close = close.dropna(how="all")
    me = close.resample("ME").last().dropna(how="all")
    rets = me.pct_change()
    months = list(me.index)
    if len(months) < 15:
        return _empty_result(benchmark)

    valid = [t for t in tickers if t in close.columns]
    risk_free = _get_risk_free()

    # Main run at the requested top_pct (default 30%), with IC collection.
    port_rets, bench_rets, nav_port, nav_bench, ic_records, picks_count = \
        _run_selection(close, me, rets, months, valid, benchmark, top_pct,
                       collect_ic=True)

    metrics = _perf_metrics(pd.Series(port_rets), pd.Series(bench_rets), risk_free)
    periods = metrics.get("periods", 0)
    # NAV dates: the leading 1.0 sits at the signal month BEFORE the first
    # return month, so the series starts at months[13], not months[14].
    # (The old months[14:...] slice was off by one: it labelled the leading
    # point with the first return month, dropped the final point, and left
    # the chart one month stale — metrics were unaffected, they come from
    # the return series directly. Fixed in the E batch, Nov 30 2026.)
    dates = [d.strftime("%Y-%m") for d in months[13:13 + len(nav_port)]]
    nav = [{"date": dt, "port": round(p, 4), "bench": round(b, 4)}
           for dt, p, b in zip(dates, nav_port, nav_bench)]

    ic_out = {}
    for fac, vals in ic_records.items():
        if vals:
            arr = np.array(vals)
            ic_out[fac] = {
                "ic_mean": round(float(arr.mean()), 3),
                "icir": round(float(arr.mean() / arr.std()), 3) if arr.std() > 0 else None,
                "hit_rate": round(float((arr > 0).mean()) * 100, 1),
                "n": int(len(arr)),
            }
        else:
            ic_out[fac] = {"ic_mean": None, "icir": None, "hit_rate": None, "n": 0}

    # --- Robustness block -------------------------------------------------
    # Split-half: annualize each half's mean monthly excess return (x12),
    # expressed in percent like metrics["ann_excess"]. Missing = null.
    split_half = {"first_half_ann_excess": None, "second_half_ann_excess": None}
    if len(port_rets) >= 4 and len(port_rets) == len(bench_rets):
        excess = np.array(port_rets, dtype=float) - np.array(bench_rets, dtype=float)
        half = len(excess) // 2
        split_half = {
            "first_half_ann_excess": round(float(excess[:half].mean()) * 12 * 100, 2),
            "second_half_ann_excess": round(float(excess[half:].mean()) * 12 * 100, 2),
        }

    # Top-pct sensitivity: re-run only the selection loop (same downloaded
    # data) at 20% / 40%; the 30% value reuses the main run's ann_excess.
    # The main run's top_pct may differ from 0.30 if the caller passed one,
    # so the "30" entry is always computed at exactly 0.30 for comparability.
    sensitivity = {}
    for pct, key in [(0.20, "20"), (0.30, "30"), (0.40, "40")]:
        if pct == top_pct:
            sensitivity[key] = metrics.get("ann_excess") if metrics else None
        else:
            s_port, s_bench, _, _, _, _ = _run_selection(
                close, me, rets, months, valid, benchmark, pct, collect_ic=False)
            sensitivity[key] = _ann_excess_pct(s_port, s_bench, risk_free)

    robustness = {
        "split_half": split_half,
        "top_pct_sensitivity": sensitivity,
    }

    note = (
        BASE_NOTE
        + f" Small-sample caveat: only {periods} monthly period"
        + ("s" if periods != 1 else "")
        + " in this backtest — results are noisy and should not be "
          "over-interpreted."
    )

    return {
        "benchmark": benchmark,
        "avg_holdings": round(float(np.mean(picks_count)), 1) if picks_count else None,
        "metrics": metrics,
        "nav": nav,
        "ic": ic_out,
        "robustness": robustness,
        "note": note,
    }
