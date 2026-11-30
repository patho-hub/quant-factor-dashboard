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


def _zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu, sd = s.mean(), s.std()
    if sd is None or math.isnan(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / sd).clip(-3, 3)


def _spearman(x: pd.Series, y: pd.Series) -> float:
    """Rank-based Spearman via Pearson on ranks; avoids a scipy dependency."""
    return x.rank().corr(y.rank())


def _perf_metrics(port: pd.Series, bench: pd.Series) -> dict:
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
    sharpe = ann_port / vol_port if vol_port > 0 else None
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
        "sharpe": None if sharpe is None else round(float(sharpe), 2),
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


def run_backtest(market: str, tickers: list, benchmark: str) -> dict:
    tickers = list(tickers)
    try:
        data = yf.download(
            tickers + [benchmark], period=f"{LOOKBACK_MONTHS}mo", interval="1d",
            progress=False, group_by="ticker", auto_adjust=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[warn] backtest download {market}: {e}")
        return {"benchmark": benchmark, "metrics": {}, "nav": [], "ic": {}}

    try:
        close = data.xs("Close", axis=1, level=1)
    except Exception:  # noqa: BLE001
        close = data["Close"] if "Close" in data.columns else data

    close = close.dropna(how="all")
    me = close.resample("ME").last().dropna(how="all")
    rets = me.pct_change()
    months = list(me.index)
    if len(months) < 15:
        return {"benchmark": benchmark, "metrics": {}, "nav": [], "ic": {}}

    valid = [t for t in tickers if t in close.columns]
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
        k = max(MIN_NAMES, int(math.ceil(len(score) * TOP_PCT)))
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
        fwd = rets.loc[nxt]
        for fac, ser in [("momentum", mom), ("low_vol", lowv)]:
            common = ser.index.intersection(fwd.dropna().index)
            if len(common) >= MIN_NAMES:
                ic = _spearman(ser.loc[common], fwd.loc[common])
                if not pd.isna(ic):
                    ic_records[fac].append(float(ic))

    metrics = _perf_metrics(pd.Series(port_rets), pd.Series(bench_rets))
    dates = [d.strftime("%Y-%m") for d in months[14:14 + len(nav_port)]]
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

    return {
        "benchmark": benchmark,
        "avg_holdings": round(float(np.mean(picks_count)), 1) if picks_count else None,
        "metrics": metrics,
        "nav": nav,
        "ic": ic_out,
        "note": "Historical selection uses Momentum & Low-Vol only; Value/Quality are snapshot-only (no historical fundamentals).",
    }
