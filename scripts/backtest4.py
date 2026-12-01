# -*- coding: utf-8 -*-
"""
backtest4.py — 4-factor point-in-time backtest for the US universe
(dashboard version, E batch).

Methodology (mirrors scripts/backtest.py exactly, except the signal):
  - Monthly rebalance on month-end closes; portfolio return = next month's
    return. Equal-weight top 30% by composite score (min 5 names).
  - Benchmark SPY. Metrics via backtest._perf_metrics (same definitions:
    periods, ann return, ann excess, Sharpe Rf-adjusted via ^IRX with 0.04
    fallback, max drawdown, monthly win rate). Costs/taxes/slippage not
    modeled.
  - Signals use ONLY data available at the signal date (PIT fundamentals
    from factors.py + price history up to the signal date).
  - Z-scores are raw, clipped [-3,3] (backtest.py _zscore); the dashboard's
    0-10 scaling is NOT used.

Variant (a) — the one wired into the dashboard: regime-weighted 4-factor.
Each month's composite uses that month's proxy-regime weights
(REGIME_WEIGHTS, proxy-only — the 14-bank consensus has no monthly
history, so no blend is possible here). Variant (b) equal-weighted and the
2-factor replication exist only in run_variants() (standalone verification
against the prototype's results.json).

Windows (H batch, Dec 2026 — primary extended back to 2020-01):
  - primary: returns from 2020-01 through the latest return month
    (currently 83 months, 2020-01–2026-11). Headline metrics, NAV and
    robustness are computed on this window.
  - recent: returns from 2025-01 (currently 23 months) — the old E-batch
    primary, kept for continuity so the E-batch headline stays visible.
  - full: every return month the factor grid allows (currently 93 months,
    returns 2019-03..2026-11).

The dashboard block (build_us_backtest_block) keeps the same shape as the
old 2-factor blocks (benchmark / avg_holdings / metrics / nav / ic /
robustness / note) so the frontend needs no structural change, and adds:
method + method_label, windows {primary, recent, full}, and a pit metadata block
(source, coverage, staleness guard, shares fallback).

Pipeline entry point for scripts/fetch_data.py:
    build_us_backtest_block(us_tickers) -> dict (the "us" backtest block)
It runs fetch_edgar.main() (EDGAR refresh, ~160 s cold) + factors
build_factors() first; on any failure it raises and the caller falls back
to the previous committed US block, then to the 2-factor backtest.

Standalone (verification): python scripts/backtest4.py runs run_variants()
against the already-generated data/factors_monthly.json +
data/prices.parquet and writes results.json — same shape as the prototype,
so it can be diffed against qfd-pit-prototype/results.json.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import backtest as bt2  # noqa: E402  (existing 2-factor implementation)
import fetch_edgar  # noqa: E402  (EDGAR download + extraction)
import factors as fac  # noqa: E402  (PIT monthly factors)
from factors import US_TICKERS  # noqa: E402

FACTORS_PATH = DATA / "factors_monthly.json"
PRICES_PATH = DATA / "prices.parquet"
RESULTS_PATH = BASE / "results.json"

MIN_NAMES = 5
TOP_PCT = 0.30
FACTOR_KEYS = ["value", "quality", "momentum", "low_vol"]
# Primary window (H batch): returns from Jan 2020 (extended back to the
# COVID crash). The old E-batch primary (Jan 2025) is kept as RECENT_START.
PRIMARY_START = "2020-01"
RECENT_START = "2025-01"

METHOD_LABEL = ("4-factor · PIT fundamentals (SEC EDGAR) · "
                "proxy-regime weights")


def _spearman(x: pd.Series, y: pd.Series) -> float:
    return x.rank().corr(y.rank())


def run_selection(by_signal, close, weights_fn, top_pct,
                  collect_ic=False):
    """One monthly-selection pass over the factor grid.

    Same structure as backtest.py _run_selection: signal months[i], return
    months[i+1], i in range(13, len(months)-1). weights_fn(month_dict) ->
    {factor: weight} for the composite; the composite renormalises weights
    over the factors available for each name. Returns (records, ic) where
    records is a list of per-return-month dicts and ic maps each factor to
    its list of monthly Spearman ICs (only when collect_ic is True).
    """
    me = close.resample("ME").last().dropna(how="all")
    rets = me.pct_change()
    months = list(me.index)
    records = []
    ic = {f: [] for f in FACTOR_KEYS}
    for i in range(13, len(months) - 1):
        sig, nxt = months[i], months[i + 1]
        sig_str = sig.strftime("%Y-%m-%d")
        m = by_signal.get(sig_str)
        if m is None:
            continue
        scores = m["scores"]
        weights = weights_fn(m)

        comp = {}
        for t, s in scores.items():
            avail = {f: s[f] for f in FACTOR_KEYS
                     if s.get(f) is not None and f in weights}
            if not avail:
                continue
            wsum = sum(weights[f] for f in avail)
            comp[t] = sum(weights[f] * v for f, v in avail.items()) / wsum
        if len(comp) < MIN_NAMES:
            continue
        s = pd.Series(comp).dropna()
        k = max(MIN_NAMES, int(math.ceil(len(s) * top_pct)))
        picks = s.sort_values(ascending=False).head(k).index.tolist()

        fwd = rets.loc[nxt]
        p_ret = fwd.reindex(picks).mean()
        b_ret = fwd.get("SPY")
        if pd.isna(p_ret) or b_ret is None or pd.isna(b_ret):
            continue
        records.append({
            "return_month": nxt.strftime("%Y-%m"),
            "signal": sig_str,
            "regime": m["regime"]["quadrant"],
            "growth_proxy": m["regime"]["growth_proxy"],
            "inflation_proxy": m["regime"]["inflation_proxy"],
            "weights": {f: float(weights[f]) for f in FACTOR_KEYS
                        if f in weights},
            "picks": picks,
            "n_scored": len(comp),
            "n_full_vq_picks": sum(
                1 for t in picks
                if scores[t].get("value") is not None
                and scores[t].get("quality") is not None),
            "ret": float(p_ret),
            "bench_ret": float(b_ret),
        })

        if collect_ic:
            for f in FACTOR_KEYS:
                ser = pd.Series({t: sc[f] for t, sc in scores.items()}).dropna()
                common = ser.index.intersection(fwd.dropna().index)
                if len(common) >= MIN_NAMES:
                    v = _spearman(ser.loc[common], fwd.loc[common])
                    if not pd.isna(v):
                        ic[f].append(float(v))
    return records, ic


def _metrics(records, risk_free):
    """_perf_metrics for a record list, plus first/last return month."""
    port = pd.Series([r["ret"] for r in records])
    bench = pd.Series([r["bench_ret"] for r in records])
    m = bt2._perf_metrics(port, bench, risk_free)
    if records:
        m["first_month"] = records[0]["return_month"]
        m["last_month"] = records[-1]["return_month"]
    return m


def _nav(records):
    """NAV curve: leading 1.0 at the signal month of the first return,
    then one point per return month."""
    nav_port, nav_bench = [1.0], [1.0]
    for r in records:
        nav_port.append(nav_port[-1] * (1 + r["ret"]))
        nav_bench.append(nav_bench[-1] * (1 + r["bench_ret"]))
    dates = [records[0]["signal"][:7]] + [r["return_month"] for r in records]
    return [{"date": d, "port": round(float(p), 4), "bench": round(float(b), 4)}
            for d, p, b in zip(dates, nav_port, nav_bench)]


def _robustness(primary_records, by_signal, close, weights_fn, risk_free):
    """Split-half + top-pct sensitivity for the primary window, same
    definitions as backtest.py (split-half annualises each half's mean
    monthly excess x12; sensitivity re-runs selection at 20%/40%)."""
    out = {"split_half": {"first_half_ann_excess": None,
                          "second_half_ann_excess": None},
           "top_pct_sensitivity": {"20": None, "30": None, "40": None}}
    if len(primary_records) >= 4:
        excess = np.array([r["ret"] - r["bench_ret"] for r in primary_records],
                          dtype=float)
        half = len(excess) // 2
        out["split_half"] = {
            "first_half_ann_excess": round(float(excess[:half].mean()) * 12 * 100, 2),
            "second_half_ann_excess": round(float(excess[half:].mean()) * 12 * 100, 2),
        }
    for pct, key in [(0.20, "20"), (0.30, "30"), (0.40, "40")]:
        recs, _ = run_selection(by_signal, close, weights_fn, pct)
        prim = [r for r in recs if r["return_month"] >= PRIMARY_START]
        out["top_pct_sensitivity"][key] = _metrics(prim, risk_free).get("ann_excess")
    return out


def _ic_out(ic):
    out = {}
    for f, vals in ic.items():
        if vals:
            arr = np.array(vals)
            out[f] = {
                "ic_mean": round(float(arr.mean()), 3),
                "icir": round(float(arr.mean() / arr.std()), 3) if arr.std() > 0 else None,
                "hit_rate": round(float((arr > 0).mean()) * 100, 1),
                "n": int(len(arr)),
            }
        else:
            out[f] = {"ic_mean": None, "icir": None, "hit_rate": None, "n": 0}
    return out


def build_us_backtest_block(tickers, risk_free=None):
    """Full pipeline for the dashboard's US backtest block (variant (a)).

    Runs fetch_edgar.main() + factors.build_factors() (refreshing EDGAR
    data and the monthly factor grid), then the regime-weighted 4-factor
    selection. Returns the dashboard-shaped block. Raises on any failure —
    the caller (scripts/fetch_data.py) falls back to the previous committed
    US block, then to the 2-factor backtest.
    """
    if set(tickers) != set(US_TICKERS):
        raise ValueError(
            f"US universe mismatch: fetch_data UNIVERSE['us'] != "
            f"backtest4 US_TICKERS "
            f"(extra: {sorted(set(tickers) - set(US_TICKERS))}, "
            f"missing: {sorted(set(US_TICKERS) - set(tickers))})")
    fetch_edgar.main()
    fac_result = fac.build_factors()
    by_signal = {m["signal"]: m for m in fac_result["months"]}
    close = pd.read_parquet(PRICES_PATH)
    if risk_free is None:
        risk_free = bt2._get_risk_free()
    print(f"[bt4] risk-free (^IRX, fallback 0.04): {risk_free}")

    weights_regime = lambda m: m["regime"]["weights"]  # noqa: E731
    records, ic = run_selection(by_signal, close, weights_regime, TOP_PCT,
                                collect_ic=True)
    if not records:
        raise ValueError("4-factor selection produced no return months")
    primary = [r for r in records if r["return_month"] >= PRIMARY_START]
    if not primary:
        raise ValueError("4-factor selection produced no primary-window months")

    metrics = _metrics(primary, risk_free)
    full_metrics = _metrics(records, risk_free)
    recent = [r for r in records if r["return_month"] >= RECENT_START]
    recent_metrics = _metrics(recent, risk_free)
    periods = metrics.get("periods", 0)

    # Coverage over the primary signals: names with both Value+Quality at
    # every primary signal month.
    prim_signals = [r["signal"] for r in primary]
    full_vq = 0
    for t in US_TICKERS:
        if all(by_signal[s]["scores"].get(t, {}).get("value") is not None
               and by_signal[s]["scores"].get(t, {}).get("quality") is not None
               for s in prim_signals):
            full_vq += 1

    note = (
        "4-factor backtest (Value/Quality from SEC EDGAR point-in-time "
        "fundamentals — 10-Q/10-K XBRL, filed <= signal date; Momentum / "
        "Low-Vol from prices). Monthly rebalance, equal-weight top 30% "
        "(min 5 names), regime weights from the market proxy only (no "
        "bank-consensus blend — no monthly history exists). EV/EBIT uses "
        "TTM operating income as EBIT proxy (EBITDA unavailable in "
        "companyfacts). Costs, taxes and slippage are not modeled. "
        f"Primary window: {periods} monthly periods (2020-01–latest). "
        "Survivorship caveat: the 59 names are today's universe applied "
        "back to 2020 — names delisted since then never enter; CRWV (IPO "
        "2025) and CEG (spin-off 2022) enter only once they exist. Honest "
        "read: on the long window the regime-weight edge over the 2-factor "
        "replication is small, with a deeper max drawdown — the 23-month "
        "edge was window-specific; the value is year-diversification (it "
        "wins the years momentum loses badly). Factor ICs near zero — "
        "feasibility, not a verdict. See README for the H-batch numbers."
    )
    block = {
        "benchmark": "SPY",
        "method": "4-factor-pit",
        "method_label": METHOD_LABEL,
        "avg_holdings": round(float(np.mean([len(r["picks"]) for r in primary])), 1),
        "metrics": metrics,
        "nav": _nav(primary),
        "ic": _ic_out(ic),
        "robustness": _robustness(primary, by_signal, close, weights_regime,
                                  risk_free),
        "windows": {
            "primary": {"label": f"{metrics.get('first_month')}–{metrics.get('last_month')}",
                        "metrics": metrics},
            "recent": {"label": f"{recent_metrics.get('first_month')}–{recent_metrics.get('last_month')}",
                       "metrics": recent_metrics},
            "full": {"label": f"{full_metrics.get('first_month')}–{full_metrics.get('last_month')}",
                     "metrics": full_metrics},
        },
        "pit": {
            "source": "SEC EDGAR companyfacts (10-Q/10-K XBRL), filed <= signal date",
            "as_of": fac_result["months"][-1]["signal"],
            "universe": len(US_TICKERS),
            "coverage_full_vq_primary": full_vq,
            "avg_full_vq_in_picks": round(
                float(np.mean([r["n_full_vq_picks"] for r in primary])), 1),
            "shares_fallback_non_pit": ["META", "CRWV", "MA", "V", "NKE"],
            "staleness_guard_days": fac.MAX_STALE_DAYS,
        },
        "note": note,
    }
    print(f"[bt4] US 4F primary {metrics.get('first_month')}..{metrics.get('last_month')}: "
          f"periods={metrics.get('periods')} sharpe={metrics.get('sharpe')} "
          f"ann_excess={metrics.get('ann_excess')}% maxDD={metrics.get('max_drawdown')}% "
          f"winrate={metrics.get('monthly_winrate')}%")
    print(f"[bt4] US 4F full {full_metrics.get('first_month')}..{full_metrics.get('last_month')}: "
          f"periods={full_metrics.get('periods')} sharpe={full_metrics.get('sharpe')} "
          f"ann_excess={full_metrics.get('ann_excess')}%")
    print(f"[bt4] US 4F recent {recent_metrics.get('first_month')}..{recent_metrics.get('last_month')}: "
          f"periods={recent_metrics.get('periods')} sharpe={recent_metrics.get('sharpe')} "
          f"ann_excess={recent_metrics.get('ann_excess')}% maxDD={recent_metrics.get('max_drawdown')}% "
          f"winrate={recent_metrics.get('monthly_winrate')}%")
    return block


def run_variants():
    """Standalone verification: variants (a)/(b)/2f on the already-generated
    factor grid, same output shape as the prototype's results.json."""
    fac_data = json.loads(FACTORS_PATH.read_text())
    by_signal = {m["signal"]: m for m in fac_data["months"]}
    close = pd.read_parquet(PRICES_PATH)
    me = close.resample("ME").last().dropna(how="all")
    months = list(me.index)
    print(f"[bt4] month grid {months[0].strftime('%Y-%m')}..{months[-1].strftime('%Y-%m')} "
          f"({len(months)} month-ends)")
    risk_free = bt2._get_risk_free()
    print(f"[bt4] risk-free (^IRX, fallback 0.04): {risk_free}")

    weights_regime = lambda m: m["regime"]["weights"]  # noqa: E731
    weights_equal = lambda m: {f: 0.25 for f in FACTOR_KEYS}  # noqa: E731
    weights_2f = lambda m: {"momentum": 0.6, "low_vol": 0.4}  # noqa: E731

    rec_a, ic = run_selection(by_signal, close, weights_regime, TOP_PCT,
                              collect_ic=True)
    rec_b, _ = run_selection(by_signal, close, weights_equal, TOP_PCT)
    rec_2f, _ = run_selection(by_signal, close, weights_2f, TOP_PCT)

    def metrics_for(recs):
        prim = [r for r in recs if r["return_month"] >= PRIMARY_START]
        rec = [r for r in recs if r["return_month"] >= RECENT_START]
        return {
            "primary": _metrics(prim, risk_free),
            "recent": _metrics(rec, risk_free),
            "full": _metrics(recs, risk_free),
        }

    out = {
        "risk_free": risk_free,
        "windows": {
            "primary_2020-01_to_latest": {
                "variant_a_regime_4f": metrics_for(rec_a)["primary"],
                "variant_b_equal_4f": metrics_for(rec_b)["primary"],
                "variant_2f_replication": metrics_for(rec_2f)["primary"],
            },
            "recent_2025-01_to_latest": {
                "variant_a_regime_4f": metrics_for(rec_a)["recent"],
                "variant_b_equal_4f": metrics_for(rec_b)["recent"],
                "variant_2f_replication": metrics_for(rec_2f)["recent"],
            },
            "full": {
                "variant_a_regime_4f": metrics_for(rec_a)["full"],
                "variant_b_equal_4f": metrics_for(rec_b)["full"],
                "variant_2f_replication": metrics_for(rec_2f)["full"],
            },
        },
        "regime_history": [
            {"signal": r["signal"], "return_month": r["return_month"],
             "regime": r["regime"], "growth_proxy": r["growth_proxy"],
             "inflation_proxy": r["inflation_proxy"],
             "weights": r["weights"]} for r in rec_a],
        "ic": _ic_out(ic),
        "avg_picks": {
            k: round(float(np.mean([len(r["picks"]) for r in recs])), 1)
            if recs else None
            for k, recs in (("a", rec_a), ("b", rec_b), ("2f", rec_2f))},
        "avg_full_vq_in_picks_a": (
            round(float(np.mean([r["n_full_vq_picks"] for r in rec_a])), 1)
            if rec_a else None),
        "n_return_months": len(rec_a),
    }

    print("[bt4] running fresh 2-factor backtest via backtest.run_backtest('us', ...)")
    fresh2 = bt2.run_backtest("us", US_TICKERS, "SPY")
    out["fresh_2factor_run"] = {
        "metrics": fresh2.get("metrics", {}),
        "avg_holdings": fresh2.get("avg_holdings"),
        "ic": fresh2.get("ic", {}),
        "robustness": fresh2.get("robustness", {}),
        "nav_first": fresh2.get("nav", [{}])[0] if fresh2.get("nav") else None,
        "nav_last": fresh2.get("nav", [{}])[-1] if fresh2.get("nav") else None,
        "note": fresh2.get("note"),
    }

    RESULTS_PATH.write_text(json.dumps(out, indent=1))
    print(f"[bt4] wrote {RESULTS_PATH}")
    for win, variants in out["windows"].items():
        print(f"--- {win} ---")
        for name, m in variants.items():
            print(f"  {name}: periods={m.get('periods')} "
                  f"range={m.get('first_month')}..{m.get('last_month')} "
                  f"ann={m.get('ann_return')}% ann_excess={m.get('ann_excess')}% "
                  f"sharpe={m.get('sharpe')} maxDD={m.get('max_drawdown')}% "
                  f"winrate={m.get('monthly_winrate')}%")
    print("--- fresh 2-factor run (backtest.py) ---")
    print(f"  metrics={out['fresh_2factor_run']['metrics']}")
    return out


if __name__ == "__main__":
    run_variants()
