# -*- coding: utf-8 -*-
"""
factors.py — point-in-time monthly Value/Quality factors for the US universe.

Reads data/facts_parsed.json (fetch_edgar.py output) + yfinance prices and
builds, for every month-end signal date, per-ticker PIT factor values.

Point-in-time rules
-------------------
* A fact is usable at a signal date only if its "filed" date <= signal date.
  10-Q/10-K filings repeat prior-year figures as comparatives, so the
  latest-filed value for a period at the signal date is used (never the
  latest filing overall).
* STALENESS GUARD: a series whose latest known period end is more than
  MAX_STALE_DAYS (184, ~6 months) before the signal date is treated as
  missing, not used. Quarterly filers report every ~3 months, so a
  6-month-old latest quarter means filings stopped (a tag switch the
  extractor missed, a filer that stopped reporting the line, or a gap in
  companyfacts). Without this guard, TTM built from 2018 quarters and
  2010 share counts silently entered the factors in the first run.
  Balance-sheet stocks use the same guard on their latest period end.
* Flow items (revenues / operating income / net income) are quarterly:
    1. frame-tagged 10-Q values (frame "CY2025Q1" etc.) are quarter-only;
    2. else YTD difference: quarter = YTD(end) - YTD(prev quarter end)
       (frame=None 10-Q entries carry the cumulative YTD value);
    3. fiscal Q4 (only in the 10-K): quarter = FY value - sum of the
       fiscal year's Q1..Q3 quarter values.
  TTM = sum of the 4 most recent known quarters at the signal date.
* Balance-sheet items (assets / equity / debt / cash / shares) are stocks:
  latest period end with filed <= signal date. Debt = LongTermDebt +
  DebtCurrent at the same period end (each component's latest filed value
  for that end); if neither exists, Debt (total) alone; banks report no
  OperatingIncomeLoss and Goldman reports no debt tags at all -> null.
* Shares: EDGAR period-end shares where available and fresh; META and
  CRWV report no period-end shares tag in companyfacts, and MA, V and
  NKE have no EDGAR shares after 2010/2010/2015, so yfinance
  sharesOutstanding (latest, NOT point-in-time) is used as a flagged
  fallback whenever EDGAR shares are missing or stale at that signal.
  Using today's share count for 2024-2026 signals is a small error
  (a few percent of buybacks) versus the 2010 counts (40%+ error).

Factor definitions (raw values, before z-scoring)
--------------------------------------------------
  Value:   PE = price / TTM EPS (TTM EPS = TTM net income / shares);
           PB = price / book per share (equity / shares);
           EV/EBIT = (market cap + debt - cash) / TTM operating income.
           EV/EBIT is an APPROXIMATION: true EBITDA is not in companyfacts,
           so TTM operating income stands in for EBIT.
  Quality: ROE = TTM net income / equity; ROA = TTM net income / assets;
           operating margin = TTM operating income / TTM revenues.
  Momentum / Low Vol: replicated exactly from qfd-c-batch/backtest.py
           _factor_at (12m - 0.3*1m momentum; -60d annualised vol).
  A raw value is null when an input is missing, or when the denominator is
  <= 0 (negative TTM earnings / equity make PE/PB meaningless).

Z-scoring (same as backtest.py _zscore): cross-sectional within the US
universe that month, raw z clipped to [-3, 3]. The dashboard's 0-10
scaling is NOT used for the backtest. A factor score is the mean of its
available component z-scores (needs >= 1 component); the composite is the
weight-renormalised mean over available factors.

Regime (proxy-only, replicated EXACTLY from
scripts/fetch_data.py classify_regime):
  growth    = SPY 3m momentum - TLT 3m momentum
  inflation = mean of GLD 3m momentum and USO 3m momentum (each series
              dropna'd first; if only one has data, use that one alone)
  3m momentum = last close / close 63 trading days earlier - 1
              (needs >= 65 rows of history ending at the signal date)
  quadrant: (+,+) expansion; (+,-) recovery; (-,+) stagflation;
            (-,-) recession. (>= 0 counts as positive, as in the source.)
  Weights: REGIME_WEIGHTS from fetch_data.py.
  NOTE: proxy-only weights. The dashboard blends the proxy with a 14-bank
  consensus when they disagree, but the bank consensus has no monthly
  history, so no blend is possible in a backtest. Documented in README.
"""

import json
import math
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
FACTS_PATH = DATA / "facts_parsed.json"
PRICES_PATH = DATA / "prices.parquet"
YF_SHARES_PATH = DATA / "yf_shares.json"
FACTORS_OUT = DATA / "factors_monthly.json"

US_TICKERS = [
    "JPM", "GS", "V", "BAC", "WFC", "C", "SCHW", "MS", "BLK", "SPGI",
    "CVX", "XOM", "COP", "SLB", "VLO", "EOG",
    "WMT", "AMZN", "HD", "MCD", "NKE", "SBUX", "DIS", "COST",
    "UNH", "PFE", "ABBV", "LLY", "TMO", "AMGN",
    "NVDA", "GOOGL", "META", "CRM", "AVGO", "AMD",
    "CAT", "BA", "HON", "UNP", "GE", "T", "VZ", "NEE", "SO", "CEG",
    "LIN", "SHW", "PLD", "AMT",
    "AAPL", "MSFT", "TSLA", "NFLX", "MA", "LRCX", "AMAT", "MU", "CRWV",
]
REGIME_TICKERS = ["SPY", "TLT", "GLD", "USO"]
TRADING_DAYS = 252

# A series whose latest known period end is older than this before the
# signal date is treated as missing (see the staleness guard above).
MAX_STALE_DAYS = 184


def _is_stale(end_str, signal_str):
    try:
        return (date.fromisoformat(signal_str)
                - date.fromisoformat(end_str)).days > MAX_STALE_DAYS
    except ValueError:
        return True

REGIME_WEIGHTS = {
    "recovery":    {"value": 0.20, "quality": 0.20, "momentum": 0.40, "low_vol": 0.20},
    "expansion":   {"value": 0.35, "quality": 0.20, "momentum": 0.30, "low_vol": 0.15},
    "stagflation": {"value": 0.30, "quality": 0.40, "momentum": 0.05, "low_vol": 0.25},
    "recession":   {"value": 0.25, "quality": 0.35, "momentum": 0.05, "low_vol": 0.35},
}

FRAME_Q = re.compile(r"^CY(\d{4})Q([1-4])$")
FRAME_Y = re.compile(r"^CY(\d{4})$")


# ---------------------------------------------------------------------------
# PIT quarterly series
# ---------------------------------------------------------------------------
class PitSeries:
    """One flow field (revenues / operating income / net income) for one ticker.

    Stores raw entries; quarter_value(end, signal) applies the PIT rule and
    the frame -> YTD-diff -> FY-derived priority. ttm(signal) sums the 4
    most recent known quarters — EXCEPT for series carrying TTM-anchor
    rows (see fetch_edgar.py TTM_QUIRK, e.g. AMZN net_income): for those
    the contemporaneous frame=None 10-Q value IS the TTM, not a YTD
    cumulative, so ttm() returns the latest anchor value filed <= signal
    directly instead of deriving quarters from it. Anchor rows are kept
    out of the ytd bucket so the YTD-diff can never see them.
    """

    def __init__(self, rows):
        # rows: list of dicts with end/filed/val/form/fp/frame
        self.frame = {}   # end -> [(filed, val)] frame-tagged 10-Q quarters
        self.ytd = {}     # end -> [(filed, val)] frame=None 10-Q cumulative
        self.fy = {}      # end -> [(filed, val)] 10-K annual
        self.ttm_anchor = {}  # end -> [(filed, val)] TTM-carrying 10-Q rows
        self.fp = {}      # end -> fp (Q1/Q2/Q3/FY) from 10-Q/10-K entries
        for r in rows:
            end, filed, val = r["end"], r["filed"], r["val"]
            form, fp, frame = r.get("form"), r.get("fp"), r.get("frame")
            if fp:
                self.fp.setdefault(end, fp)
            if r.get("ttm_anchor"):
                self.ttm_anchor.setdefault(end, []).append((filed, val))
            elif form == "10-Q" and frame and FRAME_Q.match(frame):
                self.frame.setdefault(end, []).append((filed, val))
            elif form == "10-Q" and frame is None and fp in ("Q1", "Q2", "Q3"):
                self.ytd.setdefault(end, []).append((filed, val))
            elif form == "10-K" and fp == "FY":
                self.fy.setdefault(end, []).append((filed, val))
        for d in (self.frame, self.ytd, self.fy, self.ttm_anchor):
            for k in d:
                d[k].sort()
        self.ends = sorted(set(self.frame) | set(self.ytd) | set(self.fy)
                           | set(self.ttm_anchor))

    @staticmethod
    def _latest(entries, signal):
        """Latest filed <= signal, or None."""
        best = None
        for filed, val in entries:
            if filed <= signal:
                best = val
            else:
                break
        return best

    def _ytd_quarter(self, end, signal):
        """Quarter value via YTD difference; None if inputs unavailable."""
        ytd_end = self._latest(self.ytd.get(end, []), signal)
        if ytd_end is None:
            return None
        fp = self.fp.get(end)
        if fp == "Q1":
            return ytd_end
        # previous quarter end = latest 10-Q end before this one
        idx = self.ends.index(end) if end in self.ends else -1
        prev_ends = [e for e in self.ends[:idx] if e in self.ytd]
        if not prev_ends:
            return None
        ytd_prev = self._latest(self.ytd.get(prev_ends[-1], []), signal)
        if ytd_prev is None:
            return None
        return ytd_end - ytd_prev

    def quarter_value(self, end, signal):
        v = self._latest(self.frame.get(end, []), signal)
        if v is not None:
            return v, "frame"
        v = self._ytd_quarter(end, signal)
        if v is not None:
            return v, "ytd-diff"
        if end in self.fy:
            fy_val = self._latest(self.fy.get(end, []), signal)
            if fy_val is not None:
                idx = self.ends.index(end)
                prev3 = [e for e in self.ends[:idx] if e in self.frame or e in self.ytd][-3:]
                if len(prev3) == 3:
                    parts = [self.quarter_value(e, signal)[0] for e in prev3]
                    if all(p is not None for p in parts):
                        return fy_val - sum(parts), "fy-derived"
        return None, None

    def ttm(self, signal):
        """(ttm value, list of (end, value, method)) for the 4 latest known quarters.

        Returns None when fewer than 4 quarters are known, or when the most
        recent known quarter ended more than MAX_STALE_DAYS before the
        signal (staleness guard: a TTM built from years-old quarters is
        not a current fundamental).

        TTM-anchor series (e.g. AMZN net_income): the TTM is the latest
        anchor value filed <= signal — the anchor row IS the trailing
        twelve months, so no quarter derivation is needed or valid.
        """
        if self.ttm_anchor:
            best_end, best_val = None, None
            for end in reversed(sorted(self.ttm_anchor)):
                v = self._latest(self.ttm_anchor[end], signal)
                if v is not None:
                    best_end, best_val = end, v
                    break
            if best_val is None:
                return None, []
            if _is_stale(best_end, signal):
                return None, [(best_end, best_val, "ttm-anchor-stale")]
            return best_val, [(best_end, best_val, "ttm-anchor")]
        known = []
        for end in reversed(self.ends):
            v, method = self.quarter_value(end, signal)
            if v is not None:
                known.append((end, v, method))
            if len(known) == 4:
                break
        if len(known) < 4:
            return None, known
        if _is_stale(known[0][0], signal):
            return None, known
        return sum(v for _, v, _ in known), known


class PitStock:
    """One balance-sheet field for one ticker: latest period end, PIT-gated."""

    def __init__(self, rows):
        self.by_end = {}
        for r in rows:
            self.by_end.setdefault(r["end"], []).append((r["filed"], r["val"]))
        for k in self.by_end:
            self.by_end[k].sort()
        self.ends = sorted(self.by_end)

    def value(self, signal):
        """(value, end) for the latest period end with filed <= signal.

        Returns (None, None) when the latest known end is more than
        MAX_STALE_DAYS before the signal (staleness guard).
        """
        for end in reversed(self.ends):
            v = PitSeries._latest(self.by_end[end], signal)
            if v is not None:
                if _is_stale(end, signal):
                    return None, None
                return v, end
        return None, None


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def load_prices():
    if PRICES_PATH.exists():
        close = pd.read_parquet(PRICES_PATH)
        print(f"[prices] cached {PRICES_PATH} {close.shape}")
        return close
    tickers = US_TICKERS + REGIME_TICKERS
    # Price history must extend past today: the end date is dynamic (the
    # prototype hard-coded end="2026-12-01", which would cap the grid).
    # Start 2018-01-01 (H batch): the Dec 2019 signal then has 24 months
    # of price history, so the 252-trading-day momentum branch is used
    # properly from the first extended signal onward.
    end = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"[prices] downloading {len(tickers)} tickers 2018-01-01..{end} (yfinance)")
    data = yf.download(tickers, start="2018-01-01", end=end,
                       interval="1d", progress=False, group_by="ticker",
                       auto_adjust=True)
    try:
        close = data.xs("Close", axis=1, level=1)
    except Exception:
        close = data["Close"] if "Close" in data.columns else data
    close = close.dropna(how="all")
    close.to_parquet(PRICES_PATH)
    print(f"[prices] saved {PRICES_PATH} {close.shape}")
    return close


def load_yf_shares(tickers):
    """Latest yfinance sharesOutstanding for the given tickers only.

    NOT point-in-time — flagged wherever it is used. The caller passes the
    fallback set (tickers whose EDGAR shares can go stale at some signal);
    the prototype fetched all 59 tickers' .info on every run, which is
    slow and flaky. fast_info first, .info as fallback. Cached in
    data/yf_shares.json; tickers already cached are not re-fetched.
    """
    out = {}
    if YF_SHARES_PATH.exists():
        try:
            out = json.loads(YF_SHARES_PATH.read_text())
        except Exception:
            out = {}
    for t in tickers:
        if out.get(t):
            continue
        v = None
        try:
            fi = yf.Ticker(t).fast_info or {}
            v = fi.get("sharesOutstanding")
        except Exception:
            v = None
        if not v:
            try:
                info = yf.Ticker(t).info or {}
                v = info.get("sharesOutstanding")
            except Exception as e:  # noqa: BLE001
                print(f"[warn] yf shares failed {t}: {e}")
                v = None
        out[t] = float(v) if v else None
    YF_SHARES_PATH.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# Momentum / low-vol — replicated exactly from qfd-c-batch/backtest.py
# ---------------------------------------------------------------------------
def factor_at(hist: pd.Series) -> dict:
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


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu, sd = s.mean(), s.std()
    if sd is None or math.isnan(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / sd).clip(-3, 3)


# ---------------------------------------------------------------------------
# Regime — replicated exactly from qfd-d-push/scripts/fetch_data.py
# ---------------------------------------------------------------------------
def _mom_3m(series):
    if series is None:
        return None
    s = series.dropna()
    if len(s) < 65:
        return None
    older, newer = s.iloc[-64], s.iloc[-1]
    if older == 0 or pd.isna(older) or pd.isna(newer):
        return None
    return float(newer / older - 1)


def classify_regime_at(close_daily: pd.DataFrame, signal: pd.Timestamp):
    """Proxy regime at a signal date, using only closes <= signal."""
    def _close(t):
        s = close_daily[t].loc[:signal].dropna()
        return s if not s.empty else None
    spy, tlt, gld, uso = _close("SPY"), _close("TLT"), _close("GLD"), _close("USO")
    spy_mom = _mom_3m(spy)
    tlt_mom = _mom_3m(tlt)
    gld_mom = _mom_3m(gld)
    uso_mom = _mom_3m(uso)
    growth = round(spy_mom - tlt_mom, 4) if spy_mom is not None and tlt_mom is not None else None
    moms = [m for m in (gld_mom, uso_mom) if m is not None]
    infl = round(sum(moms) / len(moms), 4) if moms else None
    if growth is None or infl is None:
        return {"quadrant": "expansion", "weights": dict(REGIME_WEIGHTS["expansion"]),
                "growth_proxy": growth, "inflation_proxy": infl, "source": "fallback"}
    if growth >= 0 and infl >= 0:
        q = "expansion"
    elif growth >= 0:
        q = "recovery"
    elif infl >= 0:
        q = "stagflation"
    else:
        q = "recession"
    return {"quadrant": q, "weights": dict(REGIME_WEIGHTS[q]),
            "growth_proxy": growth, "inflation_proxy": infl, "source": "auto"}


# ---------------------------------------------------------------------------
# Monthly factor build
# ---------------------------------------------------------------------------
def build_factors():
    parsed = json.loads(FACTS_PATH.read_text())
    close = load_prices()

    me = close.resample("ME").last().dropna(how="all")
    months = list(me.index)
    print(f"[factors] month grid: {months[0].strftime('%Y-%m')}..{months[-1].strftime('%Y-%m')} "
          f"({len(months)} month-ends)")

    # Tickers whose EDGAR shares are missing at ANY signal in the grid
    # need the yfinance fallback at those signals. Two ways that happens:
    # the series starts after the grid does (SCHW: no usable shares row
    # at the early-2023 signals, though the series is fresh at the latest
    # signal), or the latest end went stale (C/NEE/SO/PLD 2026 gaps;
    # MA/V/NKE 2010/2015 ends; META/CRWV no tag at all). Evaluate the
    # same PitStock.value() the month loop uses, for every signal — cheap
    # and exactly correct (a latest-signal-only staleness check misses
    # the early-grid case).
    fb_tickers = []
    for t in US_TICKERS:
        sh = PitStock(parsed.get(t, {}).get("fields", {}).get("shares", []))
        if any(sh.value(sig.strftime("%Y-%m-%d"))[0] is None for sig in months):
            fb_tickers.append(t)
    print(f"[factors] yfinance shares fallback tickers: {fb_tickers}")
    yf_shares = load_yf_shares(fb_tickers)

    # PIT series per ticker
    series = {}
    for t in US_TICKERS:
        f = parsed.get(t, {}).get("fields", {})
        series[t] = {
            "revenues": PitSeries(f.get("revenues", [])),
            "operating_income": PitSeries(f.get("operating_income", [])),
            "net_income": PitSeries(f.get("net_income", [])),
            "assets": PitStock(f.get("assets", [])),
            "equity": PitStock(f.get("equity", [])),
            "debt_lt": PitStock(f.get("debt_lt", [])),
            "debt_current": PitStock(f.get("debt_current", [])),
            "debt_total": PitStock(f.get("debt_total", [])),
            "cash": PitStock(f.get("cash", [])),
            "shares": PitStock(f.get("shares", [])),
        }

    out_months = []
    coverage = {t: {"signals": 0, "value": 0, "quality": 0, "both": 0} for t in US_TICKERS}
    for sig in months:
        sig_str = sig.strftime("%Y-%m-%d")
        raw = {}
        for t in US_TICKERS:
            if t not in close.columns:
                continue
            price = me.loc[sig, t] if t in me.columns else None
            if price is None or (isinstance(price, float) and math.isnan(price)):
                continue
            price = float(price)
            s = series[t]
            ttm_rev, _ = s["revenues"].ttm(sig_str)
            ttm_oi, _ = s["operating_income"].ttm(sig_str)
            ttm_ni, _ = s["net_income"].ttm(sig_str)
            equity, _ = s["equity"].value(sig_str)
            assets, _ = s["assets"].value(sig_str)
            cash, _ = s["cash"].value(sig_str)
            shares, shares_end = s["shares"].value(sig_str)
            shares_src = "edgar"
            if shares is None or (shares_end is not None
                                  and _is_stale(shares_end, sig_str)):
                # Missing or stale EDGAR shares (META, CRWV have no tag;
                # MA, V, NKE stop in 2010/2010/2015): fall back to latest
                # yfinance sharesOutstanding, flagged as non-PIT.
                shares = yf_shares.get(t)
                shares_src = "yfinance-latest" if shares else None
            # Debt: candidate A = LongTermDebt + DebtCurrent at the most
            # recent common period end; candidate B = Debt total. The
            # candidate with the most recent period end wins (tie -> A).
            # This matters for Goldman Sachs: its LongTermDebtNoncurrent
            # series ends in 2019, while DebtLongtermAndShorttermCombined
            # Amount is current — a stale LT value must not win.
            debt = None
            lt, lt_end = s["debt_lt"].value(sig_str)
            cur, cur_end = s["debt_current"].value(sig_str)
            tot, tot_end = s["debt_total"].value(sig_str)
            cand_a = None
            if lt is not None or cur is not None:
                end = max([e for e in (lt_end, cur_end) if e])
                lt_at = PitSeries._latest(s["debt_lt"].by_end.get(end, []), sig_str)
                cur_at = PitSeries._latest(s["debt_current"].by_end.get(end, []), sig_str)
                parts = [v for v in (lt_at, cur_at) if v is not None]
                if parts:
                    cand_a = (sum(parts), end)
            cand_b = (tot, tot_end) if tot is not None else None
            cands = [c for c in (cand_a, cand_b) if c]
            if cands:
                cands.sort(key=lambda c: (c[1], 1 if c is cand_a else 0))
                debt = cands[-1][0]

            rec = {"price": price, "shares_src": shares_src}
            # --- Value ---
            eps_ttm = (ttm_ni / shares) if (ttm_ni is not None and shares) else None
            if eps_ttm is not None and eps_ttm > 0:
                rec["pe"] = price / eps_ttm
            bps = (equity / shares) if (equity is not None and shares) else None
            if bps is not None and bps > 0:
                pb = price / bps
                # L batch: same PB range guard as the live scorer
                # (fetch_data.PB_MIN/PB_MAX). Negative equity already
                # yields no PB here; this drops tiny-positive-equity
                # names whose PB explodes past 50 (or under 0.1).
                if 0.1 <= pb <= 50.0:
                    rec["pb"] = pb
            if (ttm_oi is not None and ttm_oi > 0 and debt is not None
                    and cash is not None and shares):
                mcap = price * shares
                ev_ebit = (mcap + debt - cash) / ttm_oi
                # L batch parity with live EV/EBITDA <= 0 drop (net cash
                # exceeding market cap would otherwise z-score cheapest).
                if ev_ebit > 0:
                    rec["ev_ebit"] = ev_ebit
            # --- Quality ---
            if ttm_ni is not None and equity and equity > 0:
                rec["roe"] = ttm_ni / equity
            if ttm_ni is not None and assets and assets > 0:
                rec["roa"] = ttm_ni / assets
            if ttm_oi is not None and ttm_rev:
                rec["op_margin"] = ttm_oi / ttm_rev
            # --- Momentum / Low Vol (backtest.py _factor_at) ---
            fac = factor_at(close[t].loc[:sig])
            rec["momentum"] = fac["momentum"]
            rec["low_vol"] = fac["low_vol"]
            raw[t] = rec

        # Cross-sectional z-scores (raw, clipped [-3,3], as in backtest.py).
        df = pd.DataFrame(raw).T
        z = {}
        for comp, invert in [("pe", True), ("pb", True), ("ev_ebit", True),
                             ("roe", False), ("roa", False), ("op_margin", False),
                             ("momentum", False), ("low_vol", False)]:
            if comp in df.columns:
                zz = zscore(df[comp])
                z[comp] = (-zz if invert else zz)
        scores = {}
        for t in df.index:
            def _mean(keys):
                vals = [z[k][t] for k in keys if k in z and pd.notna(z[k].get(t))]
                return float(np.mean(vals)) if vals else None
            value = _mean(["pe", "pb", "ev_ebit"])
            quality = _mean(["roe", "roa", "op_margin"])
            mom = z["momentum"].get(t) if "momentum" in z else None
            lv = z["low_vol"].get(t) if "low_vol" in z else None
            mom = None if mom is None or (isinstance(mom, float) and math.isnan(mom)) else float(mom)
            lv = None if lv is None or (isinstance(lv, float) and math.isnan(lv)) else float(lv)
            scores[t] = {"value": value, "quality": quality,
                         "momentum": mom, "low_vol": lv}
            cov = coverage[t]
            cov["signals"] += 1
            if value is not None:
                cov["value"] += 1
            if quality is not None:
                cov["quality"] += 1
            if value is not None and quality is not None:
                cov["both"] += 1

        regime = classify_regime_at(close, sig)
        out_months.append({
            "signal": sig.strftime("%Y-%m-%d"),
            "regime": regime,
            "raw": {t: {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else v)
                        for k, v in rec.items()} for t, rec in raw.items()},
            "scores": scores,
        })

    result = {"months": out_months, "coverage": coverage,
              "tickers": US_TICKERS,
              "note": ("Raw z-scores clipped [-3,3] (backtest.py _zscore); "
                       "dashboard 0-10 scaling NOT used. Debt = LongTermDebt + "
                       "DebtCurrent at the same period end, else Debt total. "
                       "EV/EBIT uses TTM operating income as EBIT proxy "
                       "(EBITDA unavailable in companyfacts). A series whose "
                       "latest period end is >184 days before the signal is "
                       "treated as missing (staleness guard). Shares fallback "
                       "is yfinance latest sharesOutstanding, not "
                       "point-in-time, whenever EDGAR shares are missing or "
                       "stale (META, CRWV, MA, V, NKE).")}
    FACTORS_OUT.write_text(json.dumps(result, indent=1))
    print(f"[factors] wrote {FACTORS_OUT}")

    # Coverage summary over the backtest window (signals Dec 2024..Oct 2026
    # are indices 13..len-2 of the grid; print full-grid coverage here).
    n_sig = len(out_months)
    full = [t for t, c in coverage.items() if c["both"] == n_sig]
    none_vq = [t for t, c in coverage.items() if c["both"] == 0]
    partial = [t for t, c in coverage.items() if 0 < c["both"] < n_sig]
    print(f"[coverage] signals={n_sig} full V+Q all months: {len(full)}")
    print(f"[coverage] partial: {len(partial)} -> "
          f"{ {t: coverage[t]['both'] for t in partial} }")
    print(f"[coverage] no V+Q in any month: {none_vq}")
    return result


if __name__ == "__main__":
    build_factors()
