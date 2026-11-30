# -*- coding: utf-8 -*-
"""
Multi-Factor Quant Dashboard — data loader, sector-neutral scoring & rotation.

Data source:
  - Primary: Yahoo Finance via yfinance (price, PE, PB, dividend yield, momentum, volatility)
  - Fallback: if a ticker fails, it is skipped with a logged reason; missing fields stay null.
    No numbers are fabricated.

Markets: US equities, Canada TSX, Europe (EUR/GBP/CHF/NO/AS), Gold ETFs & miners.

Scoring model:
  - Factor raw: Value (PE/PB/EV-EBITDA/yield), Quality (ROE/ROA/margin), Momentum, Low Vol.
  - Sector-neutral: each factor is standardized WITHIN its sector first (group n<3 falls back
    to the market cross-section), so a sector's overall valuation/growth level does not drag
    every member up or down.
  - Industry-specific weights: each sector applies its own factor weight profile.
  - Rotation: sector-level aggregated momentum/value/quality/low-vol with Lead/Improving/
    Lagging/Weakening signals.
  - Validation: cross-sectional factor correlation + coverage (lightweight, single snapshot).
  - Regime: auto-classified from market proxies (SPY-TLT growth, GLD+USO inflation);
    manual override via REGIME_OVERRIDE, fallback to the manual "Late Expansion" label.
  - Events: live Yahoo news for benchmarks + top-5 names per market, plus the static
    macro calendar. No sentiment/impact is inferred — news items carry no impact field.
  - Integrity: top-level data_version (sha256 of the canonical result JSON, first 12 hex)
    and as_of (last SPY trading day).
  - Spot-check: finvizfinance P/B and P/E vs yfinance for 5 tickers (never fails the run).
  - Gold guidance table by regime; sector rows carry raw-input medians; each stock
    record carries its currency.
  - Reddit hot stocks (ApeWisdom mentions, top 10): display only, never a factor input.
  - Hot-money flows (estimated): daily shares-outstanding snapshots per region ETF
    (Yahoo serves no ETF shares history — get_shares_full returns None for ETFs),
    accumulated inside market_data.json; flow = share change x average close.
    Estimated proxy only, display only, never a factor input.

This script is for quantitative research only; it does not constitute investment advice.
"""

import hashlib
import json
import time
import urllib.request
import warnings
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import backtest

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Universe (yfinance tickers) — validated against live Yahoo history before inclusion.
# 171 rows (170 unique: WPM.TO is duplicated in ca and gold — known, left as is).
# PAAS removed from gold (silver, not gold) and SVM.TO removed from ca.
# C batch: US 50 -> 59 (AAPL, MSFT, TSLA, NFLX, MA, LRCX, AMAT, MU, CRWV).
# ---------------------------------------------------------------------------
UNIVERSE = {
    "us": [
        {"ticker": "JPM",  "name": "JPMorgan Chase"},
        {"ticker": "GS",   "name": "Goldman Sachs"},
        {"ticker": "V",    "name": "Visa Inc."},
        {"ticker": "BAC",  "name": "Bank of America"},
        {"ticker": "WFC",  "name": "Wells Fargo"},
        {"ticker": "C",    "name": "Citigroup"},
        {"ticker": "SCHW", "name": "Charles Schwab"},
        {"ticker": "MS",   "name": "Morgan Stanley"},
        {"ticker": "BLK",  "name": "BlackRock"},
        {"ticker": "SPGI", "name": "S&P Global"},
        {"ticker": "CVX",  "name": "Chevron Corp."},
        {"ticker": "XOM",  "name": "Exxon Mobil"},
        {"ticker": "COP",  "name": "ConocoPhillips"},
        {"ticker": "SLB",  "name": "SLB"},
        {"ticker": "VLO",  "name": "Valero Energy"},
        {"ticker": "EOG",  "name": "EOG Resources"},
        {"ticker": "WMT",  "name": "Walmart"},
        {"ticker": "AMZN", "name": "Amazon.com"},
        {"ticker": "HD",   "name": "Home Depot"},
        {"ticker": "MCD",  "name": "McDonald's"},
        {"ticker": "NKE",  "name": "Nike"},
        {"ticker": "SBUX", "name": "Starbucks"},
        {"ticker": "DIS",  "name": "Walt Disney"},
        {"ticker": "COST", "name": "Costco"},
        {"ticker": "UNH",   "name": "UnitedHealth Group"},
        {"ticker": "PFE",  "name": "Pfizer"},
        {"ticker": "ABBV", "name": "AbbVie"},
        {"ticker": "LLY",  "name": "Eli Lilly"},
        {"ticker": "TMO",  "name": "Thermo Fisher"},
        {"ticker": "AMGN", "name": "Amgen"},
        {"ticker": "NVDA", "name": "NVIDIA"},
        {"ticker": "GOOGL","name": "Alphabet (A)"},
        {"ticker": "META", "name": "Meta Platforms"},
        {"ticker": "CRM",  "name": "Salesforce"},
        {"ticker": "AVGO", "name": "Broadcom"},
        {"ticker": "AMD",  "name": "Advanced Micro Devices"},
        {"ticker": "CAT",  "name": "Caterpillar"},
        {"ticker": "BA",   "name": "Boeing"},
        {"ticker": "HON",  "name": "Honeywell"},
        {"ticker": "UNP",  "name": "Union Pacific"},
        {"ticker": "GE",   "name": "GE Aerospace"},
        {"ticker": "T",    "name": "AT&T"},
        {"ticker": "VZ",   "name": "Verizon"},
        {"ticker": "NEE",  "name": "NextEra Energy"},
        {"ticker": "SO",   "name": "Southern Co."},
        {"ticker": "CEG",  "name": "Constellation Energy"},
        {"ticker": "LIN",  "name": "Linde plc"},
        {"ticker": "SHW",  "name": "Sherwin-Williams"},
        {"ticker": "PLD",  "name": "Prologis"},
        {"ticker": "AMT",  "name": "American Tower"},
        # --- C batch expansion (2026-11-30): mega-cap growth + semis + CRWV ---
        {"ticker": "AAPL", "name": "Apple Inc."},
        {"ticker": "MSFT", "name": "Microsoft"},
        {"ticker": "TSLA", "name": "Tesla"},
        {"ticker": "NFLX", "name": "Netflix"},
        {"ticker": "MA",   "name": "Mastercard"},
        {"ticker": "LRCX", "name": "Lam Research"},
        {"ticker": "AMAT", "name": "Applied Materials"},
        {"ticker": "MU",   "name": "Micron Technology"},
        {"ticker": "CRWV", "name": "CoreWeave"},
    ],
    "ca": [
        {"ticker": "CM.TO",  "name": "CIBC"},
        {"ticker": "RY.TO",  "name": "Royal Bank of Canada"},
        {"ticker": "TD.TO",  "name": "TD Bank"},
        {"ticker": "BMO.TO", "name": "BMO Financial"},
        {"ticker": "BNS.TO", "name": "Scotiabank"},
        {"ticker": "NA.TO",  "name": "National Bank of Canada"},
        {"ticker": "MFC.TO", "name": "Manulife Financial"},
        {"ticker": "SLF.TO", "name": "Sun Life Financial"},
        {"ticker": "GWO.TO", "name": "Great-West Lifeco"},
        {"ticker": "IGM.TO", "name": "IGM Financial"},
        {"ticker": "CNQ.TO", "name": "Canadian Natural Resources"},
        {"ticker": "SU.TO",  "name": "Suncor Energy"},
        {"ticker": "IMO.TO", "name": "Imperial Oil"},
        {"ticker": "TOU.TO", "name": "Tourmaline Oil"},
        {"ticker": "ARX.TO", "name": "ARC Resources"},
        {"ticker": "CVE.TO", "name": "Cenovus Energy"},
        {"ticker": "PEY.TO", "name": "Peyto Exploration"},
        {"ticker": "VET.TO", "name": "Vermilion Energy"},
        {"ticker": "ENB.TO", "name": "Enbridge Inc."},
        {"ticker": "TRP.TO", "name": "TC Energy"},
        {"ticker": "NTR.TO", "name": "Nutrien Ltd."},
        {"ticker": "CNR.TO", "name": "Canadian National Railway"},
        {"ticker": "CP.TO",  "name": "CP Kansas City"},
        {"ticker": "WSP.TO", "name": "WSP Global"},
        {"ticker": "AC.TO",  "name": "Air Canada"},
        {"ticker": "WPM.TO", "name": "Wheaton Precious Metals"},
        {"ticker": "L.TO",   "name": "Loblaw Companies"},
        {"ticker": "MRU.TO", "name": "Metro Inc."},
        {"ticker": "QSR.TO", "name": "Restaurant Brands Intl"},
        {"ticker": "SHOP.TO","name": "Shopify"},
        {"ticker": "DOL.TO", "name": "Dollarama"},
        {"ticker": "FTS.TO", "name": "Fortis Inc."},
        {"ticker": "EMA.TO", "name": "Emera Inc."},
        {"ticker": "H.TO",    "name": "Hydro One"},
        {"ticker": "POW.TO", "name": "Power Corp. of Canada"},
        {"ticker": "BAM.TO", "name": "Brookfield Asset Mgmt"},
        {"ticker": "BIPC.TO","name": "Brookfield Infrastructure"},
        {"ticker": "GIL.TO", "name": "Gildan Activewear"},
        {"ticker": "ATZ.TO", "name": "Aritzia"},
        {"ticker": "BB.TO",  "name": "BlackBerry"},
        {"ticker": "DSG.TO", "name": "Descartes Systems"},
        {"ticker": "CSU.TO", "name": "Constellation Software"},
        {"ticker": "WCN.TO", "name": "Waste Connections"},
        {"ticker": "FM.TO",  "name": "First Quantum Minerals"},
        {"ticker": "LSPD.TO","name": "Lightspeed Commerce"},
        {"ticker": "BHC.TO", "name": "Bausch Health"},
        {"ticker": "TOY.TO", "name": "Spin Master Corp."},
        {"ticker": "FFH.TO", "name": "Fairfax Financial"},
        {"ticker": "RCH.TO", "name": "Richelieu Hardware"},
    ],
    "eu": [
        {"ticker": "DG.PA",   "name": "Vinci SA (Infrastructure)"},
        {"ticker": "FER.MC",  "name": "Ferrovial SE"},
        {"ticker": "AIR.PA",  "name": "Airbus SE"},
        {"ticker": "SU.PA",   "name": "Schneider Electric"},
        {"ticker": "ASML.AS", "name": "ASML Holding"},
        {"ticker": "SHEL.L",  "name": "Shell plc"},
        {"ticker": "TTE.PA",  "name": "TotalEnergies SE"},
        {"ticker": "NESN.SW", "name": "Nestlé SA"},
        {"ticker": "BP.L",     "name": "BP plc"},
        {"ticker": "EQNR.OL", "name": "Equinor ASA"},
        {"ticker": "REP.MC",  "name": "Repsol"},
        {"ticker": "ENGI.PA", "name": "Engie"},
        {"ticker": "EDP.LS",  "name": "EDP - Energias de Portugal"},
        {"ticker": "ENEL.MI", "name": "Enel SpA"},
        {"ticker": "RWE.DE",  "name": "RWE AG"},
        {"ticker": "HSBA.L",  "name": "HSBC Holdings"},
        {"ticker": "BARC.L",  "name": "Barclays"},
        {"ticker": "SAN.MC",  "name": "Banco Santander"},
        {"ticker": "BBVA.MC", "name": "Banco Bilbao Vizcaya"},
        {"ticker": "BNP.PA",  "name": "BNP Paribas"},
        {"ticker": "GLE.PA",  "name": "Société Générale"},
        {"ticker": "UBSG.SW", "name": "UBS Group"},
        {"ticker": "DBK.DE",  "name": "Deutsche Bank"},
        {"ticker": "INGA.AS", "name": "ING Groep"},
        {"ticker": "OR.PA",   "name": "L'Oréal"},
        {"ticker": "ULVR.L",  "name": "Unilever"},
        {"ticker": "RMS.PA",  "name": "Hermès International"},
        {"ticker": "MC.PA",   "name": "LVMH Moët Hennessy"},
        {"ticker": "SREN.SW", "name": "Swiss Re"},
        {"ticker": "NOVN.SW", "name": "Novartis AG"},
        {"ticker": "ZURN.SW", "name": "Zürich Insurance"},
        {"ticker": "SAF.PA",  "name": "Safran"},
        {"ticker": "VOW3.DE", "name": "Volkswagen"},
        {"ticker": "BMW.DE",  "name": "BMW AG"},
        {"ticker": "SIE.DE",  "name": "Siemens AG"},
        {"ticker": "ABBN.SW", "name": "ABB Ltd"},
        {"ticker": "ASM.AS",  "name": "ASM International"},
        {"ticker": "IFX.DE",  "name": "Infineon Technologies"},
        {"ticker": "ADS.DE",  "name": "Adyen NV"},
        {"ticker": "SAP.DE",  "name": "SAP SE"},
        {"ticker": "AZN.L",   "name": "AstraZeneca"},
        {"ticker": "GSK.L",   "name": "GSK plc"},
        {"ticker": "VOD.L",   "name": "Vodafone Group"},
        {"ticker": "TEF.MC",  "name": "Telefónica"},
        {"ticker": "DTE.DE",  "name": "Deutsche Telekom"},
        {"ticker": "KPN.AS",  "name": "Koninklijke KPN"},
        {"ticker": "BAS.DE",  "name": "BASF SE"},
        {"ticker": "RIO.L",   "name": "Rio Tinto"},
        {"ticker": "ACS.MC",  "name": "ACS Group"},
        {"ticker": "AENA.MC", "name": "AENA (Airports)"},
    ],
    "gold": [
        {"ticker": "GLD",   "name": "SPDR Gold Shares ETF"},
        {"ticker": "IAU",   "name": "iShares Gold Trust ETF"},
        {"ticker": "GOLD",  "name": "Barrick Gold Corp."},
        {"ticker": "AEM.TO","name": "Agnico Eagle Mines"},
        {"ticker": "FNV",   "name": "Franco-Nevada Corp."},
        {"ticker": "GDX",   "name": "VanEck Gold Miners ETF"},
        {"ticker": "GDXJ",  "name": "VanEck Junior Gold Miners ETF"},
        {"ticker": "NEM",    "name": "Newmont Corp."},
        {"ticker": "AU",     "name": "AngloGold Ashanti"},
        {"ticker": "WPM.TO","name": "Wheaton Precious Metals"},
        {"ticker": "GLDM",  "name": "SPDR Gold MiniShares"},
        {"ticker": "KGC",   "name": "Kinross Gold"},
        {"ticker": "HMY",    "name": "Harmony Gold Mining"},
    ],
}

# Macro regime factor weights (cross-market fallback / reference).
REGIME_WEIGHTS = {
    "recovery":   {"value": 0.20, "quality": 0.20, "momentum": 0.40, "low_vol": 0.20},
    "expansion":  {"value": 0.35, "quality": 0.20, "momentum": 0.30, "low_vol": 0.15},
    "stagflation":{"value": 0.30, "quality": 0.40, "momentum": 0.05, "low_vol": 0.25},
    "recession":  {"value": 0.25, "quality": 0.35, "momentum": 0.05, "low_vol": 0.35},
}
CURRENT_REGIME = "Late Expansion / Defensive Tilt"
ACTIVE_WEIGHTS = REGIME_WEIGHTS["expansion"]

# Auto regime classifier: "auto" classifies from market proxies each run.
# Set REGIME_OVERRIDE to a quadrant key ("expansion" / "recovery" /
# "stagflation" / "recession") to force that regime instead (source =
# "manual override"). Leave it None for automatic classification.
REGIME_MODE = "auto"
REGIME_OVERRIDE = None
REGIME_DISPLAY = {
    "expansion": "Expansion",
    "recovery": "Recovery",
    "stagflation": "Stagflation",
    "recession": "Recession",
}

# Gold allocation guidance by macro regime (research starting point only).
GOLD_GUIDANCE = {
    "recovery":   {"etf": "3–5%",  "miners": "2–3%"},
    "expansion":  {"etf": "2–4%",  "miners": "1–3%"},
    "stagflation":{"etf": "8–12%", "miners": "3–5%"},
    "recession":  {"etf": "8–12%", "miners": "2–4%"},
}
GOLD_GUIDANCE_NOTE = "Guidance by macro regime; research reference only, not investment advice."

# Sector normalization: Yahoo sector -> broad sector bucket.
SECTOR_MAP = {
    "Financial Services": "Financials",
    "Technology": "Technology",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Healthcare": "Healthcare",
    "Industrials": "Industrials",
    "Consumer Cyclical": "Consumer",
    "Consumer Defensive": "Consumer",
    "Consumer Durables": "Consumer",
    "Basic Materials": "Materials",
    "Communication Services": "Communication",
    "Real Estate": "Real Estate",
}

# Miners / precious-metal names Yahoo sometimes mis-files under Financial Services;
# force them into Materials so sector-neutral scoring groups them correctly.
# (PAAS and SVM.TO removed with the universe cleanup; WPM.TO stays.)
MINER_TICKERS = {
    "GOLD", "NEM", "AU", "KGC", "HMY", "FNV", "FM.TO", "RIO.L",
    "WPM.TO", "AEM.TO", "GDX", "GDXJ",
}

# Industry-specific factor weight profiles (sum = 1.00). Applied on top of
# sector-neutral factor scores.
SECTOR_PROFILES = {
    "Financials":    {"value": 0.35, "quality": 0.30, "momentum": 0.20, "low_vol": 0.15},
    "Technology":   {"value": 0.10, "quality": 0.35, "momentum": 0.40, "low_vol": 0.15},
    "Energy":       {"value": 0.30, "quality": 0.15, "momentum": 0.30, "low_vol": 0.25},
    "Materials":    {"value": 0.30, "quality": 0.20, "momentum": 0.30, "low_vol": 0.20},
    "Utilities":    {"value": 0.25, "quality": 0.25, "momentum": 0.10, "low_vol": 0.40},
    "Healthcare":   {"value": 0.25, "quality": 0.35, "momentum": 0.25, "low_vol": 0.15},
    "Industrials":  {"value": 0.25, "quality": 0.25, "momentum": 0.30, "low_vol": 0.20},
    "Consumer":     {"value": 0.25, "quality": 0.25, "momentum": 0.30, "low_vol": 0.20},
    "Communication":{"value": 0.25, "quality": 0.25, "momentum": 0.25, "low_vol": 0.25},
    "Real Estate":  {"value": 0.30, "quality": 0.20, "momentum": 0.20, "low_vol": 0.30},
}

# Benchmark per market for backtest comparison.
BENCHMARK = {"us": "SPY", "ca": "XIC.TO", "eu": "IEUR", "gold": "GLD"}

# Static macro calendar (unchanged). In the output JSON this list is the
# "calendar" half of "events"; the other half is live Yahoo news.
EVENTS = [
    {"title": "Fed FOMC meeting & dot-plot", "date": "Scheduled", "impact": "neutral",
     "source": "Jin10 calendar", "note": "Watch dot-plot and statement wording; real rates drive gold ETFs."},
    {"title": "US CPI / PCE inflation release", "date": "Monthly", "impact": "neutral",
     "source": "Jin10 calendar", "note": "Cooling CPI favors low-vol & gold; hot CPI favors value/financials."},
    {"title": "BoC / ECB policy decision", "date": "Scheduled", "impact": "neutral",
     "source": "Jin10 calendar", "note": "Rate path drives Canadian banks, European infrastructure & utilities valuation."},
]

FACTOR_KEYS = ["value", "quality", "momentum", "low_vol"]
ETF_TICKERS = {"GLD", "IAU", "GLDM", "GDX", "GDXJ"}

PE_MIN, PE_MAX = 0.0, 300.0
DIV_YIELD_MAX = 0.20

# News feed: 4 benchmarks + top-5 holdings per market by total_score.
NEWS_BENCHMARKS = ["SPY", "XIC.TO", "IEUR", "GLD"]
NEWS_MAX_ITEMS = 15

# Finviz spot-check tickers (yfinance values are reused from fetch_one).
FINVIZ_TICKERS = ["NVDA", "JPM", "RY.TO", "ASML.AS", "GLD"]

# yfinance fundamentals already fetched by fetch_one, keyed by ticker:
# {"pe": float|None, "pb": float|None}. The finviz check reads this cache
# so it never re-fetches yfinance info.
_YF_FUNDAMENTALS = {}


def safe_float(v):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def normalize_sector(ticker, yahoo_sector):
    if ticker in ETF_TICKERS:
        return "Gold ETF"
    if ticker in MINER_TICKERS:
        return "Materials"
    return SECTOR_MAP.get(yahoo_sector, "Other")


def _z_to_score(z):
    return (z.clip(-3, 3) * 2.5 + 5).clip(0, 10)


def sector_neutral_score(df: pd.DataFrame, col: str, group: str = "sector") -> pd.Series:
    """Standardize a factor within each sector; groups with <3 names fall back to market."""
    out = pd.Series(index=df.index, dtype=float)
    market = pd.to_numeric(df[col], errors="coerce")
    m_mu, m_sd = market.mean(), market.std()
    for _, idx in df.groupby(group).groups.items():
        sub = market.loc[idx]
        if sub.dropna().shape[0] >= 3 and sub.std() and not np.isnan(sub.std()):
            mu, sd = sub.mean(), sub.std()
            z = (sub - mu) / sd
        else:
            mu, sd = m_mu, m_sd
            z = (sub - mu) / sd if sd and not np.isnan(sd) else pd.Series(0.0, index=sub.index)
        out.loc[idx] = _z_to_score(z)
    return out.fillna(5.0)


# ---------------------------------------------------------------------------
# Auto regime classifier (market proxies; ported from the multifactor system).
#
#   growth proxy    = SPY 3m momentum - TLT 3m momentum
#   inflation proxy = GLD+USO equal-weight basket 3m momentum, computed as the
#                     average of EACH name's own 3m return (each series dropna'd
#                     first). Averaging the two 3m returns is NOT the same as
#                     taking the 3m return of a daily-return basket — the
#                     per-name-first order is the intended (bug-fixed) one.
#   3m momentum     = last close / close 63 trading days earlier - 1
#                     (iloc[-64] vs iloc[-1]; needs >= 65 rows of 6mo history).
#   quadrant        = (+,+) expansion; (+,-) recovery; (-,+) stagflation;
#                     (-,-) recession.
# Reference (Nov 27 close): growth -0.0434, inflation -0.0575 -> recession.
# On any fetch/compute failure: fall back to CURRENT_REGIME with expansion
# weights (source="fallback"). REGIME_OVERRIDE forces a quadrant
# (source="manual override"); proxies are still computed when possible so
# the output stays transparent, but the override decides the quadrant.
# ---------------------------------------------------------------------------
def _mom_3m(series):
    """3m momentum = last close / close 63 trading days earlier - 1; None if <65 rows."""
    if series is None:
        return None
    s = series.dropna()
    if len(s) < 65:
        return None
    older, newer = s.iloc[-64], s.iloc[-1]
    if older == 0 or pd.isna(older) or pd.isna(newer):
        return None
    return float(newer / older - 1)


def _fetch_close_6mo(ticker):
    """Return (Close Series, last-date 'YYYY-MM-DD' or None) for 6mo daily history."""
    try:
        hist = yf.Ticker(ticker).history(period="6mo")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] regime history failed {ticker}: {e}")
        return None, None
    if hist is None or hist.empty:
        return None, None
    try:
        close = hist["Close"]
    except Exception:  # noqa: BLE001
        return None, None
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").dropna()
    if close.empty:
        return None, None
    try:
        last_date = pd.to_datetime(close.index[-1]).strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        last_date = None
    return close, last_date


def classify_regime():
    """Classify the macro regime from market proxies.

    Returns dict with quadrant, display, weights, growth_proxy,
    inflation_proxy, source ("auto" | "manual override" | "fallback")
    and as_of (last SPY trading day, 'YYYY-MM-DD' or None).
    """
    growth_proxy = inflation_proxy = None
    as_of = None
    try:
        spy, as_of = _fetch_close_6mo("SPY")
        tlt, _ = _fetch_close_6mo("TLT")
        gld, _ = _fetch_close_6mo("GLD")
        uso, _ = _fetch_close_6mo("USO")
        spy_mom = _mom_3m(spy)
        tlt_mom = _mom_3m(tlt)
        gld_mom = _mom_3m(gld)
        uso_mom = _mom_3m(uso)
        if spy_mom is not None and tlt_mom is not None:
            growth_proxy = round(spy_mom - tlt_mom, 4)
        # Equal-weight basket: average each name's own 3m return.
        # If only one of GLD/USO has data, use that one alone.
        moms = [m for m in (gld_mom, uso_mom) if m is not None]
        if moms:
            inflation_proxy = round(sum(moms) / len(moms), 4)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] regime classify failed: {e}")
        growth_proxy = inflation_proxy = None

    if REGIME_OVERRIDE is not None and REGIME_OVERRIDE not in REGIME_WEIGHTS:
        print(f"[warn] REGIME_OVERRIDE={REGIME_OVERRIDE!r} is not a quadrant key; ignoring it")
    if REGIME_OVERRIDE in REGIME_WEIGHTS:
        quadrant = REGIME_OVERRIDE
        return {
            "quadrant": quadrant,
            "display": REGIME_DISPLAY[quadrant],
            "weights": dict(REGIME_WEIGHTS[quadrant]),
            "growth_proxy": growth_proxy,
            "inflation_proxy": inflation_proxy,
            "source": "manual override",
            "as_of": as_of,
        }
    if growth_proxy is None or inflation_proxy is None:
        return {
            "quadrant": "expansion",
            "display": CURRENT_REGIME,
            "weights": dict(REGIME_WEIGHTS["expansion"]),
            "growth_proxy": growth_proxy,
            "inflation_proxy": inflation_proxy,
            "source": "fallback",
            "as_of": as_of,
        }
    if growth_proxy >= 0 and inflation_proxy >= 0:
        quadrant = "expansion"
    elif growth_proxy >= 0:
        quadrant = "recovery"
    elif inflation_proxy >= 0:
        quadrant = "stagflation"
    else:
        quadrant = "recession"
    return {
        "quadrant": quadrant,
        "display": REGIME_DISPLAY[quadrant],
        "weights": dict(REGIME_WEIGHTS[quadrant]),
        "growth_proxy": growth_proxy,
        "inflation_proxy": inflation_proxy,
        "source": "auto",
        "as_of": as_of,
    }


# ---------------------------------------------------------------------------
# Real news feed (yfinance .news).
#
# yfinance's .news shape varies by version:
#   flat   — {"title", "publisher", "providerPublishTime" (epoch s), "link"}
#   nested — {"content": {"title", "provider": {"displayName"},
#                         "pubDate" (ISO str or epoch), "canonicalUrl": {"url"}}}
# Both shapes are handled. No impact/sentiment field is ever added — that
# would be fabricated. Each ticker fetch is wrapped in try/except; the whole
# feed never fails the run.
# ---------------------------------------------------------------------------
def _parse_news_time(value):
    """Return (ISO-8601 UTC str or None, aware datetime or None)."""
    if value is None:
        return None, None
    dt = None
    if isinstance(value, bool):
        return None, None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e11:  # milliseconds -> seconds
            ts = ts / 1000.0
        try:
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None, None
    elif isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            return None, None
        if s.lstrip("-").isdigit():
            return _parse_news_time(int(s))
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None, None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
    else:
        return None, None
    dt = dt.astimezone(timezone.utc)
    return dt.isoformat(), dt


def _parse_news_item(item, ticker):
    """Normalize one raw yfinance news dict to the output shape (plus _sort_dt)."""
    if not isinstance(item, dict):
        return None
    content = item.get("content") if isinstance(item.get("content"), dict) else None
    if content is not None:
        title = content.get("title")
        provider = content.get("provider")
        publisher = provider.get("displayName") if isinstance(provider, dict) else provider
        pub = content.get("pubDate")
        if pub is None:
            pub = content.get("providerPublishTime") or item.get("providerPublishTime")
        url = None
        canonical = content.get("canonicalUrl")
        if isinstance(canonical, dict):
            url = canonical.get("url")
        elif isinstance(canonical, str):
            url = canonical
        if not url:
            click = content.get("clickThroughUrl")
            if isinstance(click, dict):
                url = click.get("url")
            elif isinstance(click, str):
                url = click
    else:
        title = item.get("title")
        publisher = item.get("publisher")
        if isinstance(publisher, dict):
            publisher = publisher.get("displayName") or publisher.get("name")
        pub = item.get("providerPublishTime")
        if pub is None:
            pub = item.get("pubDate")
        url = item.get("link") or item.get("url")
    if not title or not isinstance(title, str):
        return None
    title = title.strip()
    if not title:
        return None
    iso, dt = _parse_news_time(pub)
    return {
        "title": title,
        "publisher": publisher if isinstance(publisher, str) and publisher.strip() else None,
        "date": iso,
        "ticker": ticker,
        "url": url if isinstance(url, str) and url.strip() else None,
        "_sort_dt": dt,
    }


def fetch_news(stocks_by_market):
    """Live news for the 4 benchmarks + top-5 holdings per market by total_score.

    Dedupes by title (fallback url), keeps the latest 15 by publish time
    desc (undated items sort last). Never raises.
    """
    try:
        tickers = list(NEWS_BENCHMARKS)
        for market in ("us", "ca", "eu", "gold"):
            for rec in (stocks_by_market.get(market) or [])[:5]:
                t = rec.get("ticker") if isinstance(rec, dict) else None
                if t:
                    tickers.append(t)
        ordered, seen_tickers = [], set()
        for t in tickers:
            if t not in seen_tickers:
                seen_tickers.add(t)
                ordered.append(t)
        seen_keys = set()
        scored = []
        for t in ordered:
            try:
                raw = yf.Ticker(t).news
            except Exception as e:  # noqa: BLE001
                print(f"[warn] news failed {t}: {e}")
                continue
            if not isinstance(raw, list):
                continue
            for item in raw:
                try:
                    parsed = _parse_news_item(item, t)
                except Exception:  # noqa: BLE001
                    continue
                if parsed is None:
                    continue
                key = parsed["title"].strip().lower() or (parsed["url"] or "")
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                dt = parsed.pop("_sort_dt")
                scored.append((dt, parsed))
        scored.sort(key=lambda x: x[0] or datetime(1970, 1, 1, tzinfo=timezone.utc),
                    reverse=True)
        return [d for _, d in scored[:NEWS_MAX_ITEMS]]
    except Exception as e:  # noqa: BLE001
        print(f"[warn] news feed failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Finviz spot-check: yfinance trailingPE / priceToBook (already fetched in
# fetch_one, reused from _YF_FUNDAMENTALS — never re-fetched) vs
# finvizfinance quote P/E and P/B. finvizfinance may not be installed and
# may block or lack a ticker (e.g. .TO names); the whole step is wrapped so
# it can never fail the run. diff_pct = (finviz - yfinance) / yfinance * 100
# when both are present and yfinance != 0, else null.
# ---------------------------------------------------------------------------
def _parse_finviz_number(v):
    """Parse a finvizfinance fundament value; '-' / '' / 'N/A' mean missing."""
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return None if (isinstance(v, float) and np.isnan(v)) else float(v)
    s = str(v).strip().replace(",", "")
    if s in ("", "-", "--", "N/A", "n/a", "None", "nan"):
        return None
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def build_finviz_check():
    """Return {"status", "rows", "note"}; status is ok | blocked | failed."""
    try:
        from finvizfinance.quote import finvizfinance
    except Exception as e:  # noqa: BLE001
        return {"status": "blocked", "rows": [],
                "note": f"finvizfinance unavailable (import failed): {e}"}
    try:
        rows = []
        partial_failures = []
        for ticker in FINVIZ_TICKERS:
            yf_vals = _YF_FUNDAMENTALS.get(ticker, {})
            finviz_vals = {"pb": None, "pe": None}
            try:
                q = finvizfinance(ticker)
                d = q.ticker_fundament()
                if isinstance(d, dict):
                    finviz_vals["pb"] = _parse_finviz_number(d.get("P/B"))
                    finviz_vals["pe"] = _parse_finviz_number(d.get("P/E"))
                else:
                    partial_failures.append(ticker)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] finviz failed {ticker}: {e}")
                partial_failures.append(ticker)
            for metric in ("pb", "pe"):
                yv = safe_float(yf_vals.get(metric))
                fv = finviz_vals[metric]
                diff = None
                if yv is not None and fv is not None and yv != 0:
                    diff = round((fv - yv) / yv * 100, 2)
                rows.append({"ticker": ticker, "metric": metric,
                             "yfinance": yv, "finviz": fv, "diff_pct": diff})
        any_finviz = any(r["finviz"] is not None for r in rows)
        if any_finviz:
            status = "ok"
            note = ("Compared yfinance trailingPE/priceToBook vs finvizfinance "
                    "P/E and P/B; '-' treated as missing.")
            if partial_failures:
                note += f" No finviz data for: {', '.join(partial_failures)}."
        else:
            status = "blocked"
            note = ("No finviz values returned for any ticker "
                    "(possibly blocked, rate-limited, or unsupported tickers).")
        return {"status": status, "rows": rows, "note": note}
    except Exception as e:  # noqa: BLE001
        return {"status": "failed", "rows": [],
                "note": f"finviz check failed: {e}"}


# ---------------------------------------------------------------------------
# Reddit hot stocks (ApeWisdom) + hot-money flows (shares-outstanding proxy).
#
# Reddit: free ApeWisdom endpoint, no key. Top 10 by 24h mentions; 24h change %
# is (mentions - mentions_24h_ago) / mentions_24h_ago, guarded against a zero
# base (a tiny base makes the % noisy — the raw counts are shown alongside).
# Mentions only — the endpoint returns no sentiment, and none is inferred.
# Display only: heat never enters factor scores.
#
# Flows: Yahoo's fundamentals-timeseries endpoint does NOT serve shares history
# for ETFs — Ticker.get_shares_full() returns None for SPY/GLD/EEM (verified
# 2026-11-30; it works for stocks such as AAPL). So the loader builds its own
# history: every run records today's sharesOutstanding (yfinance info) per
# region ETF into flows.history inside market_data.json (the file the workflow
# already commits, so no workflow change is needed). Shares come from
# info["sharesOutstanding"], falling back to totalAssets / navPrice for ETFs
# where Yahoo omits it (IEUR, INDA — verified 2026-11-30). Flow over a window =
# (shares_now - shares_then) x average close over the window (5d uses the mean
# close of the last 5 trading days; 30d uses the mean close of the last 21
# trading days, ~30 calendar days). 5d uses the latest snapshot dated <= 7
# calendar days ago (~5 trading days); 30d uses the latest snapshot dated
# <= 30 days ago. Until enough snapshots exist the window is null with a
# "collecting" status — nothing is fabricated. A 0.5s pause between the 7 ETF
# info calls keeps the extra load gentle.
# ORTEX ETF Fund Data would give true daily flows by region, but it is a paid
# enterprise API (a restricted trial key TEST exists); not wired — see README.
# ---------------------------------------------------------------------------
REDDIT_API_URL = "https://apewisdom.io/api/v1.0/filter/all-stocks"
REDDIT_TOP_N = 10
REDDIT_TIMEOUT_S = 20

FLOW_REGIONS = [
    {"region": "US", "etf": "SPY", "name": "US equities"},
    {"region": "Europe", "etf": "IEUR", "name": "Europe equities"},
    {"region": "Emerging / Asia-Pacific", "etf": "EEM", "name": "Emerging / Asia-Pacific equities"},
    {"region": "Japan", "etf": "EWJ", "name": "Japan equities"},
    {"region": "India", "etf": "INDA", "name": "India equities"},
    {"region": "Latin America", "etf": "EWZ", "name": "Latin America equities"},
    {"region": "Gold", "etf": "GLD", "name": "Gold ETF"},
]
FLOW_HISTORY_DAYS = 45
FLOW_5D_OFFSET_DAYS = 7
FLOW_30D_OFFSET_DAYS = 30
FLOW_SLEEP_S = 0.5
FLOW_METHOD = ("Estimated from daily shares-outstanding snapshots (yfinance) x average close; "
               "NOT official flow data. Region signal sits alongside the regime call; "
               "it does not change individual stock scores.")


def fetch_reddit_hot(universe_tickers):
    """Top-10 Reddit-mentioned tickers from ApeWisdom. Display only; never raises."""
    try:
        req = urllib.request.Request(REDDIT_API_URL, headers={"User-Agent": "quant-dashboard/1.0"})
        with urllib.request.urlopen(req, timeout=REDDIT_TIMEOUT_S) as r:
            payload = json.load(r)
        results = payload.get("results") or []
        scored = []
        for item in results:
            if not isinstance(item, dict):
                continue
            ticker = item.get("ticker")
            mentions = item.get("mentions")
            if not ticker or mentions is None:
                continue
            try:
                mentions = int(mentions)
            except (TypeError, ValueError):
                continue
            m24 = item.get("mentions_24h_ago")
            m24 = m24 if isinstance(m24, (int, float)) else None
            chg = None
            if m24:
                chg = round((mentions - m24) / m24 * 100, 1)
            upvotes = item.get("upvotes")
            upvotes = upvotes if isinstance(upvotes, (int, float)) else None
            scored.append({
                "ticker": str(ticker),
                "mentions": mentions,
                "mentions_24h_ago": m24,
                "change_24h_pct": chg,
                "upvotes": upvotes,
                "in_universe": str(ticker) in universe_tickers,
            })
        scored.sort(key=lambda x: x["mentions"], reverse=True)
        return {
            "status": "ok",
            "rows": scored[:REDDIT_TOP_N],
            "note": "Mentions only — no sentiment. Display only; not a factor input.",
            "source": "ApeWisdom (reddit mentions, 24h)",
            "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
    except Exception as e:  # noqa: BLE001
        print(f"[warn] reddit hot failed: {e}")
        return {"status": "unavailable", "rows": [],
                "note": f"Reddit data unavailable: {e}",
                "source": "ApeWisdom (reddit mentions, 24h)", "as_of": None}


def _flows_base_snapshot(hist_list, snap_date, offset_days):
    """Latest [date, shares] snapshot dated <= snap_date - offset_days, or None."""
    try:
        target = (datetime.strptime(snap_date, "%Y-%m-%d") - timedelta(days=offset_days)).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return None
    base = None
    for entry in hist_list:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        if entry[0] <= target:
            base = entry
        else:
            break
    return base


def _flows_signal(flow_usd):
    if flow_usd is None:
        return None
    if flow_usd > 0:
        return "inflow"
    if flow_usd < 0:
        return "outflow"
    return "flat"


def build_flows(as_of):
    """Estimate region ETF flows from shares-outstanding snapshots. Never raises."""
    snap_date = as_of or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # Previous history (accumulated inside the last committed market_data.json).
    prev = {}
    try:
        with open("data/market_data.json", encoding="utf-8") as f:
            prev = (json.load(f).get("flows") or {}).get("history") or {}
    except Exception:  # noqa: BLE001
        prev = {}
    if not isinstance(prev, dict):
        prev = {}

    rows = []
    history = {}
    for reg in FLOW_REGIONS:
        etf = reg["etf"]
        shares = None
        closes = None
        try:
            info = yf.Ticker(etf).info or {}
            shares = safe_float(info.get("sharesOutstanding"))
            if shares is None:
                # Yahoo omits sharesOutstanding for some ETFs (IEUR, INDA);
                # derive it from total assets / NAV per share (documented
                # approximation — AUM / NAV ~= shares outstanding for an ETF).
                nav = safe_float(info.get("navPrice"))
                assets = safe_float(info.get("totalAssets"))
                if nav and assets:
                    shares = assets / nav
        except Exception as e:  # noqa: BLE001
            print(f"[warn] flows info failed {etf}: {e}")
        time.sleep(FLOW_SLEEP_S)
        try:
            hist = yf.Ticker(etf).history(period="3mo")
            if hist is not None and not hist.empty:
                closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        except Exception as e:  # noqa: BLE001
            print(f"[warn] flows history failed {etf}: {e}")

        hist_list = [list(x) for x in (prev.get(etf) or [])
                     if isinstance(x, (list, tuple)) and len(x) == 2]
        if shares is not None:
            if not hist_list or hist_list[-1][0] != snap_date:
                hist_list.append([snap_date, shares])
        try:
            cutoff = (datetime.strptime(snap_date, "%Y-%m-%d") - timedelta(days=FLOW_HISTORY_DAYS)).strftime("%Y-%m-%d")
            hist_list = [x for x in hist_list if x[0] >= cutoff]
        except (TypeError, ValueError):
            hist_list = hist_list[-FLOW_HISTORY_DAYS:]
        history[etf] = hist_list

        row = {"region": reg["region"], "etf": etf, "name": reg["name"],
               "shares": shares,
               "flow_5d_usd": None, "flow_30d_usd": None,
               "signal_5d": None, "signal_30d": None,
               "shares_5d_ago": None, "shares_30d_ago": None}
        if shares is not None and closes is not None and not closes.empty:
            for offset, n_tail, flow_key, sig_key, sh_key in (
                    (FLOW_5D_OFFSET_DAYS, 5, "flow_5d_usd", "signal_5d", "shares_5d_ago"),
                    (FLOW_30D_OFFSET_DAYS, 21, "flow_30d_usd", "signal_30d", "shares_30d_ago")):
                base = _flows_base_snapshot(hist_list, snap_date, offset)
                if base is None:
                    continue
                base_shares = safe_float(base[1])
                if base_shares is None:
                    continue
                avg_close = safe_float(closes.tail(n_tail).mean())
                if avg_close is None:
                    continue
                flow = round((shares - base_shares) * avg_close, 2)
                row[flow_key] = flow
                row[sig_key] = _flows_signal(flow)
                row[sh_key] = base_shares
        rows.append(row)

    any_flow = any(r["flow_5d_usd"] is not None or r["flow_30d_usd"] is not None for r in rows)
    any_shares = any(r["shares"] is not None for r in rows)
    if any_flow:
        status = "ok"
        note = ("Flows are estimated from shares-outstanding snapshots; "
                "5d needs ~5 trading days of snapshots, 30d needs ~30 days.")
    elif any_shares:
        status = "collecting"
        note = ("Collecting shares-outstanding snapshots — 5d flows appear after "
                "~5 trading days of daily runs, 30d flows after ~30 days.")
    else:
        status = "unavailable"
        note = "No shares-outstanding data for any region ETF this run."
    return {"status": status, "note": note, "method": FLOW_METHOD,
            "as_of": snap_date, "regions": rows, "history": history}


def fetch_one(stock: dict, market: str = None) -> dict:
    t = yf.Ticker(stock["ticker"])
    info, hist = {}, pd.DataFrame()
    try:
        info = t.info or {}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] info failed {stock['ticker']}: {e}")
    try:
        hist = t.history(period="1y")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] history failed {stock['ticker']}: {e}")

    pe = safe_float(info.get("trailingPE"))
    if pe is not None and (pe <= PE_MIN or pe > PE_MAX):
        pe = None
    pb = safe_float(info.get("priceToBook"))
    ev_ebitda = safe_float(info.get("enterpriseToEbitda"))

    # Cache the yfinance fundamentals for the finviz spot-check (no re-fetch).
    _YF_FUNDAMENTALS[stock["ticker"]] = {"pe": pe, "pb": pb}

    div_yield = safe_float(info.get("dividendYield"))
    if div_yield is None:
        div_yield = safe_float(info.get("trailingAnnualDividendYield"))
    if div_yield is not None:
        if div_yield > 1:
            div_yield = div_yield / 100.0
        if div_yield < 0 or div_yield > DIV_YIELD_MAX:
            div_yield = None

    roe = safe_float(info.get("returnOnEquity"))
    roa = safe_float(info.get("returnOnAssets"))
    margin = safe_float(info.get("profitMargins"))

    mom_12m = mom_6m = mom_1m = None
    if len(hist) >= 252:
        mom_12m = hist["Close"].iloc[-1] / hist["Close"].iloc[-252] - 1
        mom_1m = hist["Close"].pct_change().tail(21).sum()
    elif len(hist) >= 60:
        mom_12m = hist["Close"].iloc[-1] / hist["Close"].iloc[-60] - 1
    if len(hist) >= 126:
        mom_6m = hist["Close"].iloc[-1] / hist["Close"].iloc[-126] - 1
    elif len(hist) >= 60:
        mom_6m = mom_12m

    vol = None
    if len(hist) >= 60:
        vol = hist["Close"].pct_change().tail(60).std() * np.sqrt(252)

    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if price is None and not hist.empty:
        price = safe_float(hist["Close"].iloc[-1])

    yahoo_sector = info.get("sector") or ""
    sector = normalize_sector(stock["ticker"], yahoo_sector)

    # Currency: prefer Yahoo's own field; fall back by market (never guessed
    # for Europe, where several currencies are in play — there it stays null).
    currency = info.get("currency") or None
    if not currency:
        if market == "us":
            currency = "USD"
        elif market == "ca":
            currency = "CAD"
        elif market == "gold":
            currency = "CAD" if stock["ticker"].endswith(".TO") else "USD"
        elif stock["ticker"].endswith(".TO"):
            currency = "CAD"

    return {
        "ticker": stock["ticker"],
        "name": stock["name"],
        "sector": sector,
        "industry": info.get("industry") or "",
        "price": price,
        "pe": pe,
        "pb": pb,
        "ev_ebitda": ev_ebitda,
        "div_yield": div_yield,
        "roe": roe, "roa": roa, "margin": margin,
        "mom_12m": mom_12m, "mom_6m": mom_6m, "mom_1m": mom_1m,
        "vol": vol,
        "currency": currency,
        "is_etf": stock["ticker"] in ETF_TICKERS,
    }


def build_market(market: str, stocks: list) -> dict:
    rows = []
    for s in stocks:
        try:
            rows.append(fetch_one(s, market=market))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] skipped {s['ticker']}: {e}")
    if not rows:
        return {"stocks": [], "sectors": [], "validation": {}}

    df = pd.DataFrame(rows)

    # Raw factor inputs.
    def inv(col):
        return -pd.to_numeric(df[col], errors="coerce")

    df["value_raw"] = pd.concat([inv("pe"), inv("pb"), inv("ev_ebitda")], axis=1).mean(axis=1)
    df["quality_raw"] = pd.concat([
        pd.to_numeric(df["roe"], errors="coerce"),
        pd.to_numeric(df["roa"], errors="coerce"),
        pd.to_numeric(df["margin"], errors="coerce"),
    ], axis=1).mean(axis=1)
    df["momentum_raw"] = pd.to_numeric(df["mom_12m"], errors="coerce")
    if df["momentum_raw"].notna().any() and df["mom_1m"].notna().any():
        df["momentum_raw"] = df["momentum_raw"] - 0.3 * pd.to_numeric(df["mom_1m"], errors="coerce")
    df["lowvol_raw"] = -pd.to_numeric(df["vol"], errors="coerce")

    # Sector-neutral standardized factor scores (0-10).
    for f, raw in [("value", "value_raw"), ("quality", "quality_raw"),
                   ("momentum", "momentum_raw"), ("low_vol", "lowvol_raw")]:
        df[f] = sector_neutral_score(df, raw)

    # ETFs: neutralize value & quality.
    df.loc[df["is_etf"], ["value", "quality"]] = 5.0

    # Per-stock scores: sector-profile weighted (primary) + regime weighted (reference).
    def profile_for(sector):
        return SECTOR_PROFILES.get(sector, ACTIVE_WEIGHTS)

    records = []
    for _, r in df.iterrows():
        factors = {k: round(float(r[k]), 2) for k in FACTOR_KEYS}
        factors = {k: (5.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else v)
                   for k, v in factors.items()}
        prof = profile_for(r["sector"])
        total_sector = round(sum(factors[k] * prof[k] for k in FACTOR_KEYS), 2)
        total_regime = round(sum(factors[k] * ACTIVE_WEIGHTS[k] for k in FACTOR_KEYS), 2)
        total = total_sector
        rating = "Core" if total >= 6.5 else "Watch" if total >= 5.0 else "Exclude"
        dy = safe_float(r["div_yield"])
        records.append({
            "ticker": r["ticker"],
            "name": r["name"],
            "sector": r["sector"],
            "industry": r["industry"],
            "price": safe_float(r["price"]),
            "pe": safe_float(r["pe"]),
            "div_yield": None if dy is None else round(dy * 100, 2),
            "currency": r["currency"],
            "factors": factors,
            "total_score": total,
            "total_regime": total_regime,
            "rating": rating,
        })

    records.sort(key=lambda x: x["total_score"], reverse=True)

    # --- Sector rotation aggregation ---
    rot = []
    if df["sector"].nunique() > 0:
        agg = df.groupby("sector").agg(
            n=("ticker", "count"),
            mom12=("mom_12m", "mean"),
            mom6=("mom_6m", "mean"),
            value=("value", "mean"),
            quality=("quality", "mean"),
            lowvol=("low_vol", "mean"),
            score=("value", "mean"),
        )
        agg["score"] = pd.Series({
            sec: float(sum(row[k] * profile_for(sec)[k] for k in FACTOR_KEYS))
            for sec, row in df.groupby("sector")[FACTOR_KEYS].mean().iterrows()
        })
        # Raw-input medians per sector (skipna; null when no non-null inputs).
        # These are the unstandardized levels behind the score means above.
        med = df.groupby("sector").agg(
            median_pe=("pe", "median"),
            median_roe=("roe", "median"),
            median_margin=("margin", "median"),
            median_mom12=("mom_12m", "median"),
        )

        def _med_raw(v):
            return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)

        def _med_pct(v, dp):
            return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v) * 100, dp)

        # Market-wide z for sector momentum to rank leaders/laggards.
        def mz(s):
            mu, sd = s.mean(), s.std()
            return (s - mu) / sd if sd and not np.isnan(sd) else s * 0
        agg["mom12_z"] = mz(agg["mom12"])
        agg["mom6_z"] = mz(agg["mom6"])
        for sec, row in agg.iterrows():
            lead = row["mom12_z"]
            accel = row["mom6_z"] - row["mom12_z"]
            if lead >= 0.3 and accel >= -0.1:
                signal = "Lead"
            elif accel > 0.15 and row["value"] >= 5:
                signal = "Improving"
            elif lead <= -0.3:
                signal = "Lagging"
            elif accel < -0.15:
                signal = "Weakening"
            else:
                signal = "Neutral"
            rot.append({
                "sector": sec,
                "n": int(row["n"]),
                "mom_12m": None if np.isnan(row["mom12"]) else round(float(row["mom12"]) * 100, 2),
                "mom_6m": None if np.isnan(row["mom6"]) else round(float(row["mom6"]) * 100, 2),
                "value": round(float(row["value"]), 2),
                "quality": round(float(row["quality"]), 2),
                "low_vol": round(float(row["lowvol"]), 2),
                "sector_score": round(float(row["score"]), 2),
                "median_pe": _med_raw(med.loc[sec, "median_pe"]) if sec in med.index else None,
                "median_roe": _med_pct(med.loc[sec, "median_roe"], 1) if sec in med.index else None,
                "median_margin": _med_pct(med.loc[sec, "median_margin"], 1) if sec in med.index else None,
                "median_mom_12m": _med_pct(med.loc[sec, "median_mom12"], 2) if sec in med.index else None,
                "signal": signal,
            })
        rot.sort(key=lambda x: x["sector_score"], reverse=True)

    # --- Lightweight validation: factor correlation + coverage ---
    corr = df[FACTOR_KEYS].corr(method="pearson")
    validation = {
        "factor_corr": {a: {b: None if np.isnan(corr.loc[a, b]) else round(float(corr.loc[a, b]), 2)
                            for b in FACTOR_KEYS} for a in FACTOR_KEYS},
        "coverage": {k: round(float(df[k].notna().mean()), 2) for k in FACTOR_KEYS},
        "n_names": int(len(df)),
    }

    return {"stocks": records, "sectors": rot, "validation": validation}

def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    return obj


def main():
    global ACTIVE_WEIGHTS
    # Auto regime first: build_market's total_regime (and the sector-profile
    # fallback) read the module-global ACTIVE_WEIGHTS, so it must be set
    # before any market is built.
    regime_info = classify_regime()
    ACTIVE_WEIGHTS = regime_info["weights"]
    quadrant = regime_info["quadrant"]
    gold = GOLD_GUIDANCE[quadrant]
    print(f"[regime] quadrant={quadrant} source={regime_info['source']} "
          f"growth={regime_info['growth_proxy']} "
          f"inflation={regime_info['inflation_proxy']} as_of={regime_info['as_of']}")

    result = {
        "regime": regime_info["display"],
        "factor_weights": ACTIVE_WEIGHTS,
        "regime_detail": {
            "growth_proxy": regime_info["growth_proxy"],
            "inflation_proxy": regime_info["inflation_proxy"],
            "source": regime_info["source"],
            "quadrant": quadrant,
        },
        "gold_guidance": {
            "regime": quadrant,
            "etf": gold["etf"],
            "miners": gold["miners"],
            "note": GOLD_GUIDANCE_NOTE,
            "table": {k: dict(v) for k, v in GOLD_GUIDANCE.items()},
        },
        "benchmark": BENCHMARK,
        "update_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": regime_info["as_of"],
        "data_version": None,
        "stocks": {},
        "sectors": {},
        "validation": {},
        "backtest": {},
        "events": {"news": [], "calendar": [dict(e) for e in EVENTS]},
        "finviz_check": {"status": "failed", "rows": [],
                         "note": "finviz check not run"},
        "reddit_hot": {"status": "unavailable", "rows": [],
                       "note": "reddit hot not run",
                       "source": "ApeWisdom (reddit mentions, 24h)", "as_of": None},
        "flows": {"status": "unavailable", "regions": [], "history": {},
                  "note": "flows not run", "method": FLOW_METHOD, "as_of": None},
        "disclaimer": "For quantitative research only. Does not constitute investment advice.",
    }
    for market, stocks in UNIVERSE.items():
        out = build_market(market, stocks)
        result["stocks"][market] = out["stocks"]
        result["sectors"][market] = out["sectors"]
        result["validation"][market] = out["validation"]
        tickers = [s["ticker"] for s in stocks]
        bt = backtest.run_backtest(market, tickers, BENCHMARK[market])
        result["backtest"][market] = bt
        result["validation"][market]["ic"] = bt.get("ic", {})
        print(f"[{market}] {len(out['stocks'])} stocks / {len(out['sectors'])} sectors / "
              f"bt periods={bt['metrics'].get('periods', 0)}")

    # Real news (benchmarks + top-5 per market by total_score); never fails the run.
    try:
        result["events"] = {"news": fetch_news(result["stocks"]),
                            "calendar": [dict(e) for e in EVENTS]}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] events build failed: {e}")
        result["events"] = {"news": [], "calendar": [dict(e) for e in EVENTS]}

    # Finviz spot-check (reuses yfinance values already fetched); never fails the run.
    try:
        result["finviz_check"] = build_finviz_check()
    except Exception as e:  # noqa: BLE001
        print(f"[warn] finviz check failed: {e}")
        result["finviz_check"] = {"status": "failed", "rows": [],
                                  "note": f"finviz check failed: {e}"}

    # Reddit hot stocks (ApeWisdom mentions; display only); never fails the run.
    try:
        universe_tickers = {s["ticker"] for lst in UNIVERSE.values() for s in lst}
        result["reddit_hot"] = fetch_reddit_hot(universe_tickers)
        print(f"[reddit] status={result['reddit_hot']['status']} rows={len(result['reddit_hot']['rows'])}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] reddit hot failed: {e}")
        result["reddit_hot"] = {"status": "unavailable", "rows": [],
                                "note": f"Reddit data unavailable: {e}",
                                "source": "ApeWisdom (reddit mentions, 24h)", "as_of": None}

    # Hot-money flows (shares-outstanding snapshots; display only); never fails the run.
    try:
        result["flows"] = build_flows(regime_info["as_of"])
        print(f"[flows] status={result['flows']['status']}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] flows build failed: {e}")
        result["flows"] = {"status": "unavailable", "regions": [], "history": {},
                           "note": f"Flows unavailable: {e}",
                           "method": FLOW_METHOD, "as_of": regime_info["as_of"]}

    result = sanitize(result)
    # Data version: first 12 hex chars of sha256 of the canonical JSON bytes
    # of the whole result EXCLUDING data_version itself (as_of and every
    # other key are included), then inserted.
    _hash_src = {k: v for k, v in result.items() if k != "data_version"}
    canonical = json.dumps(_hash_src, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    result["data_version"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    with open("data/market_data.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("Written data/market_data.json")


if __name__ == "__main__":
    main()
