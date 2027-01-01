# -*- coding: utf-8 -*-
"""
Multi-Factor Quant Dashboard — data loader, sector-neutral scoring & rotation.

Data source:
  - Primary: Yahoo Finance via yfinance (price, PE, PB, dividend yield, momentum, volatility)
  - Fallback: if a ticker fails, it is skipped with a logged reason; missing fields stay null.
    No numbers are fabricated.

Markets: US equities, Canada TSX, Europe (EUR/GBP/CHF/NO/AS), Gold ETFs & miners.

Scoring model:
  - Factor raw: Value (PE/PB/EV-EBITDA/yield), Quality v2 (N batch: per-component
    sector z of ROE clipped [-50%,+60%] / ROIC ex-goodwill clipped [-20%,+60%] /
    FCF margin / gross margin, mean z re-standardized within sector; Financials
    keep the old ROE/ROA/margin quality, Gold ETFs neutral 5.0), Momentum, Low Vol.
  - Sector-neutral: each factor is standardized WITHIN its sector first (group n<3 falls back
    to the market cross-section), so a sector's overall valuation/growth level does not drag
    every member up or down.
  - Industry-specific weights: each sector applies its own factor weight profile.
  - Rotation: sector-level aggregated momentum/value/quality/low-vol with Lead/Improving/
    Lagging/Weakening signals.
  - Validation: cross-sectional factor correlation + coverage (lightweight, single snapshot).
  - Regime: auto-classified from market proxies (SPY-TLT growth, GLD+USO inflation);
    manual override via REGIME_OVERRIDE, fallback to the manual "Late Expansion" label.
    The proxy quadrant is combined with a 14-bank consensus (BANK_CONSENSUS): when
    they agree the headline is that quadrant; when they disagree the headline is
    Divergent with 50/50 blended factor weights and blended gold guidance ranges.
  - Events: live Yahoo news for benchmarks + top-5 names per market, plus the auto-rolling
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
  - Market liquidity (G batch): FRED series — HY OAS (credit), SOFR minus 3m
    T-bill (funding), Fed net liquidity = WALCL - WTREGEN - RRPONTSYD (reserves
    trend) — plus VIX from yfinance. A 0-6 point gauge (Loose / Neutral / Tight)
    is computed here, in Python. Display only, never a factor input, never
    feeds factor weights or the regime blend.
  - Backtest event markers (H batch): six hand-maintained market events
    (BACKTEST_EVENTS), emitted verbatim as top-level "backtest_events";
    the frontend draws them on the US 4-factor backtest chart only.
  - Inflection points (D batch): Tier 1 broad scan — revenue growth accelerating
    + operating margin expanding on the latest quarter, for every stock in the
    universe (ETFs skipped); Tier 2 SOTP deep dive on a curated watchlist
    (SEGMENTS table, hand-maintained from 10-K/10-Q). Display only, never a
    factor input.

This script is for quantitative research only; it does not constitute investment advice.
"""

import hashlib
import json
import os
import re
import time
import urllib.parse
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

# Auto-rolling macro calendar (Dec 2026): dated schedule tables below;
# build_event_calendar() emits only the NEXT upcoming occurrence of each
# series relative to the run date, so expired meetings drop off on their
# own and nothing shows a dateless "Scheduled" placeholder. In the output
# JSON this list is the "calendar" half of "events"; the other half is
# live Yahoo news. Display only, never a factor input.
# FOMC: Federal Reserve revised tentative 2027 schedule (12 Nov 2026).
# sep=True meetings carry the Summary of Economic Projections (dot plot);
# Oct 2027 is a strategy meeting with no policy decision.
FOMC_SCHEDULE = [
    ("2027-01-26", "2027-01-27", False, ""),
    ("2027-03-16", "2027-03-17", True, ""),
    ("2027-04-27", "2027-04-28", False, ""),
    ("2027-06-08", "2027-06-09", True, ""),
    ("2027-07-27", "2027-07-28", False, ""),
    ("2027-09-14", "2027-09-15", True, ""),
    ("2027-10-26", "2027-10-27", False, "strategy meeting, no policy decision"),
    ("2027-11-16", "2027-11-17", True, ""),
    ("2028-01-25", "2028-01-26", False, ""),
]
# US CPI release dates 2027 (BLS schedule; 8:30am ET).
CPI_SCHEDULE = ["2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13",
                "2027-05-12", "2027-06-10", "2027-07-14", "2027-08-11",
                "2027-09-14", "2027-10-14", "2027-11-10", "2027-12-10"]
# Bank of Canada policy-rate announcement dates 2027 (9:45am ET);
# Jan/Apr/Jul/Oct come with a Monetary Policy Report.
BOC_SCHEDULE = [("2027-01-27", True), ("2027-03-03", False),
                ("2027-04-28", True), ("2027-06-02", False),
                ("2027-07-21", True), ("2027-09-08", False),
                ("2027-10-27", True), ("2027-12-08", False)]
# ECB monetary-policy decision days 2027 (day 2 of each meeting);
# Mar/Jun/Sep/Dec come with staff projections.
ECB_SCHEDULE = [("2027-02-04", False), ("2027-03-18", True),
                ("2027-04-29", False), ("2027-06-10", True),
                ("2027-07-22", False), ("2027-09-09", True),
                ("2027-10-28", False), ("2027-12-16", True)]


def _next_on_or_after(dates, today):
    """First ISO date string in `dates` that is >= today (ISO str), else None."""
    for d in dates:
        if d >= today:
            return d
    return None


def build_event_calendar(today=None):
    """Next upcoming FOMC / CPI / BoC / ECB events as of `today` (ISO date
    str; defaults to the run date, UTC). Series whose table has run out
    are omitted rather than shown stale."""
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = []
    for start, end, sep, extra in FOMC_SCHEDULE:
        if end >= today:
            title = "Fed FOMC meeting" + (" & dot-plot (SEP)" if sep else "")
            note = ("Watch dot-plot and statement wording; real rates drive gold ETFs."
                    if sep else
                    "No dot-plot this meeting; watch statement wording — real rates drive gold ETFs.")
            if extra:
                note = extra.capitalize() + ". " + note
            out.append({"title": title, "date": f"{start} to {end}",
                        "impact": "neutral", "source": "Federal Reserve",
                        "note": note})
            break
    cpi = _next_on_or_after(CPI_SCHEDULE, today)
    if cpi:
        out.append({"title": "US CPI inflation release", "date": cpi,
                    "impact": "neutral", "source": "BLS",
                    "note": "Cooling CPI favors low-vol & gold; hot CPI favors value/financials."})
    for d, mpr in BOC_SCHEDULE:
        if d >= today:
            out.append({"title": "Bank of Canada policy decision"
                        + (" & Monetary Policy Report" if mpr else ""),
                        "date": d, "impact": "neutral",
                        "source": "Bank of Canada",
                        "note": "Rate path drives Canadian banks valuation."})
            break
    for d, proj in ECB_SCHEDULE:
        if d >= today:
            out.append({"title": "ECB policy decision"
                        + (" & staff projections" if proj else ""),
                        "date": d, "impact": "neutral", "source": "ECB",
                        "note": "Rate path drives European infrastructure & utilities valuation."})
            break
    out.sort(key=lambda e: e["date"])
    return out

FACTOR_KEYS = ["value", "quality", "momentum", "low_vol"]
ETF_TICKERS = {"GLD", "IAU", "GLDM", "GDX", "GDXJ"}

# Hard-coded ETF skip-list for the Reddit extension: common index/sector
# ETFs that ApeWisdom's top 10 can surface. Fast path, and fallback when
# yfinance info (quoteType) is unavailable.
REDDIT_ETF_SKIP = {"SPY", "QQQ", "VOO", "VTI", "DIA", "IWM", "TLT", "IEF",
                   "GLD", "IAU", "SLV", "XLF", "XLK", "XLE", "XLV", "XLI",
                   "XLP", "XLB", "XLU", "XLY", "ARKK", "SCHD", "JEPI", "JEPQ"}

PE_MIN, PE_MAX = 0.0, 300.0
# L batch value-input sanitization: a negative PB (negative book equity,
# e.g. ABBV PB -112, MCD PB -581.6) or negative EV/EBITDA (negative
# EBITDA, e.g. SNOW -108.8) z-scores as "cheapest" and maxes the value
# factor. PB outside [0.1, 50] (negative/tiny equity) and EV/EBITDA <= 0
# are dropped to missing, exactly like out-of-range PE above; the value
# raw is then the mean of the remaining legs, or neutral 5.0 when none
# remain. Never fabricated.
PB_MIN, PB_MAX = 0.1, 50.0
DIV_YIELD_MAX = 0.20

# N batch Quality v2 guardrails (Dec 2026; see README "Quality v2").
# ROE is winsorized before z-scoring so buyback/negative-equity outliers
# (MA +231%, BHC.TO -11,040%) cannot set the sector mean/sd. ROIC
# ex-goodwill is clipped because tangible invested capital is tiny for
# asset-light acquirers (19/166 names at the +60% clip in the prototype;
# unclipped max V 263%) -- the clip is load-bearing, not cosmetic.
QUALITY_ROE_CLIP = (-0.50, 0.60)
QUALITY_ROIC_CLIP = (-0.20, 0.60)
QUALITY_TAX_CLIP = (0.0, 0.40)
QUALITY_TAX_DEFAULT = 0.21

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


def round2_or_none(v):
    """Round a price-like value to 2dp; None/NaN stays None (never 0)."""
    v = safe_float(v)
    return None if v is None else round(v, 2)


def int_or_none(v):
    """Analyst count as int; None/NaN/non-numeric stays None."""
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return int(v)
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


def sector_neutral_z(df: pd.DataFrame, col: str, group: str = "sector") -> pd.Series:
    """Sector-neutral z of a column (N batch extraction of the z half of
    sector_neutral_score, behaviour-identical): sector mean/sd when the
    sector has >=3 non-missing names, else whole-market mean/sd. NaN
    inputs stay NaN and are excluded from every mean/sd, so masking a
    row's inputs to NaN also removes it from the reference stats."""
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
        out.loc[idx] = z
    return out


def sector_neutral_score(df: pd.DataFrame, col: str, group: str = "sector") -> pd.Series:
    """Standardize a factor within each sector; groups with <3 names fall back to market."""
    return _z_to_score(sector_neutral_z(df, col, group)).fillna(5.0)


# ---------------------------------------------------------------------------
# N batch Quality v2 (live scoring only; the PIT backtest in factors.py
# still uses ROE/ROA/operating-margin quality -- see README).
#
# Components (Yahoo, same fields as the Dec 8 audit / n-proto prototype):
#   q_roe        info returnOnEquity (TTM), clipped QUALITY_ROE_CLIP
#   roic_ex_gw   latest-annual operating income x (1 - effective tax
#                clipped [0,40%], default 21%) / (invested capital -
#                goodwill - intangibles), clipped QUALITY_ROIC_CLIP;
#                denominator <= 0 or any input missing -> missing
#                (missing goodwill is unknown, never treated as zero)
#   fcf_margin   latest-annual free cash flow / total revenue
#   gross_margin info grossMargins (TTM); exact 0.0 -> missing
#                (bank/insurer reporting artifact, 19 rows in prototype)
# Score: per-component sector-neutral z (clipped [-3,3]), mean of the
# available component z's, re-standardized within sector, then
# clip(z,-3,3)*2.5+5. Re-standardizing is required: without it quality
# sd shrinks 2.19 -> 1.62 and its effective weight in the total drops
# ~26% silently. Missing component -> mean of the rest (neutral in z
# space); no components at all -> neutral 5.0.
# Financials carve-out: banks/insurers keep the OLD quality (raw mean of
# ROE/ROA/profit margin, sector z) because ROIC/gross margin are mostly
# missing for them and bank FCF margin is accounting noise (TD.TO -139%,
# DBK.DE +145% annual). Their component inputs are masked to NaN so they
# also stay out of the v2 reference stats (matters only for <3-name
# sector groups that fall back to whole-market stats). Gold ETFs stay
# neutral 5.0 (existing build_market line) and are masked the same way.
# ---------------------------------------------------------------------------
QUALITY_V2_COMPONENTS = ["q_roe", "roic_ex_gw", "fcf_margin", "gross_margin"]


def compute_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Add quality_raw (old), v2 component/mean-z columns and the final
    df["quality"] to a build_market frame (one market). Mutates and
    returns df. Internal columns ride along in _frame for the satellite
    scorer; none are serialized."""
    # Old quality raw (Financials carve-out + satellite Financials path).
    df["quality_raw"] = pd.concat([
        pd.to_numeric(df["roe"], errors="coerce"),
        pd.to_numeric(df["roa"], errors="coerce"),
        pd.to_numeric(df["margin"], errors="coerce"),
    ], axis=1).mean(axis=1)

    df["q_roe"] = pd.to_numeric(df["roe"], errors="coerce").clip(*QUALITY_ROE_CLIP)
    for col in ("roic_ex_gw", "fcf_margin", "gross_margin"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Carve-out mask: Financials + ETFs get no v2 components, so they are
    # neither scored by v2 nor counted in its sector/market stats.
    carved = (df["sector"] == "Financials") | df["is_etf"].astype(bool)
    df.loc[carved, QUALITY_V2_COMPONENTS] = np.nan

    comp_z = pd.concat(
        [sector_neutral_z(df, c).clip(-3, 3) for c in QUALITY_V2_COMPONENTS],
        axis=1)
    df["quality_n_components"] = comp_z.notna().sum(axis=1)
    df["quality_mean_z"] = comp_z.mean(axis=1)  # NaN when no components
    quality_v2 = sector_neutral_score(df, "quality_mean_z")  # NaN -> 5.0
    quality_old = sector_neutral_score(df, "quality_raw")
    df["quality"] = quality_v2
    df.loc[df["sector"] == "Financials", "quality"] = quality_old
    scored = ~carved
    print(f"[quality-v2] scored={int(scored.sum())} "
          f"components 4/3/2/<=1="
          f"{int((df.loc[scored, 'quality_n_components'] == 4).sum())}/"
          f"{int((df.loc[scored, 'quality_n_components'] == 3).sum())}/"
          f"{int((df.loc[scored, 'quality_n_components'] == 2).sum())}/"
          f"{int((df.loc[scored, 'quality_n_components'] <= 1).sum())} "
          f"financials_old={int((df['sector'] == 'Financials').sum())}")
    return df


def _annual_latest(stmt, names):
    """Latest non-null annual value for the first present row name in a
    yfinance statement frame (audit/n-proto semantics: each field takes
    its own latest non-null column, so fields can come from different
    fiscal years when the newest year is blank for one row)."""
    if stmt is None or getattr(stmt, "empty", True):
        return None
    for name in names:
        if name in stmt.index:
            for val in stmt.loc[name]:
                v = safe_float(val)
                if v is not None:
                    return v
    return None


def _quality_v2_inputs(ticker_obj, info, sector, is_etf):
    """ROIC ex-goodwill / FCF margin / gross margin for one ticker.
    Annual statements are fetched only when v2 will use them: Financials
    (carve-out) and Gold ETFs skip all three extra yfinance calls.
    Never raises; any failure leaves that component missing."""
    out = {"roic_ex_gw": None, "fcf_margin": None, "gross_margin": None}
    if sector == "Financials" or is_etf:
        return out
    gross = safe_float(info.get("grossMargins"))
    out["gross_margin"] = gross if gross not in (None, 0.0) else None
    stmts = {}
    for key, attr in (("bs", "balance_sheet"), ("fin", "financials"),
                      ("cf", "cashflow")):
        try:
            stmts[key] = getattr(ticker_obj, attr)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] annual {attr} failed: {e}")
            stmts[key] = None
    gw = _annual_latest(stmts["bs"], ["Goodwill And Other Intangible Assets"])
    if gw is None:
        parts = [_annual_latest(stmts["bs"], ["Goodwill"]),
                 _annual_latest(stmts["bs"], ["Other Intangible Assets"])]
        parts = [x for x in parts if x is not None]
        gw = sum(parts) if parts else None
    ic = _annual_latest(stmts["bs"], ["Invested Capital"])
    oi = _annual_latest(stmts["fin"],
                        ["Operating Income", "Total Operating Income As Reported", "EBIT"])
    rev = _annual_latest(stmts["fin"], ["Total Revenue", "Operating Revenue"])
    pretax = _annual_latest(stmts["fin"], ["Pretax Income"])
    tax_prov = _annual_latest(stmts["fin"], ["Tax Provision"])
    fcf = _annual_latest(stmts["cf"], ["Free Cash Flow"])
    if oi is not None and ic is not None and gw is not None and (ic - gw) > 0:
        tax = QUALITY_TAX_DEFAULT
        if tax_prov is not None and pretax:
            tax = min(max(tax_prov / pretax, QUALITY_TAX_CLIP[0]), QUALITY_TAX_CLIP[1])
        roic = oi * (1 - tax) / (ic - gw)
        out["roic_ex_gw"] = min(max(roic, QUALITY_ROIC_CLIP[0]), QUALITY_ROIC_CLIP[1])
    if fcf is not None and rev is not None and rev > 0:
        out["fcf_margin"] = fcf / rev
    return out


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
# Backtest event markers (H batch, 2026-12-01). Hand-maintained, like
# BANK_CONSENSUS. Each date was verified against a source before listing;
# the marker date is the trading day the market felt it (not the weekend
# announcement, where they differ). One marker per episode keeps the chart
# readable; the 2008 financial crisis is outside any feasible EDGAR window
# for this universe and is deliberately not listed. Emitted verbatim as
# top-level "backtest_events" in market_data.json; the frontend draws them
# on the US 4-factor backtest chart only (CA/EU/Gold keep the plain chart).
# ---------------------------------------------------------------------------
BACKTEST_EVENTS = [
    {"date": "2020-03-12", "label": "COVID crash", "type": "crash",
     "note": "Black Thursday: S&P 500 -9.5%, circuit breaker tripped; index closed into bear market (>20% below 19 Feb peak)."},
    {"date": "2022-02-24", "label": "Russia invades Ukraine", "type": "geopolitical",
     "note": "Full-scale invasion began; global stocks fell, oil topped $100; S&P reversed intraday to close +1.5%."},
    {"date": "2023-03-10", "label": "SVB collapse", "type": "banking",
     "note": "Silicon Valley Bank taken over by the FDIC — largest US bank failure since 2008; regional banks sold off."},
    {"date": "2024-08-05", "label": "Yen carry unwind", "type": "crash",
     "note": "Nikkei -12.4%, worst day since 1987; VIX spiked above 65 intraday as leveraged yen carry trades unwound."},
    {"date": "2024-11-05", "label": "US presidential election", "type": "election",
     "note": "Election Day; S&P 500 rallied +2.5% on 6 Nov, the best post-Election Day performance on record."},
    {"date": "2025-04-02", "label": "Liberation Day tariffs", "type": "policy",
     "note": "Reciprocal tariffs announced; S&P 500 -10% over 3-4 Apr, the largest two-day loss in its history."},
]

# ---------------------------------------------------------------------------
# Bank consensus (D batch follow-up, 2026-11-30) + proxy x banks combination.
#
# BANK_CONSENSUS: 14 US-cycle calls — the 8 global houses (Goldman Sachs,
# JPMorgan, Morgan Stanley, Bank of America, UBS, Citigroup, Deutsche Bank,
# BlackRock) plus Canada's Big Six (RBC, TD, BMO, Scotiabank, CIBC, National
# Bank). Each entry records the bank's own wording (short label), the quadrant
# it maps to, whether the call is a LATE-expansion one, the as-of date and
# the source publication. Quadrant mappings are the RESEARCHER'S inference
# from each bank's wording, NOT the bank's own label — "ambiguous" flags the
# entries where the bank used no cycle-phase label at all (Citi, BlackRock)
# or where the late-expansion reading is inferred (National Bank,
# Scotiabank). All 14 map to expansion; 9 of them (the 8 global houses +
# National Bank) are late-expansion, so the consensus label is Late expansion.
# Sources: workspace/research_notes/major-banks-macro-cycle-judgment-20261130-0650/report.md
# and workspace/research_notes/canadian-banks-macro-cycle-judgment-20261130-2050/report.md
# (both 30 Nov 2026; several figures rest on secondary reporting of
# paywalled notes — see the reports' "Could not verify" sections).
# Monthly check 2026-12-17: Dec FOMC/BoC reactions incorporated (see
# BANK_OUTLOOK_LAST_CHECKED). Quadrant unchanged for all 14 (expansion);
# Scotiabank flipped to late=True ("overheating"/excess demand, still inferred).
# Update this table monthly when new bank outlooks publish.
# ---------------------------------------------------------------------------
QUADRANT_ZH = {
    "recovery": "Recovery",
    "expansion": "Expansion",
    "stagflation": "Stagflation",
    "recession": "Recession",
    "divergent": "Divergent",
}

BANK_OUTLOOK_LAST_CHECKED = "2026-12-17"

BANK_CONSENSUS = [
    {"bank": "Goldman Sachs", "region": "US", "call": "Steady baseline, trimmed",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-14",
     "source": "Goldman Sachs Research note (14 Dec 2026, secondary reporting); Macro Outlook 2027 (12 Nov 2026)",
     "ambiguous": False, "note": "Dec: 2027 US GDP cut to 2.0% Q4/Q4, recession prob. 15%->20%; Fed peak 4.25-4.50% reached Jan 2027 (was Mar)."},
    {"bank": "JPMorgan", "region": "US", "call": "Extended expansion",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-02",
     "source": "JPMorgan Global Research, 2027 Year Ahead Outlook (2 Dec 2026); Private Bank/AM Nov 2026",
     "ambiguous": False, "note": None},
    {"bank": "Morgan Stanley", "region": "US", "call": "Resilient growth, reluctant disinflation",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-10",
     "source": "Morgan Stanley Research post-FOMC note (10 Dec 2026, secondary); 2027 US Economics Outlook (15 Nov 2026)",
     "ambiguous": False, "note": "Dec: Fed terminal raised 4.25-4.50% -> 4.75-5.00% (Jan/Mar/Apr hikes); GDP 2.5% unchanged."},
    {"bank": "Bank of America", "region": "US", "call": "Soft landing",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-01",
     "source": "BofA Global Research 2027 outlooks (1 Dec 2026); Hartnett soft landing",
     "ambiguous": False, "note": None},
    {"bank": "UBS", "region": "US", "call": "Resilience, sustained",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-11",
     "source": "UBS Global Wealth Management CIO update (10-11 Dec 2026); Year Ahead 2027 (18 Nov 2026)",
     "ambiguous": False, "note": "Dec: Fed terminal 4.50% -> 4.50-4.75% (Jan+Mar hikes); GDP 2.3% unrevised."},
    {"bank": "Citigroup", "region": "US", "call": "Moderating expansion",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-09",
     "source": "Citi Research, Outlook 2027 (3 Dec 2026); US outlook Hollenhorst & Clark (8/9 Dec 2026, secondary)",
     "ambiguous": True, "note": "No explicit cycle label; mapping inferred. Dec: final hike Jan 2027 to 4.25-4.50%, then 3 cuts to 3.50-3.75% end-2027; still only net-easing house."},
    {"bank": "Deutsche Bank", "region": "US", "call": "Resilient shape",
     "quadrant": "expansion", "late": True, "as_of": "2026-11-23",
     "source": "Deutsche Bank Research, World Outlook 2027 (23 Nov 2026)",
     "ambiguous": False, "note": "No new Dec outlook; Jan+Mar hikes to 4.625% reaffirmed 14 Dec 2026 (secondary)."},
    {"bank": "BlackRock", "region": "US", "call": "Scarcity and abundance",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-01",
     "source": "BlackRock Investment Institute, 2027 Global Investment Outlook (1 Dec 2026)",
     "ambiguous": True, "note": "No formal cycle label; mapping inferred. US GDP ~2.0% in 2027, core inflation <3%/>2%; no terminal-rate number published."},
    {"bank": "RBC", "region": "CA", "call": "Cautiously optimistic",
     "quadrant": "expansion", "late": False, "as_of": "2026-12-11",
     "source": "RBC Economics, Monthly Forecast Update (11 Dec 2026, upd. 16 Dec)",
     "ambiguous": False, "note": "Dec: Canada GDP 2027 1.7%->1.9%, US 2.4% unch.; BoC to 3.25% H1 2027; Fed peak 4.25-4.50% -> 4.50-4.75%."},
    {"bank": "TD", "region": "CA", "call": "Slightly above trend",
     "quadrant": "expansion", "late": False, "as_of": "2026-12-10",
     "source": "TD Economics, Quarterly Economic Forecast (10 Dec 2026); Dec forecast tables",
     "ambiguous": True, "note": "TD uses no recovery/late-expansion language; mapping inferred. Dec: Canada GDP 2027 1.7%, US 2.5%; BoC 2.75% hold, Fed peak 4.50-4.75% Q1 2027."},
    {"bank": "BMO", "region": "CA", "call": "Resilient, AI-driven",
     "quadrant": "expansion", "late": False, "as_of": "2026-12-15",
     "source": "BMO Economics outlook (15 Dec 2026, secondary reporting); Insights into 2027 (Nov 2026)",
     "ambiguous": True, "note": "No phase label; mapping inferred. Dec (secondary): BoC terminal 2.75% -> 3.00% (Apr 2027 hike), Canada GDP 2027 2.0% unch."},
    {"bank": "Scotiabank", "region": "CA", "call": "Too hot for comfort",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-10",
     "source": "Scotiabank Economics, Forecast: Too Hot for Comfort (10 Dec 2026)",
     "ambiguous": True, "note": "Late reading inferred from 'overheating'/excess-demand language; bank does not say 'late'. Dec: Canada GDP 2027 2.4%, US 2.4%; BoC to 3.50%, Fed to 4.75-5.00% by Q2 2027 (most hawkish)."},
    {"bank": "CIBC", "region": "CA", "call": "Slower growth, near full employment",
     "quadrant": "expansion", "late": False, "as_of": "2026-12-14",
     "source": "CIBC Capital Markets Economics, Week Ahead / In Focus (14 Dec 2026); Forecast Sep/Nov 2026 (GDP unrevised in Dec)",
     "ambiguous": True, "note": "Scenario-dispersion framing, not a cycle phase. Dec: BoC 2.75% hold through 2027 reaffirmed; Canada GDP 2027 1.6%, US 1.9% (no Dec revision)."},
    {"bank": "National Bank", "region": "CA", "call": "Well above potential / overheating",
     "quadrant": "expansion", "late": True, "as_of": "2026-12-11",
     "source": "National Bank, Monthly Economic Monitor Canada (forecast as of 11 Dec 2026); U.S. monitor (1 Dec 2026)",
     "ambiguous": True, "note": "Closest to late-expansion description, NBC does not use the term; mapping is inference. Dec: GDP unch. (Canada 1.8%, US 2.4%); BoC 3.00% Q2 2027, Fed peak 4.75% upper bound Q2-Q3."},
]


def bank_consensus():
    """Majority quadrant across the 14 US-cycle calls in BANK_CONSENSUS.
    Returns {quadrant, quadrant_zh, label, counts, late_count, total, banks}.
    Label rule: expansion + a late majority (> half of the expansion calls)
    reads as Late expansion."""
    counts = {}
    for b in BANK_CONSENSUS:
        counts[b["quadrant"]] = counts.get(b["quadrant"], 0) + 1
    quadrant = max(counts, key=lambda k: counts[k]) if counts else "expansion"
    total = len(BANK_CONSENSUS)
    late_count = sum(1 for b in BANK_CONSENSUS
                     if b["quadrant"] == quadrant and b.get("late"))
    label = QUADRANT_ZH.get(quadrant, quadrant)
    if quadrant == "expansion" and late_count * 2 > counts[quadrant]:
        label = "Late expansion"
    return {
        "quadrant": quadrant,
        "quadrant_zh": QUADRANT_ZH.get(quadrant, quadrant),
        "label": label,
        "counts": counts,
        "late_count": late_count,
        "last_checked": BANK_OUTLOOK_LAST_CHECKED,
        "total": total,
        "banks": [dict(b, quadrant_zh=QUADRANT_ZH.get(b["quadrant"], b["quadrant"]))
                  for b in BANK_CONSENSUS],
    }


def _blend_weights(w1, w2):
    return {k: round((w1[k] + w2[k]) / 2, 4) for k in FACTOR_KEYS}


def _blend_range(a, b):
    """Average the endpoints of two 'X–Y%' ranges; returns a 'X–Y%' string."""
    import re
    def _parse(s):
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*[–\-]\s*(\d+(?:\.\d+)?)\s*%", s or "")
        return (float(m.group(1)), float(m.group(2))) if m else None
    pa, pb = _parse(a), _parse(b)
    if pa is None or pb is None:
        return None
    def _fmt(x):
        return str(int(x)) if float(x).is_integer() else f"{x:.1f}"
    lo = (pa[0] + pb[0]) / 2
    hi = (pa[1] + pb[1]) / 2
    return f"{_fmt(lo)}–{_fmt(hi)}%"


def combine_regime(proxy):
    """Combine the proxy quadrant with the bank consensus (user-confirmed rule:
    Divergent means blended weights). proxy is classify_regime()'s dict. Returns the same
    shape plus the effective quadrant/display/weights/gold, proxy_quadrant,
    bank_consensus, agreement, weights_source and gold_regime.
    REGIME_OVERRIDE (inside classify_regime, source 'manual override') wins
    over both inputs; a proxy fallback keeps its own display."""
    consensus = bank_consensus()
    proxy_q = proxy["quadrant"]
    if proxy.get("source") == "manual override":
        return {**proxy,
                "gold": dict(GOLD_GUIDANCE[proxy_q]),
                "gold_regime": proxy_q,
                "proxy_quadrant": proxy_q,
                "bank_consensus": consensus,
                "agreement": None,
                "weights_source": "override"}
    if proxy_q == consensus["quadrant"]:
        return {**proxy,
                "gold": dict(GOLD_GUIDANCE[proxy_q]),
                "gold_regime": proxy_q,
                "proxy_quadrant": proxy_q,
                "bank_consensus": consensus,
                "agreement": True,
                "weights_source": "proxy"}
    # Disagreement: headline Divergent, 50/50 blended weights + blended gold ranges.
    blended_w = _blend_weights(REGIME_WEIGHTS[proxy_q], REGIME_WEIGHTS[consensus["quadrant"]])
    g1 = GOLD_GUIDANCE[proxy_q]
    g2 = GOLD_GUIDANCE[consensus["quadrant"]]
    blended_gold = {
        "etf": _blend_range(g1["etf"], g2["etf"]),
        "miners": _blend_range(g1["miners"], g2["miners"]),
    }
    return {**proxy,
            "quadrant": "divergent",
            "display": "Divergent",
            "weights": blended_w,
            "gold": blended_gold,
            "gold_regime": "blended",
            "proxy_quadrant": proxy_q,
            "bank_consensus": consensus,
            "agreement": False,
            "weights_source": "blended"}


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
# I batch: trailing Reddit hot set (satellite rows). A ticker stays in the
# set for HOT_SET_DAYS calendar days from the first day it appeared in the
# Reddit top 10 (ex-ETF). State lives in market_data.json ("reddit_hot_set"),
# read from the last committed file — same pattern as flows.history and the
# liquidity fallback.
HOT_SET_DAYS = 7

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
# Source tagging (2027-01-01 fix): Yahoo intermittently omits
# sharesOutstanding, and the totalAssets/navPrice fallback is a different
# definition (EEM: 752.4M vs ~488M), so subtracting across sources produced
# fake flows (EEM 5d +$14.9B). Snapshots are now [date, shares, source] with
# source "shares" or "aum_nav"; flows only compare same-source snapshots.
# Legacy 2-element snapshots have unknown source and are never compared.
# Guards: a >5% step between consecutive same-source snapshots, or a segment
# of >=4 identical values (stale Yahoo field, e.g. SPY/EWZ/GLD constant all
# Dec 2026), makes the window unavailable instead of showing a fake number.
FLOW_MAX_STEP = 0.05
FLOW_STALE_MIN_SNAPSHOTS = 4
FLOW_METHOD = ("Estimated from daily shares-outstanding snapshots (yfinance) x average close; "
               "same-source snapshots only, jump/stale-guarded, unavailable when the "
               "data cannot be trusted. NOT official flow data. Region signal sits "
               "alongside the regime call; it does not change individual stock scores.")


# ---------------------------------------------------------------------------
# Market liquidity (G batch, 2026-12-01). Display only; never a factor input,
# never feeds factor weights or the regime blend.
#
# Sources: FRED API v1 (free key via FRED_API_KEY env, 120 req/min) + yfinance
# VIX. Series verified against FRED before coding (2026-12-01):
#   BAMLH0A0HYM2  ICE BofA US High Yield Index OAS, daily, %
#   BAMLH0A3HYC   ICE BofA CCC & Lower US HY OAS, daily, % (scored from
#                 2026-12-18 by owner decision: 2023-12..2026-12 validation
#                 showed no lead over HY OAS (lag corr ~0), only amplitude,
#                 and CCC/HY have diverged since 2026-10; credit component
#                 = max(HY pts, CCC pts) so the tail can tighten the gauge
#                 without double-counting one credit signal)
#   SOFR          Secured Overnight Financing Rate, daily, % (New York Fed)
#   DTB3          3-Month Treasury Bill, secondary market, discount basis, daily, % (H.15)
#   WALCL         Federal Reserve total assets, weekly (Wednesday, H.4.1), $M
#   WTREGEN       Treasury General Account, weekly (Wednesday, H.4.1), $M
#   RRPONTSYD     Overnight reverse repurchase agreements, daily, $B
# TEDRATE (TED spread) is DISCONTINUED (last observation 2022-01-21; 3m USD
# LIBOR was removed from FRED 2022-01-31) — the funding leg uses the
# SOFR-minus-3m-T-bill spread instead, which FRED itself suggests as the
# SOFR-era successor. Net liquidity = WALCL - WTREGEN - RRPONTSYD x 1000
# (all in $M) — the standard formula; RRP is in $B, hence the x1000.
#
# Gauge: three 0/1/2 component scores (credit = max(HY, CCC) pts, funding,
# reserves), total 0-6 -> Loose (0-1) / Neutral
# (2-3) / Tight (4-6). Thresholds are INITIAL values, not validated: FRED
# serves only a trailing ~3 years of the ICE BofA series (since April 2026),
# so percentile history is too short to calibrate from; the levels below are
# set from the series' recent range and long-run average (HY OAS long-run
# average ~5.2%; 2025 range 2.59-4.61%; SOFR-DTB3 spiked above +3pp in the
# Sep 2019 repo stress). Revisit after a year of history accumulates.
# VIX is shown for context only and is NOT scored.
# ---------------------------------------------------------------------------
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_TIMEOUT_S = 30
FRED_LOOKBACK_DAYS = 90
LIQ_GAUGE_MAX = 6
LIQ_METHOD = ("FRED daily/weekly series (free API key); funding spread = SOFR - 3m T-bill; "
              "net liquidity = Fed assets - TGA - ON RRP; gauge = credit "
              "(max of HY/CCC OAS points) + funding + reserves, each 0/1/2 (max 6). Display only — never a factor input, never feeds "
              "factor weights or the regime blend. Thresholds are initial values, not validated.")
LIQ_SOURCE = "Federal Reserve Bank of St. Louis, FRED; ICE BofA data via FRED"
LIQ_ICE_NOTICE = ("ICE BofA index data (c) ICE Data Indices, LLC — provided for internal use only; "
                  "reproduction requires prior written permission of ICE Data Indices. See README.")
# (low, high) cut points: value < low -> 0; low <= value <= high -> 1; value > high -> 2.
LIQ_THRESHOLDS = {
    "hy_oas_pct": (3.0, 5.0),
    # CCC OAS bands (initial, unvalidated; 2023-12..2026-12
    # median ~9.1%, p90 ~10.6%): <9 Low, 9-12 Elevated, >12 High.
    "ccc_oas_pct": (9.0, 12.0),
    "funding_spread_pp": (0.25, 0.75),
    # Net-liquidity 4-week change, $B: > 0 -> 0; -100..0 -> 1; < -100 -> 2.
    "net_liquidity_4w_usd_b": (0.0, -100.0),
}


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


def _flows_entry(entry):
    """Normalize a history entry to (date, shares, source) or None.

    Legacy [date, shares] entries get source None (unknown definition) and
    are excluded from flow comparisons.
    """
    if not isinstance(entry, (list, tuple)) or len(entry) not in (2, 3):
        return None
    shares = safe_float(entry[1])
    if shares is None or shares <= 0 or not isinstance(entry[0], str):
        return None
    source = entry[2] if len(entry) == 3 and entry[2] in ("shares", "aum_nav") else None
    return (entry[0], shares, source)


def _flows_base_snapshot(hist_list, snap_date, offset_days, source):
    """Latest same-source snapshot dated <= snap_date - offset_days, or None.

    The base must also be no more than 4 days older than the target date, so
    a sparse same-source series cannot silently stretch the window.
    """
    try:
        target_dt = datetime.strptime(snap_date, "%Y-%m-%d") - timedelta(days=offset_days)
    except (TypeError, ValueError):
        return None
    target = target_dt.strftime("%Y-%m-%d")
    earliest = (target_dt - timedelta(days=4)).strftime("%Y-%m-%d")
    base = None
    for entry in hist_list:
        norm = _flows_entry(entry)
        if norm is None or norm[2] != source:
            continue
        if norm[0] <= target:
            base = norm
        else:
            break
    if base is None or base[0] < earliest:
        return None
    return base


def _flows_window_trusted(hist_list, base_date, snap_date, source):
    """False if the same-source segment base_date..snap_date looks polluted:
    a >FLOW_MAX_STEP jump between consecutive snapshots (definition switch
    or bad Yahoo value), or >=FLOW_STALE_MIN_SNAPSHOTS identical values
    (stale field masquerading as zero flow)."""
    segment = [norm for norm in (_flows_entry(e) for e in hist_list)
               if norm is not None and norm[2] == source
               and base_date <= norm[0] <= snap_date]
    if len(segment) < 2:
        return False
    if (len(segment) >= FLOW_STALE_MIN_SNAPSHOTS
            and len({norm[1] for norm in segment}) == 1):
        return False
    for prev, cur in zip(segment, segment[1:]):
        if abs(cur[1] / prev[1] - 1.0) > FLOW_MAX_STEP:
            return False
    return True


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
        shares_source = None
        closes = None
        try:
            info = yf.Ticker(etf).info or {}
            shares = safe_float(info.get("sharesOutstanding"))
            if shares is not None:
                shares_source = "shares"
            else:
                # Yahoo omits sharesOutstanding for some ETFs (IEUR, INDA);
                # derive it from total assets / NAV per share (documented
                # approximation — AUM / NAV ~= shares outstanding for an ETF).
                # Tagged "aum_nav": a different definition, never subtracted
                # against "shares" snapshots.
                nav = safe_float(info.get("navPrice"))
                assets = safe_float(info.get("totalAssets"))
                if nav and assets:
                    shares = assets / nav
                    shares_source = "aum_nav"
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
                     if _flows_entry(x) is not None]
        hist_list.sort(key=lambda x: x[0])
        if shares is not None:
            entry = [snap_date, shares, shares_source]
            if hist_list and hist_list[-1][0] == snap_date:
                hist_list[-1] = entry  # same-day rerun: refresh, don't duplicate
            else:
                hist_list.append(entry)
        try:
            cutoff = (datetime.strptime(snap_date, "%Y-%m-%d") - timedelta(days=FLOW_HISTORY_DAYS)).strftime("%Y-%m-%d")
            hist_list = [x for x in hist_list if x[0] >= cutoff]
        except (TypeError, ValueError):
            hist_list = hist_list[-FLOW_HISTORY_DAYS:]
        history[etf] = hist_list

        row = {"region": reg["region"], "etf": etf, "name": reg["name"],
               "shares": shares, "shares_source": shares_source,
               "flow_5d_usd": None, "flow_30d_usd": None,
               "signal_5d": None, "signal_30d": None,
               "shares_5d_ago": None, "shares_30d_ago": None}
        if shares is not None and closes is not None and not closes.empty:
            for offset, n_tail, flow_key, sig_key, sh_key in (
                    (FLOW_5D_OFFSET_DAYS, 5, "flow_5d_usd", "signal_5d", "shares_5d_ago"),
                    (FLOW_30D_OFFSET_DAYS, 21, "flow_30d_usd", "signal_30d", "shares_30d_ago")):
                base = _flows_base_snapshot(hist_list, snap_date, offset, shares_source)
                if base is None:
                    continue
                if not _flows_window_trusted(hist_list, base[0], snap_date, shares_source):
                    continue
                base_shares = base[1]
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
        note = ("Flows are estimated from same-source shares-outstanding snapshots; "
                "windows with definition switches, >5% jumps or stale constant "
                "values are shown unavailable rather than as fake flows.")
    elif any_shares:
        status = "collecting"
        note = ("Collecting source-tagged shares-outstanding snapshots — flows "
                "appear once enough same-source history exists (~5 trading days "
                "for 5d, ~30 days for 30d) and pass jump/stale guards.")
    else:
        status = "unavailable"
        note = "No shares-outstanding data for any region ETF this run."
    return {"status": status, "note": note, "method": FLOW_METHOD,
            "as_of": snap_date, "regions": rows, "history": history}


def _fred_observations(series_id, api_key, start, limit):
    """One FRED series/observations call. Returns [(date, value)] newest
    first, skipping '.' (no observation) rows. Raises on API error."""
    params = {"series_id": series_id, "api_key": api_key,
              "file_type": "json", "observation_start": start,
              "sort_order": "desc", "limit": str(limit)}
    url = FRED_API_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "quant-dashboard/1.0"})
    with urllib.request.urlopen(req, timeout=FRED_TIMEOUT_S) as resp:
        data = json.load(resp)
    if isinstance(data, dict) and data.get("error_message"):
        raise ValueError(f"FRED {series_id}: {data['error_message']}")
    out = []
    for row in (data.get("observations") or []):
        raw = row.get("value")
        if raw in (None, ".", ""):
            continue
        try:
            out.append((row.get("date"), float(raw)))
        except (TypeError, ValueError):
            continue
    return out


def _liq_points(value, low, high):
    """0/1/2 score from fixed level thresholds. None in -> None out."""
    if value is None:
        return None
    if value < low:
        return 0
    if value <= high:
        return 1
    return 2


def _liq_points_reserves(change_4w_usd_b):
    """Net-liquidity 4-week change: growing -> 0; down up to $100B -> 1;
    down more than $100B -> 2. None in -> None out."""
    if change_4w_usd_b is None:
        return None
    if change_4w_usd_b > 0:
        return 0
    if change_4w_usd_b >= -100.0:
        return 1
    return 2


def _liq_gauge(total_points):
    if total_points is None:
        return None
    if total_points <= 1:
        return "Loose"
    if total_points <= 3:
        return "Neutral"
    return "Tight"


def _weekly_net_liquidity(walcl, wtregen, rrp):
    """Weekly (Wednesday) net liquidity from 60-90d of observations.
    walcl / wtregen: [(date, $M)] newest first (weekly, H.4.1 Wednesdays);
    rrp: [(date, $B)] newest first (daily). RRP is taken on the same
    Wednesday, else the latest observation on or before it.
    Returns [(wed_date, net_usd_m, walcl_usd_m, wtregen_usd_m, rrp_usd_b)]
    newest first."""
    rrp_sorted = sorted(rrp)
    wtregen_by_date = dict(wtregen)
    out = []
    for date, w in walcl:
        t = wtregen_by_date.get(date)
        if t is None:
            continue
        r = None
        for d, v in rrp_sorted:
            if d <= date:
                r = v
            else:
                break
        if r is None:
            continue
        out.append((date, w - t - r * 1000.0, w, t, r))
    return out


def _liquidity_stale(prev, note):
    """Fallback: previous committed liquidity block, marked stale; or an
    empty unavailable block when there is no previous block."""
    if isinstance(prev, dict) and prev.get("series"):
        out = dict(prev)
        out["status"] = "stale"
        out["note"] = note
        # Never republish a withheld OAS level from an older block.
        for _k in ("hy_oas", "ccc_oas"):
            _v = (out.get("series") or {}).get(_k)
            if isinstance(_v, dict) and _v.get("value") is not None:
                _v = dict(_v)
                _v["value"] = None
                _v["level_withheld"] = True
                out["series"] = dict(out["series"])
                out["series"][_k] = _v
        # Scrub an old-style reason that printed the OAS level.
        if isinstance(out.get("gauge_reason"), str):
            out["gauge_reason"] = re.sub(
                r"HY OAS [\d.]+% ", "HY OAS ", out["gauge_reason"])
        return out
    return {"status": "unavailable", "as_of": None, "gauge": None,
            "gauge_points": None, "gauge_max": LIQ_GAUGE_MAX,
            "gauge_reason": None, "series": {}, "history": [],
            "method": LIQ_METHOD, "source": LIQ_SOURCE,
            "ice_notice": LIQ_ICE_NOTICE, "note": note,
            "thresholds": {k: list(v) for k, v in LIQ_THRESHOLDS.items()}}


def _fetch_vix():
    """VIX last close via yfinance (^VIX). Display only, not scored.
    Returns (value, date) or (None, None). Never raises."""
    try:
        hist = yf.Ticker("^VIX").history(period="5d")
        if hist is None or hist.empty:
            return None, None
        closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if closes.empty:
            return None, None
        date = closes.index[-1]
        date = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)[:10]
        return safe_float(closes.iloc[-1]), date
    except Exception as e:  # noqa: BLE001
        print(f"[warn] liquidity VIX failed: {e}")
        return None, None


def build_liquidity(as_of):
    """Market liquidity panel (G batch). Display only; never raises.

    FRED (free key via FRED_API_KEY) + yfinance VIX. On a missing key or a
    failed FRED fetch, falls back to the previous committed liquidity block
    (marked stale); the daily run never fails over liquidity."""
    prev = {}
    try:
        with open("data/market_data.json", encoding="utf-8") as f:
            prev = json.load(f).get("liquidity") or {}
    except Exception:  # noqa: BLE001
        prev = {}
    if not isinstance(prev, dict):
        prev = {}

    api_key = os.environ.get("FRED_API_KEY") or ""
    if not api_key:
        return _liquidity_stale(
            prev,
            "FRED_API_KEY is not set — add it as a repo secret (see README). "
            + ("Showing last-known values." if prev.get("series")
               else "No liquidity data yet."))
    start = (datetime.now(timezone.utc)
             - timedelta(days=FRED_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    try:
        hy = _fred_observations("BAMLH0A0HYM2", api_key, start, 10)
        ccc = _fred_observations("BAMLH0A3HYC", api_key, start, 10)
        sofr = _fred_observations("SOFR", api_key, start, 10)
        dtb3 = _fred_observations("DTB3", api_key, start, 10)
        walcl = _fred_observations("WALCL", api_key, start, 20)
        wtregen = _fred_observations("WTREGEN", api_key, start, 20)
        rrp = _fred_observations("RRPONTSYD", api_key, start, 90)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] liquidity FRED fetch failed: {e}")
        return _liquidity_stale(
            prev,
            f"FRED fetch failed ({e}); showing last-known values."
            if prev.get("series") else f"FRED fetch failed ({e}).")

    hy_v = hy[0][1] if hy else None
    hy_d = hy[0][0] if hy else None
    ccc_v = ccc[0][1] if ccc else None
    ccc_d = ccc[0][0] if ccc else None
    sofr_v = sofr[0][1] if sofr else None
    sofr_d = sofr[0][0] if sofr else None
    dtb3_v = dtb3[0][1] if dtb3 else None
    dtb3_d = dtb3[0][0] if dtb3 else None
    funding_v = (sofr_v - dtb3_v) if (sofr_v is not None and dtb3_v is not None) else None
    funding_d = min(d for d in (sofr_d, dtb3_d) if d) if (sofr_d or dtb3_d) else None

    weekly = _weekly_net_liquidity(walcl, wtregen, rrp)
    net = weekly[0] if weekly else None
    change_4w_m = None
    if weekly and len(weekly) >= 5:
        change_4w_m = weekly[0][1] - weekly[4][1]
    change_4w_b = (change_4w_m / 1000.0) if change_4w_m is not None else None

    hy_pts = _liq_points(hy_v, *LIQ_THRESHOLDS["hy_oas_pct"])
    ccc_pts = _liq_points(ccc_v, *LIQ_THRESHOLDS["ccc_oas_pct"])
    # Credit component: worst of HY/CCC (no double-count); either alone if
    # the other series is missing this run.
    credit_pts = max((p for p in (hy_pts, ccc_pts) if p is not None), default=None)
    fund_pts = _liq_points(funding_v, *LIQ_THRESHOLDS["funding_spread_pp"])
    res_pts = _liq_points_reserves(change_4w_b)
    points = [credit_pts, fund_pts, res_pts]
    if all(p is not None for p in points):
        total = sum(points)
        gauge = _liq_gauge(total)
        status = "ok"
    else:
        total = None
        gauge = None
        status = "partial"
    vix_v, vix_d = _fetch_vix()

    def _fmt_pct(v):
        return f"{v:.2f}%" if v is not None else "n/a"

    if gauge is not None:
        # ICE licensing (decided 2026-12-01): the OAS level is never
        # published — the reason carries points only, no value.
        ccc_txt = ("n/a" if ccc_pts is None else
                   f"{ccc_pts} pt"
                   + (", diverges from HY" if ccc_pts != hy_pts else ""))
        reason = (f"credit {credit_pts} pt = max(HY OAS {hy_pts} pt, "
                  f"CCC OAS {ccc_txt}); "
                  f"funding spread {funding_v:+.2f}pp ({fund_pts} pt); "
                  f"net liquidity {change_4w_b:+.1f}B over 4 weeks ({res_pts} pt).")
    else:
        missing = [n for n, p in (("credit OAS", credit_pts), ("funding spread", fund_pts),
                                  ("net liquidity trend", res_pts)) if p is None]
        reason = f"Gauge not computed — missing: {', '.join(missing)}."
    note = ("Thresholds are initial values, not validated (see README). "
            "Net liquidity is a derived estimate, not an official Fed series.")
    if status == "partial":
        note = "Partial data this run — " + reason + " " + note

    series = {
        # ICE licensing (decided 2026-12-01): the OAS end-of-day level is
        # withheld from the published JSON — gauge points only. The fetch
        # above still reads the series to compute the points.
        "hy_oas": {"label": "ICE BofA US High Yield OAS",
                   "series_id": "BAMLH0A0HYM2",
                   "value": None, "level_withheld": True,
                   "date": hy_d, "points": hy_pts},
        "ccc_oas": {"label": "ICE BofA CCC & Lower US High Yield OAS",
                    "series_id": "BAMLH0A3HYC",
                    "value": None, "level_withheld": True,
                    "date": ccc_d, "points": ccc_pts,
                    "scored": True,
                    "diverges_from_hy": (ccc_pts is not None and hy_pts is not None
                                         and ccc_pts != hy_pts)},
        "funding_spread": {"label": "SOFR minus 3-month T-bill",
                           "series_ids": ["SOFR", "DTB3"],
                           "value": round(funding_v, 2) if funding_v is not None else None,
                           "unit": "pp", "date": funding_d, "points": fund_pts,
                           "components": {
                               "sofr": {"value": sofr_v, "date": sofr_d},
                               "dtb3": {"value": dtb3_v, "date": dtb3_d}}},
        "net_liquidity": {"label": "Fed net liquidity (WALCL - WTREGEN - RRPONTSYD)",
                          "value_usd_m": round(net[1], 1) if net else None,
                          "value_usd_t": round(net[1] / 1e6, 2) if net else None,
                          "unit": "$M", "date": net[0] if net else None,
                          "change_4w_usd_m": round(change_4w_m, 1) if change_4w_m is not None else None,
                          "change_4w_usd_b": round(change_4w_b, 1) if change_4w_b is not None else None,
                          "points": res_pts,
                          "components": {
                              "walcl_usd_m": net[2] if net else None,
                              "wtregen_usd_m": net[3] if net else None,
                              "rrp_usd_b": net[4] if net else None}},
        "vix": {"label": "CBOE Volatility Index", "ticker": "^VIX",
                "value": vix_v, "date": vix_d},
    }
    history = [[d, round(n, 1)] for d, n, _, _, _ in weekly[:12]]
    return {"status": status,
            "as_of": net[0] if net else (as_of or None),
            "gauge": gauge, "gauge_points": total, "gauge_max": LIQ_GAUGE_MAX,
            "gauge_reason": reason,
            "method": LIQ_METHOD, "source": LIQ_SOURCE,
            "ice_notice": LIQ_ICE_NOTICE,
            "series": series, "history": history,
            "thresholds": {k: list(v) for k, v in LIQ_THRESHOLDS.items()},
            "note": note}


# ---------------------------------------------------------------------------
# Inflection points — two tiers (D batch, 2026-11-30). Display only; never a
# factor input.
#
# Tier 1 — broad scan over every stock in the universe. A ticker flags when
# BOTH hold on the latest quarter (yfinance quarterly_financials):
#   accelerating: latest-quarter revenue YoY growth > last fiscal year's
#     annual revenue growth (and > 0)
#   margin_expanding: latest-quarter operating margin > year-ago operating
#     margin
# A flag is a CANDIDATE, not a verdict: a cyclical upswing (e.g. a miner in
# a commodity rally) trips the same two conditions. Missing data => status
# "insufficient", signal false; fetch failure => "unavailable". Nothing is
# fabricated or imputed. The year-ago quarter is matched by DATE (latest
# quarter-end minus ~365 days, tolerance 60 days), not by position — yfinance
# quarterly rows contain NaN gaps (e.g. AMZN 2026-06-30 revenue is blank),
# so positional indexing would compare the wrong quarters.
# Rate-limit safety: per-ticker quarterly snapshots {rev_t, rev_t4, oi_t,
# oi_t4, rev_growth_prev, as_of, q_end} are cached inside market_data.json
# under "quarterly" (the file the workflow already commits — same pattern
# as flows.history) and carried forward while as_of is < 7 days old; only
# stale tickers are refetched, with a 0.4s pause between uncached yfinance
# calls. Quarterly data only changes after earnings, so a weekly refresh
# cadence is enough. Banks (e.g. RY.TO) report no quarterly Operating
# Income row in yfinance — they come back "insufficient" by design.
# "Latest" means the most recent column with a reported Total Revenue
# (Dec 1, 2026 fix: NVDA/WMT/AMAT carry an empty latest-quarter stub
# column, so cols[0] is not reliably the latest reported quarter); the
# year-ago match likewise only considers revenue-bearing columns.
#
# Tier 2 — SOTP deep dive on a curated watchlist (SEGMENTS, hand-maintained
# from 10-K / 10-Q / earnings releases; update after earnings — see README).
# SOTP: segment_value = segment revenue (TTM, $B) x segment EV/Sales;
# rest_value = (total revenue - segment revenue) x rest EV/Sales;
# implied EV = segment_value + rest_value; current EV = market cap +
# total debt - cash (yfinance info, today). Multiples are ASSUMPTIONS, not
# facts — the discount moves with them. Segment figures are TTM to the
# latest reported quarter (M batch, Dec 2026; see each row's as_of).
# ---------------------------------------------------------------------------
QUARTERLY_CACHE_DAYS = 7
QUARTERLY_SLEEP_S = 0.4
INFLECTION_TOP_N = 15
SOTP_SLEEP_S = 0.4

# Segment figures are TTM ($B, fractions for growth). Every figure traces
# to the filing named in "source"; seg_oi is None where the company
# does not disclose segment operating income (never estimated). Multiples
# are assumptions — see "multiple_basis" per name and README.
SEGMENTS = {
    # M batch (Dec 2026): TTM to latest reported quarter (Sep 2026 for most;
    # ORCL Aug 2026). Growth = latest-quarter YoY unless noted. Multiples
    # re-underwritten Dec 2026 against then-current peer EV/Sales (SaaS
    # de-rated: CRM ~3.9x, ADBE ~3.3x, DDOG ~13.8x, SNOW ~17x; WMT/COST
    # ~1.4-1.6x; NU ~5.4x; CPNG ~0.8x) — see multiple_basis per name.
    "AMZN": {
        "name": "Amazon.com", "segment": "AWS",
        "total_rev": 797.46, "total_oi": 104.37,
        "seg_rev": 161.38, "seg_oi": 61.02,
        "seg_growth": 0.393, "co_growth": 0.121,
        "seg_multiple": 10.0, "rest_multiple": 2.5,
        "as_of": "TTM to 30 Sep 2026",
        "source": "Amazon FY2025 10-K + Q3 2026 10-Q (filed 30 Oct 2026)",
        "multiple_basis": "AWS 37.8% TTM margin, +39% latest-qtr growth; hyperscaler cloud at 10x (below SNOW/DDOG teens, scale discount). Rest = retail + advertising: WMT/COST ~1.4-1.6x plus high-margin ads mix -> 2.5x (was 8x/2x on FY2024)",
        "note": "Growth = Q3 2026 YoY. AWS is 58% of TTM operating income on 20% of revenue.",
    },
    "GOOGL": {
        "name": "Alphabet", "segment": "Google Cloud",
        "total_rev": 471.10, "total_oi": 156.98,
        "seg_rev": 93.17, "seg_oi": 31.85,
        "seg_growth": 1.026, "co_growth": 0.247,
        "seg_multiple": 10.0, "rest_multiple": 7.0,
        "as_of": "TTM to 30 Sep 2026",
        "source": "Alphabet FY2025 10-K + Q3 2026 10-Q (filed 29 Oct 2026)",
        "multiple_basis": "Cloud margin 14% (FY2024) -> 34.2% TTM, Q3 rev +103% YoY: old 8x margin discount no longer applies -> 10x. Rest (Search/YouTube ads, ~40% margin) vs META ~7x EV/S -> 7x (was 8x/6x)",
        "note": "Growth = Q3 2026 YoY. Cloud revenue now includes TPU system (hardware) sales per 10-Q segment note — part of the doubling is hardware, not pure cloud services.",
    },
    "MSFT": {
        "name": "Microsoft", "segment": "Azure",
        "total_rev": 346.45, "total_oi": 163.19,
        "seg_rev": 112.72, "seg_oi": None,
        "seg_growth": 0.482, "co_growth": 0.188,
        "seg_multiple": 12.0, "rest_multiple": 8.0,
        "as_of": "TTM to 30 Sep 2026 (Q1 FY2027)",
        "source": "Microsoft FY2026 10-K + Q1 FY2027 10-Q (filed 28 Oct 2026); segment recast 8-K 28 Oct 2026",
        "multiple_basis": "Azure +48% latest-qtr growth, hyperscaler leader -> 12x. Rest (M365/Windows/LinkedIn/gaming, high-margin recurring) -> 8x, below MSFT's own ~10x EV/S (was Intelligent Cloud 10x/6x on FY2024)",
        "note": "Intelligent Cloud was discontinued as a segment from FY2027 (recast into Agents and Infra / Devices and Consumer); Azure revenue is now disclosed in dollars and used as the growth engine. Azure OI is not disclosed — status is revenue-basis.",
    },
    "AAPL": {
        "name": "Apple", "segment": "Services",
        "total_rev": 478.83, "total_oi": 158.06,
        "seg_rev": 123.30, "seg_oi": None,
        "seg_growth": 0.098, "co_growth": 0.117,
        "seg_multiple": 12.0, "rest_multiple": 4.0,
        "as_of": "FY2026 (ended 26 Sep 2026)",
        "source": "Apple Form 10-K FY2026 (filed 3 Nov 2026)",
        "multiple_basis": "Services recurring, 76.2% gross margin, +13% FY growth -> 12x (above de-rated SaaS comps CRM/ADBE, justified by margin + installed base). Hardware rest at 4x premium-hardware (was 10x/3x)",
        "note": "Apple reports segments by geography — Services OI not disclosed. Services gross profit $93.94B (76.2% gross margin), 40% of total gross profit on 26% of sales. Growth = Q4 FY2026 YoY (FY: Services +13.0%, total +15.1%); Services now grows slower than hardware, hence Not yet.",
    },
    "META": {
        "name": "Meta Platforms", "segment": "Reality Labs",
        "total_rev": 241.60, "total_oi": 79.38,
        "seg_rev": 2.23, "seg_oi": -18.80,
        "seg_growth": -0.057, "co_growth": 0.261,
        "seg_multiple": 1.0, "rest_multiple": 7.5,
        "as_of": "TTM to 30 Sep 2026",
        "source": "Meta FY2025 10-K + Q3 2026 10-Q (filed 22 Oct 2026)",
        "multiple_basis": "RL still loss-making (-$18.8B TTM OI), revenue shrinking -> 1x kept. Family of Apps ads +26% growth, ~41% margin incl. legal charge -> 7.5x, near META's own ~7x EV/S (was 1x/6x)",
        "note": "Reality Labs is a drag, not a growth engine. FoA TTM revenue $239.37B, OI $98.18B (includes $11.89B 9M 2026 legal-settlement charge, as reported). Growth = Q3 2026 YoY.",
    },
    "BABA": {
        "name": "Alibaba", "segment": "AI Cloud and Compute Services",
        "total_rev": 159.40, "total_oi": 8.07,
        "seg_rev": 28.98, "seg_oi": None,
        "seg_growth": 0.437, "co_growth": 0.056,
        "seg_multiple": 6.0, "rest_multiple": 2.0,
        "as_of": "TTM to 30 Sep 2026 (Q2 FY2027)",
        "source": "Alibaba FY2026 results + Sep-2026 quarter/H1 FY2027 release (19 Nov 2026); RMB converted at 6.7045/USD (30 Sep 2026 H.10)",
        "multiple_basis": "Cloud adj. EBITA margin ~11%, TTM growth +44% (Sep qtr +53%) -> 6x (was 5x when growth was +2.8%). China e-commerce rest -> 2x kept (JD/PDD de-rated, China discount)",
        "note": "Segment renamed Jun 2026 (Cloud Intelligence Group + T-Head); Dec-25/Mar-26 quarters not recast, so TTM segment revenue is mixed-scope (T-Head external revenue minimal, ~RMB0.1B scale). Adj. EBITA TTM $3.31B (non-GAAP) — not used as OI. Growth = TTM vs prior TTM. Current EV unavailable: Yahoo mixed-currency cash/debt.",
    },
    "ORCL": {
        "name": "Oracle", "segment": "Cloud Services (IaaS + SaaS)",
        "total_rev": 71.78, "total_oi": 23.06,
        "seg_rev": 38.41, "seg_oi": None,
        "seg_growth": 0.615, "co_growth": 0.296,
        "seg_multiple": 9.0, "rest_multiple": 4.0,
        "as_of": "TTM to 31 Aug 2026 (Q1 FY2027)",
        "source": "Oracle FY2026 10-K (filed 22 Jun 2026) + Q1 FY2027 10-Q (filed 11 Sep 2026)",
        "multiple_basis": "Cloud +62% latest-qtr growth (IaaS +121%, SaaS +10%) -> 9x blended hyperscaler/SaaS. Rest (licence support recurring + hardware/services) -> 4x kept (was 8x/4x)",
        "note": "Growth = Q1 FY2027 YoY. Cloud is now 54% of TTM revenue (IaaS $22.14B + SaaS $16.27B). Segment OI not disclosed for the sub-line; ASC 280 segment margin excludes R&D/G&A, not comparable to consolidated OI.",
    },
    "SHOP": {
        "name": "Shopify", "segment": "Subscription Solutions",
        "total_rev": 14.17, "total_oi": 2.07,
        "seg_rev": 3.17, "seg_oi": None,
        "seg_growth": 0.196, "co_growth": 0.316,
        "seg_multiple": 10.0, "rest_multiple": 5.0,
        "as_of": "TTM to 30 Sep 2026",
        "source": "Shopify FY2025 10-K + Q3 2026 10-Q (filed 3 Nov 2026)",
        "multiple_basis": "Subscription ~80% gross margin but growth slowed to +20% and SaaS comps de-rated (CRM ~3.9x, ADBE ~3.3x; DDOG ~13.8x) -> 10x (was 12x). Merchant Solutions (payments, faster growth) -> 5x (was 4x)",
        "note": "Single operating segment — Subscription OI not disclosed; subscription gross profit $2.53B TTM (~80% margin). Growth = Q3 2026 YoY; subscription now grows slower than Merchant Solutions, hence Not yet.",
    },
    "SE": {
        "name": "Sea Ltd", "segment": "E-commerce (Shopee)",
        "total_rev": 30.32, "total_oi": 2.47,
        "seg_rev": 21.75, "seg_oi": 0.58,
        "seg_growth": 0.413, "co_growth": 0.434,
        "seg_multiple": 1.5, "rest_multiple": 3.5,
        "as_of": "TTM to 30 Sep 2026",
        "source": "Sea Ltd quarterly releases Q4 2025-Q3 2026 (Q3 reported 10 Nov 2026)",
        "multiple_basis": "Shopee +41% growth but only 2.6% OI margin; e-commerce comps CPNG ~0.8x, MELI ~2.2x total -> 1.5x (was 3x). Rest = Garena (high margin) + DFS fintech -> 3.5x (was 5x); SE's own EV/S is ~1.3x, so even these leave a large positive discount — market prices in more risk than the parts math",
        "note": "Shopee segment OI $0.58B TTM (adj. EBITDA $0.95B). Growth = Q3 2026 YoY (TTM vs prior TTM: Shopee ~+43%, total +44%).",
    },
    "MELI": {
        "name": "MercadoLibre", "segment": "Fintech (Mercado Pago)",
        "total_rev": 38.52, "total_oi": 2.86,
        "seg_rev": 16.77, "seg_oi": None,
        "seg_growth": 0.425, "co_growth": 0.451,
        "seg_multiple": 4.0, "rest_multiple": 2.5,
        "as_of": "TTM to 30 Sep 2026",
        "source": "MercadoLibre FY2025 10-K + Q3 2026 10-Q (reported 4 Nov 2026)",
        "multiple_basis": "Fintech +43% growth, credit-led; NU ~5.4x but MELI fintech carries credit risk and group OI margin is falling -> 4x (was 6x). Commerce rest -> 2.5x (was 4x); MELI's own EV/S ~2.2x",
        "note": "Reportable segments are geographic; Fintech OI not disclosed. Growth = Q3 2026 YoY (TTM: fintech +48%, total +47%). TTM operating income $2.86B is down vs prior TTM despite +47% revenue.",
    },
}

SOTP_METHOD = ("SOTP: segment revenue (TTM, $B) x segment EV/Sales + rest revenue x "
               "rest EV/Sales = implied EV; current EV = market cap + total debt - "
               "cash (yfinance info, today). Multiples are assumptions, not facts.")
SOTP_NOTE = ("Segment figures are TTM to the latest reported quarter as of Dec 2026 "
             "(M batch; fiscal calendars differ per name — see each row's as_of). "
             "Multiples re-underwritten Dec 2026. Display only; not a factor input, "
             "not a target price. "
             "Current EV is nulled when Yahoo's reported cash exceeds market cap — "
             "that means cash/debt are in local currency, not USD (BABA).")


def _sotp_status(seg_rev_share, seg_oi_share, seg_growth, co_growth,
                 seg_margin, co_margin, seg_oi):
    """Status for one SOTP row. Thresholds are documented in README.
    Loss-making segment: a small money-losing side bet is a drag; a large
    one whose profit is not yet confirmed is judged on the revenue fallback.
    """
    if seg_oi is not None and seg_oi < 0:
        if seg_rev_share is not None and seg_rev_share < 0.15:
            return "Drag"
        if (seg_rev_share is not None and seg_rev_share >= 0.15
                and seg_growth is not None and co_growth is not None
                and seg_growth > co_growth):
            return "Approaching (revenue basis)"
        return "Not yet"
    if seg_oi_share is not None and seg_oi_share > 0:
        if (seg_oi_share > 0.50
                and seg_rev_share is not None and seg_rev_share > 0.15
                and seg_growth is not None and co_growth is not None
                and seg_growth > co_growth):
            return "Inflected"
        if 0.30 <= seg_oi_share <= 0.50:
            return "Approaching"
        return "Not yet"
    if (seg_rev_share is not None and seg_rev_share > 0.25
            and seg_growth is not None and co_growth is not None
            and seg_growth > co_growth
            and seg_margin is not None and co_margin is not None
            and seg_margin > co_margin):
        return "Inflected (revenue basis)"
    if (seg_rev_share is not None and seg_rev_share >= 0.15
            and seg_growth is not None and co_growth is not None
            and seg_growth > co_growth):
        return "Approaching (revenue basis)"
    return "Not yet"


def _quarterly_snapshot(ticker):
    """Latest + year-ago quarter revenue/OI and last fiscal-year revenue growth.
    Returns {rev_t, rev_t4, oi_t, oi_t4, rev_growth_prev, as_of, q_end} with
    None where a value is missing, or None when the quarterly data itself is
    unusable (fetch failure / no Total Revenue row). Never raises."""
    try:
        t = yf.Ticker(ticker)
        q = t.quarterly_financials
        if q is None or getattr(q, "empty", True):
            return None
        # Yahoo renamed the revenue row "Total Revenue" -> "Operating
        # Revenue" (seen Dec 11, 2026; quality v2 already accepts both).
        rev_label = next((k for k in ("Total Revenue", "Operating Revenue")
                          if k in q.index), None)
        if rev_label is None:
            return None
        raw_cols = list(q.columns)
        cols = [pd.Timestamp(c) for c in raw_cols]
        if len(cols) < 2:
            return None

        def _cell(row_label, raw_col):
            try:
                v = q.loc[row_label, raw_col]
            except Exception:
                return None
            try:
                if pd.isna(v):
                    return None
            except Exception:
                pass
            return safe_float(v)

        # Latest = most recent column with a reported Total Revenue (Dec 1,
        # 2026: NVDA/WMT/AMAT carry an empty latest-quarter stub column —
        # the quarter has ended but Yahoo has not populated the revenue
        # cell — and the stub appears/disappears between responses, so the
        # old cols[0] choice made these rows flakily "unavailable").
        latest_i = None
        for i, rc in enumerate(raw_cols):
            if _cell(rev_label, rc) is not None:
                latest_i = i
                break
        if latest_i is None:
            return None
        latest = cols[latest_i]
        # Year-ago quarter matched by DATE (tolerance 60 days), not position,
        # among columns with a reported Total Revenue: yfinance quarterly
        # rows have NaN gaps (e.g. AMZN 2026-06-30 revenue is blank;
        # several names have a near-empty year-ago column), so the 5th
        # column is not reliably the year-ago quarter.
        target = latest - pd.Timedelta(days=365)
        ago_i = None
        best = None
        for i in range(len(cols)):
            if i == latest_i or _cell(rev_label, raw_cols[i]) is None:
                continue
            gap = abs((cols[i] - target).days)
            if best is None or gap < best:
                best = gap
                ago_i = i
        if ago_i is None or best is None or best > 60:
            ago_i = None

        rev_t = _cell(rev_label, raw_cols[latest_i])
        rev_t4 = _cell(rev_label, raw_cols[ago_i]) if ago_i is not None else None
        if rev_t is None or rev_t4 is None or rev_t4 == 0:
            return None
        oi_t = oi_t4 = None
        for key in ("Operating Income", "Total Operating Income As Reported"):
            if key in q.index:
                oi_t = _cell(key, raw_cols[latest_i])
                oi_t4 = _cell(key, raw_cols[ago_i]) if ago_i is not None else None
                break
        rev_growth_prev = None
        try:
            a = t.financials
            a_rev_label = next((k for k in ("Total Revenue", "Operating Revenue")
                                if a is not None and not getattr(a, "empty", True)
                                and k in a.index), None)
            if a_rev_label is not None:
                acols = list(a.columns)
                if len(acols) >= 2:
                    last = safe_float(a.loc[a_rev_label, acols[0]])
                    prior = safe_float(a.loc[a_rev_label, acols[1]])
                    if last is not None and prior not in (None, 0):
                        rev_growth_prev = last / prior - 1
        except Exception:
            rev_growth_prev = None
        return {
            "rev_t": rev_t, "rev_t4": rev_t4,
            "oi_t": oi_t, "oi_t4": oi_t4,
            "rev_growth_prev": rev_growth_prev,
            "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "q_end": latest.strftime("%Y-%m-%d"),
        }
    except Exception as e:  # noqa: BLE001
        print(f"[warn] quarterly snapshot failed {ticker}: {e}")
        return None


def _is_reddit_etf(ticker, universe_stock_tickers):
    """True if a Reddit top-10 ticker is an ETF and must be excluded from
    the inflection scan. Fast paths first (hard-coded skip-list, gold
    ETF_TICKERS, universe stocks — by construction non-ETF); only
    out-of-universe tickers fall through to a yfinance info quoteType
    check. Never raises."""
    if ticker in REDDIT_ETF_SKIP or ticker in ETF_TICKERS:
        return True
    if ticker in universe_stock_tickers:
        return False
    try:
        info = yf.Ticker(ticker).info
        if isinstance(info, dict) and info.get("quoteType") == "ETF":
            return True
    except Exception:
        pass
    return False


def _scan_one_ticker(ticker, meta, prev_q, cache, today):
    """Scan one ticker through the quarterly cache (7-day TTL, 0.4s pacing
    on uncached fetches — shared with the universe scan).
    Returns (row, snap). Row carries ticker/market/name plus
    rev_growth_yoy, rev_growth_prev, oi_margin_t, oi_margin_change_pp,
    signal (bool) and status: 'candidate' | 'no_signal' |
    'insufficient' | 'unavailable'. Missing data -> signal False, never
    fabricated. The caller owns the scanned/insufficient/unavailable
    counters; a fetched snapshot is stored in cache."""
    snap = None
    cached = prev_q.get(ticker)
    if isinstance(cached, dict) and cached.get("rev_t") is not None and cached.get("as_of"):
        try:
            age = (today - datetime.strptime(cached["as_of"], "%Y-%m-%d").date()).days
        except (TypeError, ValueError):
            age = 999
        if age < QUARTERLY_CACHE_DAYS:
            snap = cached
    if snap is None:
        snap = _quarterly_snapshot(ticker)
        time.sleep(QUARTERLY_SLEEP_S)
    base = {"ticker": ticker,
            "market": meta.get("market") if meta else None,
            "name": meta.get("name") if meta else None}
    if snap is None:
        return dict(base, rev_growth_yoy=None, rev_growth_prev=None,
                    oi_margin_t=None, oi_margin_change_pp=None,
                    signal=False, status="unavailable"), None
    cache[ticker] = snap
    rev_t = safe_float(snap.get("rev_t"))
    rev_t4 = safe_float(snap.get("rev_t4"))
    oi_t = safe_float(snap.get("oi_t"))
    oi_t4 = safe_float(snap.get("oi_t4"))
    rev_growth_prev = safe_float(snap.get("rev_growth_prev"))
    if (rev_t is None or rev_t4 is None or rev_t4 == 0
            or oi_t is None or oi_t4 is None
            or rev_growth_prev is None):
        return dict(base, rev_growth_yoy=None, rev_growth_prev=None,
                    oi_margin_t=None, oi_margin_change_pp=None,
                    signal=False, status="insufficient"), snap
    rev_growth_yoy = rev_t / rev_t4 - 1
    oi_margin_t = oi_t / rev_t if rev_t else None
    oi_margin_ago = oi_t4 / rev_t4
    if oi_margin_t is None or oi_margin_ago is None:
        return dict(base, rev_growth_yoy=None, rev_growth_prev=None,
                    oi_margin_t=None, oi_margin_change_pp=None,
                    signal=False, status="insufficient"), snap
    accelerating = rev_growth_yoy > 0 and rev_growth_yoy > rev_growth_prev
    margin_expanding = oi_margin_t > oi_margin_ago
    signal = bool(accelerating and margin_expanding)
    return dict(base,
                rev_growth_yoy=round(rev_growth_yoy, 4),
                rev_growth_prev=round(rev_growth_prev, 4),
                oi_margin_t=round(oi_margin_t, 4),
                oi_margin_change_pp=round((oi_margin_t - oi_margin_ago) * 100, 2),
                signal=signal,
                status="candidate" if signal else "no_signal"), snap


def build_inflection_scan(reddit_rows=None):
    """Tier 1 broad inflection scan over every stock in the universe, plus
    the day's Reddit top 10 (excluding ETFs). Returns (scan, quarterly_cache).
    Never raises."""
    today = datetime.now(timezone.utc).date()
    today_s = today.strftime("%Y-%m-%d")
    # Previous quarterly cache (accumulated inside the last market_data.json).
    prev_q = {}
    try:
        with open("data/market_data.json", encoding="utf-8") as f:
            prev_q = (json.load(f).get("quarterly") or {})
    except Exception:
        prev_q = {}
    if not isinstance(prev_q, dict):
        prev_q = {}

    # Dedupe tickers across markets; skip ETFs (no quarterly financials).
    seen = {}
    for market, stocks in UNIVERSE.items():
        for s in stocks:
            t = s["ticker"]
            if t in ETF_TICKERS or t in seen:
                continue
            seen[t] = {"ticker": t, "market": market, "name": s.get("name")}

    cache = {}
    candidates = []
    per_ticker = {}
    scanned = insufficient = unavailable = 0
    for ticker, meta in seen.items():
        scanned += 1
        row, _ = _scan_one_ticker(ticker, meta, prev_q, cache, today)
        per_ticker[ticker] = row
        if row["status"] == "unavailable":
            unavailable += 1
            continue
        if row["status"] == "insufficient":
            insufficient += 1
            continue
        if row["signal"]:
            candidates.append({
                "ticker": ticker,
                "market": meta["market"],
                "name": meta["name"],
                "rev_growth_yoy": row["rev_growth_yoy"],
                "rev_growth_prev": row["rev_growth_prev"],
                "oi_margin_t": row["oi_margin_t"],
                "oi_margin_change_pp": row["oi_margin_change_pp"],
                "signal": True,
            })
    candidates.sort(key=lambda c: (c["rev_growth_yoy"] - c["rev_growth_prev"]), reverse=True)

    # Reddit extension: scan the day's ApeWisdom top 10 (ETFs excluded).
    # In-universe names reuse the scan above and are flagged; out-of-universe
    # names go through the same quarterly cache + signal, never fabricated.
    reddit_out = []
    reddit_excluded = []
    for item in (reddit_rows or []):
        if not isinstance(item, dict):
            continue
        t = item.get("ticker")
        t = str(t) if t else ""
        if not t:
            continue
        if _is_reddit_etf(t, seen):
            reddit_excluded.append(t)
            continue
        if t in per_ticker:
            row = dict(per_ticker[t])
            row["in_universe"] = True
        else:
            row, _ = _scan_one_ticker(t, None, prev_q, cache, today)
            row["in_universe"] = False
        row["mentions"] = item.get("mentions")
        reddit_out.append(row)
    reddit_set = {r["ticker"] for r in reddit_out}
    for c in candidates:
        if c["ticker"] in reddit_set:
            c["reddit"] = True
            c["source"] = "reddit"

    count = len(candidates)
    if scanned == 0 or (unavailable == scanned and not cache):
        status = "unavailable"
        note = "No quarterly data fetched for any ticker this run."
    else:
        status = "ok"
        note = ("Signal = latest-quarter revenue YoY growth above last fiscal-year "
                "annual growth AND operating margin above the year-ago quarter. "
                "A flag is a candidate, not a verdict — a cyclical upswing trips "
                "the same two conditions.")
    return ({
        "status": status, "as_of": today_s,
        "total_scanned": scanned, "count": count,
        "insufficient": insufficient, "unavailable": unavailable,
        "candidates": candidates[:INFLECTION_TOP_N],
        "reddit_scanned": len(reddit_out),
        "reddit_excluded_etf": len(reddit_excluded),
        "reddit_excluded_tickers": reddit_excluded,
        "reddit_rows": reddit_out,
        "note": note,
    }, cache)


def build_sotp():
    """Tier 2 SOTP deep dive from the curated SEGMENTS table. Never raises."""
    rows = []
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for ticker, s in SEGMENTS.items():
        current_ev = None
        ev_note = None
        try:
            info = yf.Ticker(ticker).info or {}
            mcap = safe_float(info.get("marketCap"))
            debt = safe_float(info.get("totalDebt"))
            cash = safe_float(info.get("totalCash"))
            if mcap is not None and debt is not None and cash is not None:
                # Currency guard: Yahoo reports some non-US reporters' cash/debt
                # in local currency while marketCap is in USD (BABA: cash ¥427B
                # vs USD market cap $219B). Reported cash above market cap means
                # the EV would mix currencies — null it rather than publish a
                # meaningless number.
                if cash > mcap:
                    ev_note = ("Current EV unavailable: Yahoo reports cash/debt "
                               "in local currency, market cap in USD — mixed-currency EV.")
                else:
                    current_ev = (mcap + debt - cash) / 1e9
        except Exception as e:  # noqa: BLE001
            print(f"[warn] sotp info failed {ticker}: {e}")
        time.sleep(SOTP_SLEEP_S)
        total_rev = safe_float(s.get("total_rev"))
        total_oi = safe_float(s.get("total_oi"))
        seg_rev = safe_float(s.get("seg_rev"))
        seg_oi = safe_float(s.get("seg_oi"))
        seg_rev_share = (seg_rev / total_rev) if (seg_rev is not None and total_rev) else None
        seg_oi_share = (seg_oi / total_oi) if (seg_oi is not None and total_oi) else None
        seg_margin = (seg_oi / seg_rev) if (seg_oi is not None and seg_rev) else None
        co_margin = (total_oi / total_rev) if (total_oi is not None and total_rev) else None
        seg_mult = safe_float(s.get("seg_multiple"))
        rest_mult = safe_float(s.get("rest_multiple"))
        implied_ev = None
        if seg_rev is not None and total_rev is not None and seg_mult is not None and rest_mult is not None:
            implied_ev = seg_rev * seg_mult + (total_rev - seg_rev) * rest_mult
        discount = None
        if implied_ev is not None and current_ev not in (None, 0):
            discount = implied_ev / current_ev - 1
        status = _sotp_status(seg_rev_share, seg_oi_share,
                              safe_float(s.get("seg_growth")), safe_float(s.get("co_growth")),
                              seg_margin, co_margin, seg_oi)
        row_note = s.get("note")
        if ev_note:
            row_note = (row_note + " " + ev_note) if row_note else ev_note
        rows.append({
            "ticker": ticker,
            "name": s.get("name"),
            "segment": s.get("segment"),
            "total_rev": total_rev,
            "seg_rev": seg_rev,
            "seg_rev_share": round(seg_rev_share, 4) if seg_rev_share is not None else None,
            "seg_oi": seg_oi,
            "seg_oi_share": round(seg_oi_share, 4) if seg_oi_share is not None else None,
            "seg_growth": safe_float(s.get("seg_growth")),
            "co_growth": safe_float(s.get("co_growth")),
            "seg_margin": round(seg_margin, 4) if seg_margin is not None else None,
            "co_margin": round(co_margin, 4) if co_margin is not None else None,
            "seg_multiple": seg_mult,
            "rest_multiple": rest_mult,
            "implied_ev": round(implied_ev, 1) if implied_ev is not None else None,
            "current_ev": round(current_ev, 1) if current_ev is not None else None,
            "sotp_discount": round(discount, 4) if discount is not None else None,
            "status": status,
            "as_of": s.get("as_of"),
            "source": s.get("source"),
            "note": row_note,
        })
    return {"status": "ok" if rows else "unavailable", "as_of": today_s,
            "rows": rows, "method": SOTP_METHOD, "note": SOTP_NOTE}


COMBINED_SCREEN_NOTE = ("SOTP discount is the long-term leg; quant score and "
                        "inflection signal are the timely leg. Display only; "
                        "not a factor input, not investment advice.")


def build_combined_screen(sotp, stocks_by_market, scan):
    """Combined SOTP x Quant screen (F batch). One row per SOTP name, with
    the SOTP discount as the long-term leg and the quant score + inflection
    signal as the timely leg. The two legs sit side by side; no blended
    score is computed. Names outside the factor universe get null quant
    fields. Never raises."""
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # Flatten the factor universe by ticker; SHOP's universe ticker is SHOP.TO.
    by_ticker = {}
    for lst in (stocks_by_market or {}).values():
        for r in lst or []:
            by_ticker[r.get("ticker")] = r
    # Inflection signals: universe top-15 candidates + Reddit rows.
    sig = {}
    for c in (scan or {}).get("candidates", []) or []:
        sig[c.get("ticker")] = {
            "rev_growth_yoy": c.get("rev_growth_yoy"),
            "oi_margin_change_pp": c.get("oi_margin_change_pp"),
        }
    for r in (scan or {}).get("reddit_rows", []) or []:
        if (r.get("signal") or r.get("status") == "candidate") and r.get("ticker") not in sig:
            sig[r.get("ticker")] = {
                "rev_growth_yoy": r.get("rev_growth_yoy"),
                "oi_margin_change_pp": r.get("oi_margin_change_pp"),
            }
    rows = []
    counts = {"both": 0, "long_term_only": 0, "timely_only": 0, "neither": 0}
    read_key = {"Both": "both", "Long-term only": "long_term_only",
                "Timely only": "timely_only", "Neither": "neither"}
    for s in (sotp or {}).get("rows", []) or []:
        t = s.get("ticker")
        q = by_ticker.get(t) or by_ticker.get((t or "") + ".TO") or {}
        total_score = q.get("total_score")
        rating = q.get("rating")
        sgn = sig.get(t)
        inflection = sgn is not None
        discount = s.get("sotp_discount")
        long_term = discount is not None and discount > 0
        timely = (rating == "Core") or inflection
        if long_term and timely:
            read = "Both"
        elif long_term:
            read = "Long-term only"
        elif timely:
            read = "Timely only"
        else:
            read = "Neither"
        counts[read_key[read]] += 1
        rows.append({
            "ticker": t,
            "sotp_discount": discount,
            "sotp_status": s.get("status"),
            "seg_growth": s.get("seg_growth"),
            "seg_rev_share": s.get("seg_rev_share"),
            "total_score": total_score,
            "rating": rating,
            "inflection_signal": inflection,
            "inflection_rev_yoy": sgn["rev_growth_yoy"] if sgn else None,
            "inflection_margin_pp": sgn["oi_margin_change_pp"] if sgn else None,
            "read": read,
        })
    return {"status": "ok" if rows else "unavailable", "as_of": today_s,
            "rows": rows, "counts": counts, "note": COMBINED_SCREEN_NOTE}


def fetch_one(stock: dict, market: str = None) -> dict:
    t = yf.Ticker(stock["ticker"])
    info, hist = {}, pd.DataFrame()
    try:
        info = t.info or {}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] info failed {stock['ticker']}: {e}")
    try:
        # 2y window, not 1y: the trailing-1y window returns 251 trading
        # days for most tickers (one short of the 252-day momentum
        # anchor), which silently demoted mom_12m to the 60-day fallback
        # and left mom_1m unset — the Dec 1, 2026 flat-5.0 momentum
        # incident. A 2y window always clears the anchor.
        hist = t.history(period="2y")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] history failed {stock['ticker']}: {e}")

    pe = safe_float(info.get("trailingPE"))
    if pe is not None and (pe <= PE_MIN or pe > PE_MAX):
        pe = None
    pb = safe_float(info.get("priceToBook"))
    if pb is not None and (pb < PB_MIN or pb > PB_MAX):
        pb = None
    ev_ebitda = safe_float(info.get("enterpriseToEbitda"))
    if ev_ebitda is not None and ev_ebitda <= 0:
        ev_ebitda = None

    # Cache the yfinance fundamentals for the finviz spot-check (no re-fetch).
    _YF_FUNDAMENTALS[stock["ticker"]] = {"pe": pe, "pb": pb}

    # Dividend yield: compute from dividendRate / price directly.
    # yfinance's dividendYield unit is inconsistent (fraction for some
    # tickers, percent for others — e.g. MU returns 0.08 meaning 0.08%,
    # which the old ">1 means percent" guess read as 8%). Guessing units
    # inflated every sub-0.2% yield quoted in percent by 100x.
    _price_for_yield = safe_float(info.get("currentPrice")
                                  or info.get("regularMarketPrice"))
    if _price_for_yield is None and not hist.empty:
        _price_for_yield = safe_float(hist["Close"].iloc[-1])
    _div_rate = safe_float(info.get("dividendRate"))
    if _div_rate is None:
        _div_rate = safe_float(info.get("trailingAnnualDividendRate"))
    div_yield = None
    if _div_rate is not None and _price_for_yield:
        div_yield = _div_rate / _price_for_yield
    else:
        # Fallback only when no rate is available: dividendYield /
        # trailingAnnualDividendYield with the legacy unit guess,
        # bounded by the sane-range check below.
        div_yield = safe_float(info.get("dividendYield"))
        if div_yield is None:
            div_yield = safe_float(info.get("trailingAnnualDividendYield"))
        if div_yield is not None and div_yield > 1:
            div_yield = div_yield / 100.0
    if div_yield is not None and (div_yield < 0 or div_yield > DIV_YIELD_MAX):
        div_yield = None

    roe = safe_float(info.get("returnOnEquity"))
    roa = safe_float(info.get("returnOnAssets"))
    margin = safe_float(info.get("profitMargins"))

    # Momentum / vol are computed on valid closes only: a NaN close (e.g.
    # MCD/NKE on 2025-12-01, the 252nd bar back) must not poison the
    # anchor — the 252nd *valid* close is the anchor. Same dropna idiom
    # as factors.factor_at in the backtest path.
    closes = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)

    mom_12m = mom_6m = mom_1m = None
    if len(closes) >= 252:
        mom_12m = closes.iloc[-1] / closes.iloc[-252] - 1
        mom_1m = closes.pct_change().tail(21).sum()
    elif len(closes) >= 60:
        mom_12m = closes.iloc[-1] / closes.iloc[-60] - 1
    if len(closes) >= 126:
        mom_6m = closes.iloc[-1] / closes.iloc[-126] - 1
    elif len(closes) >= 60:
        mom_6m = mom_12m

    vol = None
    if len(closes) >= 60:
        vol = closes.pct_change().tail(60).std() * np.sqrt(252)

    # Recent-movers panel (display only, never a factor input): trailing
    # 1/5/20-trading-day returns from the same valid closes. Anchor is
    # iloc[-1-n] so ret_1d is last close vs prior close.
    def _ret(n):
        if len(closes) > n and closes.iloc[-1 - n]:
            return float(closes.iloc[-1] / closes.iloc[-1 - n] - 1)
        return None
    ret_1d, ret_5d, ret_20d = _ret(1), _ret(5), _ret(20)

    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if price is None and not hist.empty:
        price = safe_float(hist["Close"].iloc[-1])

    yahoo_sector = info.get("sector") or ""
    sector = normalize_sector(stock["ticker"], yahoo_sector)

    # N batch: Quality v2 annual/TTM inputs (skipped for Financials/ETFs).
    qv2 = _quality_v2_inputs(t, info, sector, stock["ticker"] in ETF_TICKERS)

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

    row = {
        "ticker": stock["ticker"],
        # Satellites (I batch) arrive without a name: fall back to Yahoo's
        # short/long name, then the ticker. Core entries always carry a
        # name, so this does not change any core row.
        "name": stock.get("name") or info.get("shortName") or info.get("longName") or stock["ticker"],
        "sector": sector,
        "industry": info.get("industry") or "",
        "price": price,
        "pe": pe,
        "pb": pb,
        "ev_ebitda": ev_ebitda,
        "div_yield": div_yield,
        "roe": roe, "roa": roa, "margin": margin,
        "roic_ex_gw": qv2["roic_ex_gw"], "fcf_margin": qv2["fcf_margin"],
        "gross_margin": qv2["gross_margin"],
        "mom_12m": mom_12m, "mom_6m": mom_6m, "mom_1m": mom_1m,
        "ret_1d": ret_1d, "ret_5d": ret_5d, "ret_20d": ret_20d,
        "vol": vol,
        "currency": currency,
        "is_etf": stock["ticker"] in ETF_TICKERS,
    }
    if market in ("us", "ca", "eu"):
        # J/K batch: consensus analyst price targets (US + CA + EU, display only).
        # K batch: extended from US-only to CA/EU (local currency; see index.html).
        # From the info dict already fetched above — no new API calls, no
        # new key. Targets never enter any factor, total, backtest or screen.
        row["target_mean"] = round2_or_none(info.get("targetMeanPrice"))
        row["target_median"] = round2_or_none(info.get("targetMedianPrice"))
        row["target_high"] = round2_or_none(info.get("targetHighPrice"))
        row["target_low"] = round2_or_none(info.get("targetLowPrice"))
        row["target_analysts"] = int_or_none(info.get("numberOfAnalystOpinions"))
    return row


_BENCH_RET_CACHE = {}


def benchmark_returns(market: str) -> dict:
    """Trailing 1/5/20d returns of the market benchmark (display only,
    for the recent-movers relative-strength columns). Cached per run;
    {} values are None on failure — RS then renders as missing, never
    fabricated."""
    if market in _BENCH_RET_CACHE:
        return _BENCH_RET_CACHE[market]
    out = {"ret_1d": None, "ret_5d": None, "ret_20d": None}
    ticker = BENCHMARK.get(market)
    if ticker:
        try:
            hist = yf.Ticker(ticker).history(period="3mo")
            closes = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)
            for n, key in ((1, "ret_1d"), (5, "ret_5d"), (20, "ret_20d")):
                if len(closes) > n and closes.iloc[-1 - n]:
                    out[key] = float(closes.iloc[-1] / closes.iloc[-1 - n] - 1)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] benchmark returns failed {ticker}: {e}")
    _BENCH_RET_CACHE[market] = out
    return out


def _movers_fields(raw: dict, bench: dict) -> dict:
    """Display-only recent-movers fields: returns in % and relative
    strength vs benchmark in percentage points (stock minus benchmark)."""
    fields = {}
    for key in ("ret_1d", "ret_5d", "ret_20d"):
        v = safe_float(raw.get(key))
        b = safe_float((bench or {}).get(key))
        fields[key + "_pct"] = None if v is None else round(v * 100, 2)
        fields["rs_" + key[4:] + "_pct"] = (
            None if v is None or b is None else round((v - b) * 100, 2))
    return fields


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
    # Quality (N batch v2 + Financials carve-out) sets quality_raw,
    # component columns and df["quality"]; see compute_quality.
    df = compute_quality(df)
    df["momentum_raw"] = pd.to_numeric(df["mom_12m"], errors="coerce")
    # Row-wise adjustment (Dec 1, 2026 flat-5.0 fix): the -0.3 x 1m leg
    # applies per row, only where that row has both legs. The old
    # frame-wide condition let two rows with a real mom_1m (MCD/NKE) flip
    # the adjustment on for the whole frame, NaN-ing every row whose
    # mom_1m was missing.
    _mom_1m = pd.to_numeric(df["mom_1m"], errors="coerce")
    _adj = df["momentum_raw"].notna() & _mom_1m.notna()
    df.loc[_adj, "momentum_raw"] = df.loc[_adj, "momentum_raw"] - 0.3 * _mom_1m[_adj]
    df["lowvol_raw"] = -pd.to_numeric(df["vol"], errors="coerce")

    # Sector-neutral standardized factor scores (0-10).
    for f, raw in [("value", "value_raw"),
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
        rec = {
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
        }
        # Recent movers (display only; never enters factors/totals).
        rec.update(_movers_fields(r, benchmark_returns(market)))
        if market in ("us", "ca", "eu"):
            # J/K batch: consensus analyst price targets (display only).
            # The fetch_one keys exist for US/CA/EU rows; NaN (pandas) -> None.
            rec["target_mean"] = round2_or_none(r["target_mean"])
            rec["target_median"] = round2_or_none(r["target_median"])
            rec["target_high"] = round2_or_none(r["target_high"])
            rec["target_low"] = round2_or_none(r["target_low"])
            rec["target_analysts"] = int_or_none(r["target_analysts"])
        records.append(rec)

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

    # _frame is internal only (never serialized): the I-batch satellite
    # scorer needs the core's raw factor columns + sector labels to score
    # hot-set tickers against the core cross-section without touching it.
    return {"stocks": records, "sectors": rot, "validation": validation,
            "_frame": df}

def _z_to_score_scalar(z):
    """Scalar version of _z_to_score (which operates on a Series)."""
    if z is None or (isinstance(z, float) and np.isnan(z)):
        return 5.0
    z = min(3.0, max(-3.0, float(z)))
    return min(10.0, max(0.0, z * 2.5 + 5.0))


def _score_factor_against_core(core_df, raw_col, raw_value, sector):
    """Score one raw factor value against the core cross-section, mirroring
    sector_neutral_score exactly: the sector's raw mean/std when the sector
    has >= 3 non-null core names and a valid std, else the market mean/std.
    A missing raw value scores neutral 5.0 (never fabricated)."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return 5.0
    col = pd.to_numeric(core_df[raw_col], errors="coerce")
    m_mu, m_sd = col.mean(), col.std()
    mu, sd = m_mu, m_sd
    try:
        sub = col[core_df["sector"] == sector]
        if sub.dropna().shape[0] >= 3 and sub.std() and not np.isnan(sub.std()):
            mu, sd = sub.mean(), sub.std()
    except Exception:
        mu, sd = m_mu, m_sd
    if sd is None or (isinstance(sd, float) and (np.isnan(sd) or sd == 0)):
        return 5.0
    return round(_z_to_score_scalar((raw_value - mu) / sd), 2)


def _z_against_core(core_df, raw_col, raw_value, sector):
    """Clipped sector-neutral z of one value against the core cross-section
    (same grouping/fallback as _score_factor_against_core), or None when
    the value is missing or no usable reference sd exists. NaN core rows
    (Financials/ETFs under Quality v2) are excluded from the stats."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return None
    col = pd.to_numeric(core_df[raw_col], errors="coerce")
    mu, sd = col.mean(), col.std()
    try:
        sub = col[core_df["sector"] == sector]
        if sub.dropna().shape[0] >= 3 and sub.std() and not np.isnan(sub.std()):
            mu, sd = sub.mean(), sub.std()
    except Exception:
        pass
    if sd is None or (isinstance(sd, float) and (np.isnan(sd) or sd == 0)):
        return None
    return min(3.0, max(-3.0, float((raw_value - mu) / sd)))


def _satellite_quality(core_frame, raw, sector):
    """Satellite Quality on the N-batch definition: Financials keep the
    old raw-mean score vs core; others get per-component z vs core,
    mean z, re-standardized vs core quality_mean_z. No usable component
    -> neutral 5.0, exactly like core rows."""
    if sector == "Financials":
        quality_raw = pd.concat([
            pd.to_numeric(pd.Series([raw.get("roe")]), errors="coerce"),
            pd.to_numeric(pd.Series([raw.get("roa")]), errors="coerce"),
            pd.to_numeric(pd.Series([raw.get("margin")]), errors="coerce"),
        ], axis=1).mean(axis=1).iloc[0]
        return _score_factor_against_core(core_frame, "quality_raw", quality_raw, sector)
    roe = safe_float(raw.get("roe"))
    comps = {
        "q_roe": (min(max(roe, QUALITY_ROE_CLIP[0]), QUALITY_ROE_CLIP[1])
                  if roe is not None else None),
        "roic_ex_gw": raw.get("roic_ex_gw"),
        "fcf_margin": raw.get("fcf_margin"),
        "gross_margin": raw.get("gross_margin"),
    }
    zs = [z for z in (_z_against_core(core_frame, c, v, sector)
                      for c, v in comps.items()) if z is not None]
    if not zs:
        return 5.0
    return _score_factor_against_core(
        core_frame, "quality_mean_z", float(np.mean(zs)), sector)


def build_satellite_rows(core_frame, hot_set):
    """Score Reddit hot-set tickers (I batch) against the core-59
    cross-section. The core frame is read-only: its rows, sector stats and
    scores are never recomputed, so core rows cannot shift. Each satellite
    gets the same raw-factor formulas as build_market (Value = mean of
    -PE/-PB/-EV/EBITDA; Quality = N-batch v2 (Financials old); Momentum =
    12m - 0.3 x 1m per row when both legs are present, same row-wise rule
    as build_market (Dec 1, 2026 flat-5.0 fix); LowVol =
    -60d vol), the same sector-profile/regime totals and rating thresholds,
    and is marked in_universe False / source "reddit_hot" / hot_since.
    Missing inputs fall back to neutral 5.0, exactly like core rows.
    Never raises."""
    rows = []
    if core_frame is None or getattr(core_frame, "empty", True):
        return rows
    entries = (hot_set or {}).get("tickers") or []
    if not entries:
        return rows
    for entry in entries:
        t = (entry or {}).get("ticker")
        if not t:
            continue
        try:
            raw = fetch_one({"ticker": t, "name": None}, market="us")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] satellite fetch failed {t}: {e}")
            continue
        df = pd.DataFrame([raw])

        def inv(col):
            return -pd.to_numeric(df[col], errors="coerce")

        value_raw = pd.concat([inv("pe"), inv("pb"), inv("ev_ebitda")], axis=1).mean(axis=1).iloc[0]
        # Row-wise, mirroring build_market: subtract 0.3 x 1m only when
        # this satellite has both legs (Dec 1, 2026 flat-5.0 fix — the
        # old frame-wide core_subtract gate could NaN a satellite whose
        # mom_1m was missing).
        mom_raw = pd.to_numeric(df["mom_12m"], errors="coerce")
        _mom_1m = pd.to_numeric(df["mom_1m"], errors="coerce")
        _adj = mom_raw.notna() & _mom_1m.notna()
        mom_raw = mom_raw.mask(_adj, mom_raw - 0.3 * _mom_1m)
        mom_raw = mom_raw.iloc[0]
        lowvol_raw = (-pd.to_numeric(df["vol"], errors="coerce")).iloc[0]

        sector = raw["sector"]
        factors = {
            "value": _score_factor_against_core(core_frame, "value_raw", value_raw, sector),
            "quality": _satellite_quality(core_frame, raw, sector),
            "momentum": _score_factor_against_core(core_frame, "momentum_raw", mom_raw, sector),
            "low_vol": _score_factor_against_core(core_frame, "lowvol_raw", lowvol_raw, sector),
        }
        prof = SECTOR_PROFILES.get(sector, ACTIVE_WEIGHTS)
        total = round(sum(factors[k] * prof[k] for k in FACTOR_KEYS), 2)
        total_regime = round(sum(factors[k] * ACTIVE_WEIGHTS[k] for k in FACTOR_KEYS), 2)
        rating = "Core" if total >= 6.5 else "Watch" if total >= 5.0 else "Exclude"
        dy = safe_float(raw["div_yield"])
        rows.append({
            "ticker": raw["ticker"],
            "name": raw["name"],
            "sector": sector,
            "industry": raw["industry"],
            "price": safe_float(raw["price"]),
            "pe": safe_float(raw["pe"]),
            "div_yield": None if dy is None else round(dy * 100, 2),
            "currency": raw["currency"],
            "factors": factors,
            "total_score": total,
            "total_regime": total_regime,
            "rating": rating,
            "in_universe": False,
            "source": "reddit_hot",
            "hot_since": (entry or {}).get("hot_since"),
            "mentions": (entry or {}).get("mentions"),
            # J batch: satellites use the same fetch_one path (market="us"),
            # so targets flow through here too (display only).
            "target_mean": round2_or_none(raw.get("target_mean")),
            "target_median": round2_or_none(raw.get("target_median")),
            "target_high": round2_or_none(raw.get("target_high")),
            "target_low": round2_or_none(raw.get("target_low")),
            "target_analysts": int_or_none(raw.get("target_analysts")),
            # Recent movers vs SPY (display only).
            **_movers_fields(raw, benchmark_returns("us")),
        })
    rows.sort(key=lambda x: x["total_score"], reverse=True)
    return rows


def build_reddit_hot_set(reddit_rows, as_of):
    """Trailing 7-day Reddit hot set (I batch). Each daily run takes the
    day's Reddit top 10 (ex-ETF, same rule as the inflection scan) and
    maintains the set: a ticker stays 7 calendar days from the first day
    it appeared (hot_since, days 0-6). Re-appearing while still in the set
    does not reset the clock; re-appearing after expiry starts a new
    window. State lives in market_data.json ("reddit_hot_set") and is read
    from the last committed file — same pattern as flows.history and the
    liquidity fallback. Day 1 after launch the set holds only that day's
    names. Never raises."""
    today_s = as_of or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        today = datetime.strptime(today_s, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        today = datetime.now(timezone.utc).date()
        today_s = today.strftime("%Y-%m-%d")
    note = ("Trailing 7-day set from the daily Reddit top 10 (ex-ETF). "
            "A ticker stays 7 days from its first hot day. Satellite rows "
            "are scored against the 59-name core cross-section; not part "
            "of the backtest.")
    prev_tickers = []
    try:
        with open("data/market_data.json", encoding="utf-8") as f:
            prev_tickers = (json.load(f).get("reddit_hot_set") or {}).get("tickers") or []
    except Exception:
        prev_tickers = []
    if not isinstance(prev_tickers, list):
        prev_tickers = []
    core_us = {s["ticker"] for s in UNIVERSE["us"]}
    all_universe = {s["ticker"] for lst in UNIVERSE.values() for s in lst}
    # Rebuild the set: keep prior entries that have not aged out.
    kept = {}
    for e in prev_tickers:
        if not isinstance(e, dict):
            continue
        t = e.get("ticker")
        hs = e.get("hot_since")
        if not t or not hs or t in core_us:
            continue
        try:
            age = (today - datetime.strptime(hs, "%Y-%m-%d").date()).days
        except (TypeError, ValueError):
            continue
        if age < 0 or age > HOT_SET_DAYS - 1:
            continue
        kept[t] = {"ticker": t, "hot_since": hs,
                   "last_seen": e.get("last_seen") or hs,
                   "mentions": e.get("mentions")}
    # Today's eligible names: Reddit top 10, ex-ETF, US-only, not core.
    reddit_ok = bool(reddit_rows)
    for item in (reddit_rows or []):
        if not isinstance(item, dict):
            continue
        t = str(item.get("ticker") or "")
        if not t or "." in t:
            continue  # US-only; skip suffixed (non-US) tickers
        if t in all_universe:
            continue  # core names already have factor rows
        if _is_reddit_etf(t, all_universe):
            continue
        if t in kept:
            kept[t]["last_seen"] = today_s
            if item.get("mentions") is not None:
                kept[t]["mentions"] = item.get("mentions")
        else:
            kept[t] = {"ticker": t, "hot_since": today_s,
                       "last_seen": today_s, "mentions": item.get("mentions")}
    tickers = sorted(kept.values(), key=lambda x: x["ticker"])
    if reddit_ok:
        status = "ok"
    elif tickers:
        status = "stale"
        note += " Reddit feed unavailable today; set aged from the previous run, no new names added."
    else:
        status = "unavailable"
        note = "Reddit feed unavailable and no previous hot set — no satellite rows today."
    return {"status": status, "as_of": today_s, "tickers": tickers, "note": note}


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    return obj


def build_us_backtest(tickers):
    """US backtest: 4-factor PIT (SEC EDGAR) variant (a) — E batch.

    Never fails the run: on any failure (universe mismatch, EDGAR/factors
    error, import error) it falls back to the previous committed US block
    (marked stale), and if there is none, to the old 2-factor backtest.
    The lazy import keeps a broken backtest4 module from killing the
    whole daily run at import time.
    """
    try:
        import backtest4
        if set(tickers) != set(backtest4.US_TICKERS):
            raise ValueError(
                "US universe mismatch with backtest4.US_TICKERS "
                f"(extra: {sorted(set(tickers) - set(backtest4.US_TICKERS))}, "
                f"missing: {sorted(set(backtest4.US_TICKERS) - set(tickers))})")
        return backtest4.build_us_backtest_block(tickers)
    except Exception as e:  # noqa: BLE001 - fall back, never fail the run
        print(f"[warn] US 4-factor backtest failed: {e}; falling back")
        try:
            with open("data/market_data.json", encoding="utf-8") as f:
                prev = (json.load(f).get("backtest") or {}).get("us") or {}
            if prev.get("metrics"):
                prev = dict(prev)
                note = prev.get("note") or ""
                if "[stale:" not in note:
                    prev["note"] = (note + " [stale: 4-factor pipeline failed "
                                    "on this run — showing the previous US block]").strip()
                return prev
        except Exception as e2:  # noqa: BLE001
            print(f"[warn] previous US backtest block unreadable: {e2}")
        return backtest.run_backtest("us", tickers, BENCHMARK["us"])


SCORE_HISTORY_PATH = "data/score_history.json"
SCORE_HISTORY_MAX_DAYS = 400


def append_score_history(result, path=SCORE_HISTORY_PATH):
    """L batch: append today's per-ticker scores to data/score_history.json
    for the frontend score-trend chart. Format:
    {"days": [{"date": "YYYY-MM-DD", "rows": {ticker: {total, value,
    quality, momentum, low_vol}}}]}. Idempotent per date (a same-day
    re-run overwrites that date), capped at the most recent
    SCORE_HISTORY_MAX_DAYS days. History starts when this ships — past
    days are never fabricated. Duplicate tickers across markets (WPM.TO
    in CA + Gold) keep the last market's row. Never raises."""
    try:
        date = result.get("as_of") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = {}
        for market_rows in (result.get("stocks") or {}).values():
            for s in market_rows or []:
                f = s.get("factors") or {}
                if s.get("ticker") and s.get("total_score") is not None:
                    rows[s["ticker"]] = {
                        "total": s["total_score"],
                        "value": f.get("value"),
                        "quality": f.get("quality"),
                        "momentum": f.get("momentum"),
                        "low_vol": f.get("low_vol"),
                    }
        if not rows:
            return
        days = []
        try:
            with open(path, encoding="utf-8") as fh:
                days = (json.load(fh) or {}).get("days") or []
        except Exception:
            days = []
        days = [d for d in days if d.get("date") != date]
        days.append({"date": date, "rows": rows})
        days.sort(key=lambda d: d.get("date") or "")
        days = days[-SCORE_HISTORY_MAX_DAYS:]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"days": days}, fh, ensure_ascii=False, allow_nan=False)
        print(f"[score-history] {date}: {len(rows)} tickers, "
              f"{len(days)} day(s) on file")
    except Exception as e:  # noqa: BLE001 - never fail the run
        print(f"[warn] score history append failed: {e}")


def main():
    global ACTIVE_WEIGHTS
    # Auto regime first: build_market's total_regime (and the sector-profile
    # fallback) read the module-global ACTIVE_WEIGHTS, so it must be set
    # before any market is built.
    regime_info = combine_regime(classify_regime())
    ACTIVE_WEIGHTS = regime_info["weights"]
    quadrant = regime_info["quadrant"]
    gold = regime_info["gold"]
    print(f"[regime] quadrant={quadrant} proxy={regime_info['proxy_quadrant']} "
          f"banks={regime_info['bank_consensus']['label']} agreement={regime_info['agreement']} "
          f"weights_source={regime_info['weights_source']} source={regime_info['source']} "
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
            "proxy_quadrant": regime_info["proxy_quadrant"],
            "bank_consensus": regime_info["bank_consensus"],
            "agreement": regime_info["agreement"],
            "weights_source": regime_info["weights_source"],
        },
        "gold_guidance": {
            "regime": regime_info["gold_regime"],
            "etf": gold["etf"],
            "miners": gold["miners"],
            "note": GOLD_GUIDANCE_NOTE,
            "table": {k: dict(v) for k, v in GOLD_GUIDANCE.items()},
        },
        "benchmark": BENCHMARK,
        # Recent-movers benchmark returns in % (display only).
        "benchmark_returns": {
            m: {k: (None if v is None else round(v * 100, 2))
                for k, v in benchmark_returns(m).items()}
            for m in BENCHMARK
        },
        "update_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": regime_info["as_of"],
        "data_version": None,
        "stocks": {},
        "sectors": {},
        "validation": {},
        "backtest": {},
        "backtest_events": [dict(e) for e in BACKTEST_EVENTS],
        "events": {"news": [], "calendar": build_event_calendar()},
        "finviz_check": {"status": "failed", "rows": [],
                         "note": "finviz check not run"},
        "reddit_hot": {"status": "unavailable", "rows": [],
                       "note": "reddit hot not run",
                       "source": "ApeWisdom (reddit mentions, 24h)", "as_of": None},
        "reddit_hot_set": {"status": "unavailable", "as_of": None, "tickers": [],
                           "note": "reddit hot set not run"},
        "flows": {"status": "unavailable", "regions": [], "history": {},
                  "note": "flows not run", "method": FLOW_METHOD, "as_of": None},
        "liquidity": {"status": "unavailable", "as_of": None, "gauge": None,
                      "gauge_points": None, "gauge_max": LIQ_GAUGE_MAX,
                      "gauge_reason": None, "series": {}, "history": [],
                      "method": LIQ_METHOD, "source": LIQ_SOURCE,
                      "ice_notice": LIQ_ICE_NOTICE,
                      "note": "liquidity not run",
                      "thresholds": {k: list(v) for k, v in LIQ_THRESHOLDS.items()}},
        "quarterly": {},
        "inflection_scan": {"status": "unavailable", "as_of": None,
                            "total_scanned": 0, "count": 0,
                            "insufficient": 0, "unavailable": 0,
                            "candidates": [],
                            "reddit_scanned": 0, "reddit_excluded_etf": 0,
                            "reddit_excluded_tickers": [], "reddit_rows": [],
                            "note": "inflection scan not run"},
        "sotp": {"status": "unavailable", "as_of": None, "rows": [],
                 "method": SOTP_METHOD, "note": "SOTP not run"},
        "combined_screen": {"status": "unavailable", "as_of": None, "rows": [],
                            "counts": {"both": 0, "long_term_only": 0,
                                       "timely_only": 0, "neither": 0},
                            "note": COMBINED_SCREEN_NOTE},
        "disclaimer": "For quantitative research only. Does not constitute investment advice.",
    }
    us_frame = None  # I batch: core-59 frame, kept to score satellite rows
    for market, stocks in UNIVERSE.items():
        out = build_market(market, stocks)
        if market == "us":
            us_frame = out.get("_frame")
        result["stocks"][market] = out["stocks"]
        result["sectors"][market] = out["sectors"]
        result["validation"][market] = out["validation"]
        tickers = [s["ticker"] for s in stocks]
        if market == "us":
            # E batch: 4-factor PIT backtest (EDGAR); CA/EU/Gold keep the
            # 2-factor backtest (no PIT fundamentals for them yet).
            bt = build_us_backtest(tickers)
        else:
            bt = backtest.run_backtest(market, tickers, BENCHMARK[market])
        result["backtest"][market] = bt
        result["validation"][market]["ic"] = bt.get("ic", {})
        print(f"[{market}] {len(out['stocks'])} stocks / {len(out['sectors'])} sectors / "
              f"bt periods={bt['metrics'].get('periods', 0)}")

    # Real news (benchmarks + top-5 per market by total_score); never fails the run.
    try:
        result["events"] = {"news": fetch_news(result["stocks"]),
                            "calendar": build_event_calendar()}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] events build failed: {e}")
        result["events"] = {"news": [], "calendar": build_event_calendar()}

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

    # I batch: 7-day Reddit hot set — satellite factor rows for hot tickers
    # outside the core 59 (display only; never a backtest input). The core
    # frame is read-only here, and the backtest above already ran on the
    # fixed 59 tickers from UNIVERSE, so neither can shift. Runs after the
    # news/finviz steps on purpose, so those still see core-only rows.
    try:
        result["reddit_hot_set"] = build_reddit_hot_set(
            result["reddit_hot"].get("rows") or [], regime_info["as_of"])
        print(f"[hotset] status={result['reddit_hot_set']['status']} "
              f"set={[t['ticker'] for t in result['reddit_hot_set'].get('tickers') or []]}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] reddit hot set failed: {e}")
        result["reddit_hot_set"] = {"status": "unavailable", "as_of": None,
                                    "tickers": [],
                                    "note": f"Reddit hot set failed: {e}"}
    try:
        sats = build_satellite_rows(us_frame, result["reddit_hot_set"])
        result["stocks"]["us"] = result["stocks"]["us"] + sats
        print(f"[hotset] satellites={len(sats)} "
              f"tickers={[s['ticker'] for s in sats]}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] satellite rows failed: {e}")

    # Hot-money flows (shares-outstanding snapshots; display only); never fails the run.
    try:
        result["flows"] = build_flows(regime_info["as_of"])
        print(f"[flows] status={result['flows']['status']}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] flows build failed: {e}")
        result["flows"] = {"status": "unavailable", "regions": [], "history": {},
                           "note": f"Flows unavailable: {e}",
                           "method": FLOW_METHOD, "as_of": regime_info["as_of"]}

    # Market liquidity (G batch; FRED + VIX; display only); never fails the run.
    try:
        result["liquidity"] = build_liquidity(regime_info["as_of"])
        print(f"[liquidity] status={result['liquidity']['status']} "
              f"gauge={result['liquidity'].get('gauge')}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] liquidity build failed: {e}")
        result["liquidity"] = {"status": "unavailable", "as_of": None, "gauge": None,
                               "gauge_points": None, "gauge_max": LIQ_GAUGE_MAX,
                               "gauge_reason": None, "series": {}, "history": [],
                               "method": LIQ_METHOD, "source": LIQ_SOURCE,
                               "ice_notice": LIQ_ICE_NOTICE,
                               "note": f"Liquidity unavailable: {e}",
                               "thresholds": {k: list(v) for k, v in LIQ_THRESHOLDS.items()}}

    # Tier 1 inflection scan (broad + Reddit top 10 excl. ETFs; display only); never fails the run.
    try:
        scan, qcache = build_inflection_scan(result["reddit_hot"].get("rows") or [])
        result["inflection_scan"] = scan
        result["quarterly"] = qcache
        print(f"[inflection] status={scan['status']} scanned={scan['total_scanned']} "
              f"candidates={scan['count']} insufficient={scan['insufficient']} "
              f"unavailable={scan['unavailable']} "
              f"reddit_scanned={scan['reddit_scanned']} "
              f"reddit_excluded_etf={scan['reddit_excluded_etf']}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] inflection scan failed: {e}")
        result["inflection_scan"] = {"status": "unavailable", "as_of": None,
                                     "total_scanned": 0, "count": 0,
                                     "insufficient": 0, "unavailable": 0,
                                     "candidates": [],
                                     "reddit_scanned": 0, "reddit_excluded_etf": 0,
                                     "reddit_excluded_tickers": [], "reddit_rows": [],
                                     "note": f"Inflection scan failed: {e}"}
        try:
            with open("data/market_data.json", encoding="utf-8") as f:
                result["quarterly"] = json.load(f).get("quarterly") or {}
        except Exception:
            result["quarterly"] = {}

    # Tier 2 SOTP deep dive (curated watchlist; display only); never fails the run.
    try:
        result["sotp"] = build_sotp()
        print(f"[sotp] status={result['sotp']['status']} rows={len(result['sotp']['rows'])}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] sotp failed: {e}")
        result["sotp"] = {"status": "unavailable", "as_of": None, "rows": [],
                          "method": SOTP_METHOD, "note": f"SOTP unavailable: {e}"}

    # Combined SOTP x Quant screen (F batch; display only); never fails the run.
    try:
        result["combined_screen"] = build_combined_screen(
            result["sotp"], result["stocks"], result["inflection_scan"])
        print(f"[combined] status={result['combined_screen']['status']} "
              f"rows={len(result['combined_screen']['rows'])} "
              f"counts={result['combined_screen']['counts']}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] combined screen failed: {e}")
        result["combined_screen"] = {"status": "unavailable", "as_of": None, "rows": [],
                                     "counts": {"both": 0, "long_term_only": 0,
                                                "timely_only": 0, "neither": 0},
                                     "note": COMBINED_SCREEN_NOTE}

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
    append_score_history(result)


if __name__ == "__main__":
    main()
