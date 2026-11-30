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

This script is for quantitative research only; it does not constitute investment advice.
"""

import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

import backtest

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Universe (yfinance tickers) — validated against live Yahoo history before inclusion.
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
        {"ticker": "SVM.TO", "name": "Silvercorp Metals"},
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
        {"ticker": "PAAS",  "name": "Pan American Silver"},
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
MINER_TICKERS = {
    "GOLD", "NEM", "AU", "KGC", "HMY", "PAAS", "FNV", "FM.TO", "RIO.L",
    "SVM.TO", "WPM.TO", "AEM.TO", "GDX", "GDXJ",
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


def fetch_one(stock: dict) -> dict:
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
        "is_etf": stock["ticker"] in ETF_TICKERS,
    }


def build_market(market: str, stocks: list) -> dict:
    rows = []
    for s in stocks:
        try:
            rows.append(fetch_one(s))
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
    result = {
        "regime": CURRENT_REGIME,
        "factor_weights": ACTIVE_WEIGHTS,
        "benchmark": BENCHMARK,
        "update_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "stocks": {},
        "sectors": {},
        "validation": {},
        "backtest": {},
        "events": EVENTS,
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

    result = sanitize(result)
    with open("data/market_data.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("Written data/market_data.json")


if __name__ == "__main__":
    main()
