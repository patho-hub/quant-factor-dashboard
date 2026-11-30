# -*- coding: utf-8 -*-
"""
Multi-Factor Quant Dashboard — data loader & factor scorer.

Data source:
  - Primary: Yahoo Finance via yfinance (price, PE, PB, dividend yield, momentum, volatility)
  - Cross-check: Finviz snapshot (optional extension; see README)
  - Fallback: if a ticker fails, it is skipped with a logged reason; missing fields stay null.
    No numbers are fabricated.

Markets: US equities, Canada TSX, Europe (EUR/GBP/CHF/NO/AS), Gold ETFs & miners.
Factor families: Value, Quality, Momentum, Low Volatility (0-10, standardized within market).

This script is for quantitative research only; it does not constitute investment advice.
"""

import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Universe (yfinance tickers) — validated against live Yahoo history before inclusion.
#   US: plain symbol
#   CA: .TO
#   EU: .PA / .MC / .DE / .SW / .L / .AS / .MI / .OL / .LS / .CO
#   Gold: ETFs + North American miners / royalty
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

# Current macro regime and factor weights (sum = 1.00).
# Switch these when the regime changes; the script only reads the active set.
REGIME_WEIGHTS = {
    "recovery":   {"value": 0.20, "quality": 0.20, "momentum": 0.40, "low_vol": 0.20},
    "expansion":  {"value": 0.35, "quality": 0.20, "momentum": 0.30, "low_vol": 0.15},
    "stagflation":{"value": 0.30, "quality": 0.40, "momentum": 0.05, "low_vol": 0.25},
    "recession":  {"value": 0.25, "quality": 0.35, "momentum": 0.05, "low_vol": 0.35},
}
CURRENT_REGIME = "Late Expansion / Defensive Tilt"
ACTIVE_WEIGHTS = REGIME_WEIGHTS["expansion"]

# Static event placeholders. Wire Jin10 calendar / StockTitan public feeds here later.
EVENTS = [
    {"title": "Fed FOMC meeting & dot-plot", "date": "Scheduled", "impact": "neutral",
     "source": "Jin10 calendar", "note": "Watch dot-plot and statement wording; real rates drive gold ETFs."},
    {"title": "US CPI / PCE inflation release", "date": "Monthly", "impact": "neutral",
     "source": "Jin10 calendar", "note": "Cooling CPI favors low-vol & gold; hot CPI favors value/financials."},
    {"title": "BoC / ECB policy decision", "date": "Scheduled", "impact": "neutral",
     "source": "Jin10 calendar", "note": "Rate path drives Canadian banks, European infrastructure & utilities valuation."},
]

FACTOR_KEYS = ["value", "quality", "momentum", "low_vol"]

# Sanity guards: reject implausible fundamentals rather than feed dirty numbers to the factors.
PE_MIN, PE_MAX = 0.0, 300.0          # PE must be positive and below an extreme cap
DIV_YIELD_MAX = 0.20                  # dividend yield above 20% is treated as invalid


def zscore_to_score(series: pd.Series) -> pd.Series:
    """Cross-sectional z-score, winsorized, mapped to 0-10 (mean 5, std 2.5).
    Missing inputs fall back to the neutral 5.0 rather than leaking NaN."""
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return pd.Series([5.0] * len(s), index=s.index)
    mu, sd = s.mean(), s.std()
    if sd == 0 or np.isnan(sd):
        return pd.Series([5.0] * len(s), index=s.index)
    z = ((s - mu) / sd).clip(-3, 3)
    score = (z * 2.5 + 5).clip(0, 10)
    return score.fillna(5.0)


def safe_float(v):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def fetch_one(stock: dict, is_etf: bool) -> dict:
    """Pull fundamentals + price history for one ticker; return raw factor inputs."""
    t = yf.Ticker(stock["ticker"])
    info = {}
    hist = pd.DataFrame()
    try:
        info = t.info or {}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] info failed {stock['ticker']}: {e}")
    try:
        hist = t.history(period="1y")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] history failed {stock['ticker']}: {e}")

    # PE: guard against negative, missing, or absurd multiples.
    pe = safe_float(info.get("trailingPE"))
    if pe is not None and (pe <= PE_MIN or pe > PE_MAX):
        pe = None
    pb = safe_float(info.get("priceToBook"))
    ev_ebitda = safe_float(info.get("enterpriseToEbitda"))

    # Dividend yield: primary dividendYield, fallback trailingAnnualDividendYield.
    # yfinance may return a fraction (0.005) or an already-percent value; normalize to fraction,
    # then reject anything implausibly high.
    div_yield = safe_float(info.get("dividendYield"))
    if div_yield is None:
        div_yield = safe_float(info.get("trailingAnnualDividendYield"))
    if div_yield is not None:
        if div_yield > 1:  # already expressed in percent
            div_yield = div_yield / 100.0
        if div_yield < 0 or div_yield > DIV_YIELD_MAX:
            div_yield = None

    roe = safe_float(info.get("returnOnEquity"))
    roa = safe_float(info.get("returnOnAssets"))
    margin = safe_float(info.get("profitMargins"))

    # Momentum: 12-month return minus last 1 month (reversal adjustment)
    mom = None
    if len(hist) >= 252:
        mom_12m = hist["Close"].iloc[-1] / hist["Close"].iloc[-252] - 1
        mom_1m = hist["Close"].pct_change().tail(21).sum()
        mom = mom_12m - 0.3 * mom_1m
    elif len(hist) >= 60:
        mom = hist["Close"].iloc[-1] / hist["Close"].iloc[-60] - 1

    # Low vol: annualized 60d return volatility
    vol = None
    if len(hist) >= 60:
        vol = hist["Close"].pct_change().tail(60).std() * np.sqrt(252)

    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if price is None and not hist.empty:
        price = safe_float(hist["Close"].iloc[-1])

    raw = {
        "ticker": stock["ticker"],
        "name": stock["name"],
        "price": price,
        "pe": pe,
        "pb": pb,
        "ev_ebitda": ev_ebitda,
        "div_yield": div_yield,
        "roe": roe,
        "roa": roa,
        "margin": margin,
        "mom": mom,
        "vol": vol,
        "is_etf": is_etf,
    }
    return raw


def build_market(market: str, stocks: list) -> list:
    rows = []
    for s in stocks:
        try:
            rows.append(fetch_one(s, is_etf=(market == "gold" and s["ticker"] in ("GLD", "IAU", "GLDM", "GDX", "GDXJ"))))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] skipped {s['ticker']}: {e}")

    if not rows:
        return []

    df = pd.DataFrame(rows)

    # --- Value: lower PE / PB / EV-EBITDA better; higher dividend yield better ---
    def inv(col):
        return -pd.to_numeric(df[col], errors="coerce")

    value_raw = pd.concat([inv("pe"), inv("pb"), inv("ev_ebitda")], axis=1).mean(axis=1)
    df["value_raw"] = value_raw

    # --- Quality: ROE, ROA, margin (ETF neutral 5) ---
    quality_raw = pd.concat([
        pd.to_numeric(df["roe"], errors="coerce"),
        pd.to_numeric(df["roa"], errors="coerce"),
        pd.to_numeric(df["margin"], errors="coerce"),
    ], axis=1).mean(axis=1)
    df["quality_raw"] = quality_raw

    # --- Momentum / Low vol raw ---
    df["momentum_raw"] = pd.to_numeric(df["mom"], errors="coerce")
    df["lowvol_raw"] = -pd.to_numeric(df["vol"], errors="coerce")  # lower vol -> higher score

    # Standardize within market
    df["value"] = zscore_to_score(df["value_raw"])
    df["quality"] = zscore_to_score(df["quality_raw"])
    df["momentum"] = zscore_to_score(df["momentum_raw"])
    df["low_vol"] = zscore_to_score(df["lowvol_raw"])

    # ETFs: neutralize value & quality
    df.loc[df["is_etf"], ["value", "quality"]] = 5.0

    out = []
    for _, r in df.iterrows():
        factors = {
            "value": round(float(r["value"]), 2),
            "quality": round(float(r["quality"]), 2),
            "momentum": round(float(r["momentum"]), 2),
            "low_vol": round(float(r["low_vol"]), 2),
        }
        # Neutralize any residual NaN in a factor to the mid score before weighting.
        factors = {k: (5.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else v)
                   for k, v in factors.items()}
        total = sum(factors[k] * ACTIVE_WEIGHTS[k] for k in FACTOR_KEYS)
        if total is None or np.isnan(total):
            total = 5.0
        total = round(total, 2)
        if total >= 6.5:
            rating = "Core"
        elif total >= 5.0:
            rating = "Watch"
        else:
            rating = "Exclude"
        dy = safe_float(r["div_yield"])
        out.append({
            "ticker": r["ticker"],
            "name": r["name"],
            "price": safe_float(r["price"]),
            "pe": safe_float(r["pe"]),
            "div_yield": None if dy is None else round(dy * 100, 2),
            "factors": factors,
            "total_score": total,
            "rating": rating,
        })
    out.sort(key=lambda x: x["total_score"], reverse=True)
    return out


def sanitize(obj):
    """Recursively replace any NaN/Inf with None so the JSON is browser-safe."""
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
        "update_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "stocks": {},
        "events": EVENTS,
        "disclaimer": "For quantitative research only. Does not constitute investment advice.",
    }
    for market, stocks in UNIVERSE.items():
        result["stocks"][market] = build_market(market, stocks)
        print(f"[{market}] {len(result['stocks'][market])} stocks scored")

    result = sanitize(result)
    with open("data/market_data.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("Written data/market_data.json")


if __name__ == "__main__":
    main()
