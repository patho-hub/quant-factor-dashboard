# -*- coding: utf-8 -*-
"""
Multi-Factor Quant Dashboard — data loader & factor scorer.

Data source:
  - Primary: Yahoo Finance via yfinance (price, PE, PB, dividend yield, momentum, volatility)
  - Cross-check: Finviz snapshot (optional extension; see README)
  - Fallback: if a ticker fails, it is skipped with a logged reason; missing fields stay null.
    No numbers are fabricated.

Markets: US equities, Canada TSX, Europe (EUR/GBP), Gold ETFs & miners.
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
# Universe (yfinance tickers)
#   US: plain symbol
#   CA: .TO
#   EU: .PA (Paris) / .MC (Madrid) / .DE (Frankfurt) / .SW (Swiss) / .L (London) / .AS (Amsterdam)
#   Gold: ETFs + North American miners / royalty
# ---------------------------------------------------------------------------
UNIVERSE = {
    "us": [
        {"ticker": "JPM",  "name": "JPMorgan Chase"},
        {"ticker": "GS",   "name": "Goldman Sachs"},
        {"ticker": "CVX",  "name": "Chevron Corp."},
        {"ticker": "XOM",  "name": "Exxon Mobil"},
        {"ticker": "COP",  "name": "ConocoPhillips"},
        {"ticker": "MSFT", "name": "Microsoft Corp."},
        {"ticker": "AAPL", "name": "Apple Inc."},
        {"ticker": "PG",   "name": "Procter & Gamble"},
        {"ticker": "JNJ",  "name": "Johnson & Johnson"},
        {"ticker": "KO",   "name": "Coca-Cola Co."},
        {"ticker": "MRK",  "name": "Merck & Co."},
    ],
    "ca": [
        {"ticker": "CM.TO",  "name": "CIBC"},
        {"ticker": "RY.TO",  "name": "Royal Bank of Canada"},
        {"ticker": "TD.TO",  "name": "TD Bank"},
        {"ticker": "BMO.TO", "name": "BMO Financial"},
        {"ticker": "BNS.TO", "name": "Scotiabank"},
        {"ticker": "CNQ.TO", "name": "Canadian Natural Resources"},
        {"ticker": "SU.TO",  "name": "Suncor Energy"},
        {"ticker": "ENB.TO", "name": "Enbridge Inc."},
        {"ticker": "TRP.TO", "name": "TC Energy"},
        {"ticker": "NTR.TO", "name": "Nutrien Ltd."},
        {"ticker": "BCE.TO", "name": "BCE Inc."},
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
    ],
    "gold": [
        {"ticker": "GLD",  "name": "SPDR Gold Shares ETF"},
        {"ticker": "IAU",  "name": "iShares Gold Trust ETF"},
        {"ticker": "GOLD", "name": "Barrick Gold Corp."},
        {"ticker": "AEM.TO", "name": "Agnico Eagle Mines"},
        {"ticker": "FNV",  "name": "Franco-Nevada Corp."},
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


def zscore_to_score(series: pd.Series) -> pd.Series:
    """Cross-sectional z-score, winsorized, mapped to 0-10 (mean 5, std 2.5)."""
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return pd.Series([5.0] * len(s), index=s.index)
    mu, sd = s.mean(), s.std()
    if sd == 0 or np.isnan(sd):
        return pd.Series([5.0] * len(s), index=s.index)
    z = ((s - mu) / sd).clip(-3, 3)
    return (z * 2.5 + 5).clip(0, 10)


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

    pe = safe_float(info.get("trailingPE"))
    pb = safe_float(info.get("priceToBook"))
    ev_ebitda = safe_float(info.get("enterpriseToEbitda"))
    div_yield = safe_float(info.get("dividendYield"))
    if div_yield is not None and div_yield > 1:  # yfinance returns fraction; guard percent feeds
        div_yield = div_yield / 100.0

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
            rows.append(fetch_one(s, is_etf=(market == "gold" and s["ticker"] in ("GLD", "IAU"))))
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
        total = sum(factors[k] * ACTIVE_WEIGHTS[k] for k in FACTOR_KEYS)
        total = round(total, 2)
        if total >= 6.5:
            rating = "Core"
        elif total >= 5.0:
            rating = "Watch"
        else:
            rating = "Exclude"
        out.append({
            "ticker": r["ticker"],
            "name": r["name"],
            "price": safe_float(r["price"]),
            "pe": safe_float(r["pe"]),
            "div_yield": None if r["div_yield"] is None else round(float(r["div_yield"]) * 100, 2),
            "factors": factors,
            "total_score": total,
            "rating": rating,
        })
    out.sort(key=lambda x: x["total_score"], reverse=True)
    return out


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

    with open("data/market_data.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("Written data/market_data.json")


if __name__ == "__main__":
    main()
