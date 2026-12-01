# -*- coding: utf-8 -*-
"""
fetch_edgar.py — SEC EDGAR point-in-time fundamentals for the quant-factor-dashboard
US universe (59 tickers).

Sources (no API key needed):
  - Ticker -> CIK map: https://www.sec.gov/files/company_tickers.json
  - Company facts:     https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
                       (CIK zero-padded to 10 digits)

Rules:
  - Descriptive User-Agent (SEC requires it).
  - SEC fair-access guidance is 10 req/s max; we pace ~0.3 s between requests.
  - Every raw companyfacts JSON is cached under data/raw/CIK##########.json.
    Refresh policy (dashboard version): a cached file is reused only
    while it is younger than REFRESH_DAYS (default 1 — the daily workflow
    re-downloads every CIK each run, ~160 s for 59 CIKs, so new 10-Q/10-K
    filings land the next day). A download failure falls back to the
    cached file when one exists (logged as a warning); only a ticker with
    no cache at all is skipped. Set EDGAR_REFRESH_DAYS=365 to force
    cache-only operation (local verification). The prototype's
    never-refetch cache is NOT used here — it would go stale in Actions.
  - Extraction is point-in-time: each fact carries its "filed" date
    (availability) and "end" (period end). ALL (end, filed) pairs are kept —
    10-Q/10-K filings repeat prior-year figures as comparatives, so keeping
    only the latest-filed value would leak restated/comparative values into
    earlier signal dates. PIT selection (latest filed <= signal date) happens
    in factors.py.
  - Quarterly vs YTD: companyfacts carries both quarter-only values
    (frame like "CY2025Q1") and cumulative YTD values (frame null) for the
    same period end. The "frame" and "fp" fields are stored so factors.py
    can tell them apart. Missing data = null, never fabricated.

Tag fallback chains (per field; rows from ALL tags in the chain are
merged, earliest chain position winning a key conflict — filers switch
tags over time, e.g. NVDA revenue, Alphabet revenue in 2025, Broadcom
net income; see TAG_MAP). Single-tag selection is WRONG in both forms:
first-tag-wins misses later tags, and most-distinct-ends-wins picks a
stale pre-2018 tag (SalesRevenueNet) whose history is longer than the
current tag's — that corrupted 14 of 59 revenue series in the first run.
Merging is safe because retagged line items carry identical values
(verified: Alphabet RevenueFromContractWithCustomerExcludingAssessedTax
vs Revenues agree on all 12 overlapping keys; Broadcom NetIncomeLoss
vs ProfitLoss agree where both report the same period).
Debt is extracted as three separate series (long-term, current, total) so
factors.py can combine LongTermDebt + DebtCurrent per period end without
double-counting (Debt alone is total debt).

Output: data/facts_parsed.json — per ticker, per field, a list of
  {"end", "filed", "val", "form", "fp", "frame", "tag", "unit"}
plus a tag-usage summary and coverage counts.
"""

import json
import os
import re
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data" / "raw"
OUT_PATH = BASE / "data" / "facts_parsed.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{}.json"
UA = "quant-factor-dashboard research contact patrickho@muse.ai"
SLEEP_S = 0.3

# A cached raw file younger than this (days) is reused; older files are
# re-downloaded. Default 1: the daily workflow refreshes every CIK every
# run. Override with EDGAR_REFRESH_DAYS (e.g. 365 for cache-only runs).
REFRESH_DAYS = int(os.environ.get("EDGAR_REFRESH_DAYS", "1"))


def _is_fresh(path: Path) -> bool:
    try:
        age_days = (time.time() - path.stat().st_mtime) / 86400.0
    except OSError:
        return False
    return age_days < REFRESH_DAYS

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

# XOM: SEC's company_tickers.json maps XOM to CIK 2115436 (ExxonMobil
# Holdings Corp, the post-reorganisation holding-company registrant), whose
# companyfacts history only starts ~2024. The operating company's full
# history is under CIK 0000034088 (Exxon Mobil Corp, same economic entity,
# predecessor registrant). Use 34088 so the backtest window has data.
CIK_OVERRIDE = {"XOM": "0000034088"}

# Extra CIKs whose facts are merged into the same ticker (same economic
# entity, different registrant). XOM's operating-company CIK 34088 stops
# receiving new filings after Q1 2026; the holding-company CIK 2115436
# carries 2024 onward. Merging both gives full coverage.
CIK_EXTRA = {"XOM": ["0002115436"]}

# Field -> ordered XBRL tag fallback chain (us-gaap namespace unless noted).
TAG_MAP = {
    "revenues": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",  # Valero
        "Revenues",
        "RevenuesNetOfInterestExpense",  # Goldman Sachs (total net revenues)
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],  # Broadcom reports ProfitLoss
    "assets": ["Assets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "debt_lt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "debt_current": ["DebtCurrent"],
    "debt_total": ["Debt", "DebtLongtermAndShorttermCombinedAmount"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "shares": [
        "CommonStockSharesOutstanding",
        "EntityCommonStockSharesOutstanding",  # dei namespace
    ],
}

SHARE_NS = {"EntityCommonStockSharesOutstanding": "dei"}

FRAME_Y = re.compile(r"^CY(\d{4})$")

# (ticker, field) pairs whose contemporaneous frame=None 10-Q value is a
# TRAILING-TWELVE-MONTHS figure, not the YTD cumulative PitSeries expects.
# Amazon's 10-Q NetIncomeLoss: the frame=None 10-Q value equals the TTM
# (verified exactly for 7/7 quarter ends 2024-03-31..2026-06-30 against the
# frame-tagged quarter values; e.g. Q1 2025 frame=None $65.944B = TTM,
# quarter $17.127B). Feeding it to the YTD-diff as if it were YTD produced
# YoY deltas as "quarters" (Q2 2024 $6.735B = $13.485B - $6.750B) and a
# corrupted AMZN net-income TTM ($114.761B at 2025-06-30 vs true $65.944B).
# For these pairs _extract_facts marks the TTM-carrying row per quarter end
# with ttm_anchor=True (annual-frame CY#### rows preferred over frame=None
# rows where both exist for an end — Q3 2026 has both: CY2026 $134.779B is
# the TTM, frame=None $113.587B is the YTD). factors.py PitSeries then uses
# the anchors as the TTM directly instead of deriving quarters from them.
# The list is regenerable with scripts/audit_ttm_quirk.py (diagnostic:
# frame=None 10-Q value vs TTM from frame-tagged quarters, fiscal-year ends
# excluded, flag at >=5 hits and >=25% of checked ends). Only AMZN
# net_income flags systematically; COST's hits are fiscal-year ends
# (TTM == FY by definition) and ABBV/NKE/SBUX are 2-3 old noisy hits.
TTM_QUIRK = {("AMZN", "net_income")}


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _extract_facts(payload, field, ticker=None):
    """All (end, filed, form, frame) entries for one field, merged across
    every tag in the chain.

    Filers switch tags over time — NVDA revenue (FY2022), Alphabet revenue
    (Q2 2025: RevenueFromContractWithCustomerExcludingAssessedTax ->
    Revenues), Broadcom net income (NetIncomeLoss -> ProfitLoss), and the
    ASC 606 switch in 2018 (SalesRevenueNet -> the RevenueFromContract...
    tags). No single tag covers a switcher's full history, so rows from
    ALL chain tags are merged. Dedup is on the full key (end, filed, form,
    frame): the earliest chain position wins a key, and cross-tag value
    conflicts on the same key are counted. Conflicts are EXPECTED and mostly
    benign: the same (end, filed, form, frame=None) key often carries both
    the YTD cumulative and the quarter-only value (the API does not always
    populate frame), so two tags can disagree on a key while each is
    internally consistent, and equity/debt tags differ by noncontrolling
    interest or current portion. The merge keeps the earliest-chain tag's
    value, which is the YTD cumulative after the within-tag larger-abs
    rule — the representation PitSeries expects for frame=None 10-Q
    entries. A large conflict count is therefore diagnostic, not an error
    signal; correctness is validated by the SimFin cross-check and the
    spot checks, not by the conflict count.
    Within one tag, if two different values share the full key (different
    contexts in one filing — in practice the YTD cumulative vs the
    quarter-only value, both frame=None), the larger absolute value is
    kept (the cumulative) and the collision is counted.
    Returns (rows, collisions, cross_tag_conflicts).
    """
    facts = payload.get("facts", {})
    merged = {}       # key -> (chain_pos, row)
    collisions = 0
    conflicts = 0
    for pos, tag in enumerate(TAG_MAP[field]):
        ns = SHARE_NS.get(tag, "us-gaap")
        node = facts.get(ns, {}).get(tag)
        if not node:
            continue
        for unit, entries in (node.get("units", {}) or {}).items():
            for e in entries:
                try:
                    val = float(e["val"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not e.get("end") or not e.get("filed"):
                    continue
                row = {
                    "end": e["end"],
                    "filed": e["filed"],
                    "val": val,
                    "form": e.get("form"),
                    "fp": e.get("fp"),
                    "frame": e.get("frame"),
                    "tag": tag,
                    "unit": unit,
                }
                key = (row["end"], row["filed"], row["form"], row["frame"])
                if key not in merged:
                    merged[key] = (pos, row)
                else:
                    prev_pos, prev_row = merged[key]
                    if pos < prev_pos:
                        if prev_row["val"] != val:
                            conflicts += 1
                        merged[key] = (pos, row)
                    elif prev_row["val"] != val:
                        if pos == prev_pos:
                            collisions += 1
                            if abs(val) > abs(prev_row["val"]):
                                merged[key] = (pos, row)
                        else:
                            conflicts += 1
    out = sorted((row for _, row in merged.values()),
                 key=lambda x: (x["end"], x["filed"]))
    n_anchor = 0
    if (ticker, field) in TTM_QUIRK:
        # TTM-anchor marking (see TTM_QUIRK): for each 10-Q quarter end,
        # the row carrying the TTM is the annual-frame (CY####) row if one
        # exists, else the frame=None row. Marked rows carry
        # ttm_anchor=True; factors.py uses them as the TTM directly.
        by_end = {}
        for r in out:
            if r.get("form") == "10-Q" and r.get("fp") in ("Q1", "Q2", "Q3"):
                by_end.setdefault(r["end"], []).append(r)
        for rows in by_end.values():
            annual = [r for r in rows
                      if r.get("frame") and FRAME_Y.match(r["frame"])]
            chosen = annual if annual else [r for r in rows
                                            if r.get("frame") is None]
            for r in chosen:
                r["ttm_anchor"] = True
                n_anchor += 1
    return out, collisions, conflicts, n_anchor


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[fetch] ticker map: {TICKERS_URL}")
    tickers_json = _get_json(TICKERS_URL)
    cik_by_ticker = {}
    for rec in tickers_json.values():
        cik_by_ticker[rec["ticker"]] = str(rec["cik_str"]).zfill(10)
    cik_by_ticker.update(CIK_OVERRIDE)
    missing_cik = [t for t in US_TICKERS if t not in cik_by_ticker]
    print(f"[fetch] tickers in SEC map: {len(US_TICKERS) - len(missing_cik)}/{len(US_TICKERS)}"
          f"  missing: {missing_cik}  overrides: {CIK_OVERRIDE}")

    parsed = {}
    tag_usage = {}
    total_collisions = 0
    total_conflicts = 0
    for i, ticker in enumerate(US_TICKERS):
        cik = cik_by_ticker.get(ticker)
        if not cik:
            parsed[ticker] = {"cik": None, "error": "no CIK in company_tickers.json",
                              "fields": {}}
            continue
        raw_path = RAW_DIR / f"CIK{cik}.json"
        payload = None
        if raw_path.exists() and _is_fresh(raw_path):
            payload = json.loads(raw_path.read_text())
            print(f"[{i+1}/{len(US_TICKERS)}] {ticker} CIK{cik} — cached (fresh)")
        else:
            try:
                payload = _get_json(FACTS_URL.format(cik))
                raw_path.write_text(json.dumps(payload))
                print(f"[{i+1}/{len(US_TICKERS)}] {ticker} CIK{cik} — fetched "
                      f"({raw_path.stat().st_size/1024:.0f} KB)")
                time.sleep(SLEEP_S)
            except Exception as e:  # noqa: BLE001 - fall back to cache, else skip ticker
                if raw_path.exists():
                    payload = json.loads(raw_path.read_text())
                    print(f"[{i+1}/{len(US_TICKERS)}] {ticker} CIK{cik} — fetch failed "
                          f"({e}); using stale cache")
                else:
                    print(f"[{i+1}/{len(US_TICKERS)}] {ticker} CIK{cik} — fetch failed "
                          f"({e}); no cache, ticker skipped")
                    parsed[ticker] = {"cik": cik, "error": f"fetch failed: {e}",
                                      "fields": {}}
                    continue

        entry = {"cik": cik, "name": payload.get("entityName"), "fields": {}}
        for extra_cik in CIK_EXTRA.get(ticker, []):
            extra_path = RAW_DIR / f"CIK{extra_cik}.json"
            extra = None
            if extra_path.exists() and _is_fresh(extra_path):
                extra = json.loads(extra_path.read_text())
                print(f"[{i+1}/{len(US_TICKERS)}] {ticker} extra CIK{extra_cik} — cached (fresh)")
            else:
                try:
                    extra = _get_json(FACTS_URL.format(extra_cik))
                    extra_path.write_text(json.dumps(extra))
                    print(f"[{i+1}/{len(US_TICKERS)}] {ticker} extra CIK{extra_cik} — fetched "
                          f"({extra_path.stat().st_size/1024:.0f} KB)")
                    time.sleep(SLEEP_S)
                except Exception as e:  # noqa: BLE001 - fall back to cache, else skip extra CIK
                    if extra_path.exists():
                        extra = json.loads(extra_path.read_text())
                        print(f"[{i+1}/{len(US_TICKERS)}] {ticker} extra CIK{extra_cik} — "
                              f"fetch failed ({e}); using stale cache")
                    else:
                        print(f"[{i+1}/{len(US_TICKERS)}] {ticker} extra CIK{extra_cik} — "
                              f"fetch failed ({e}); no cache, extra CIK skipped")
                        continue
            for ns, tags in (extra.get("facts", {}) or {}).items():
                for tag, node in tags.items():
                    for unit, entries in (node.get("units", {}) or {}).items():
                        payload.setdefault("facts", {}).setdefault(ns, {}).setdefault(
                            tag, {}).setdefault("units", {}).setdefault(
                            unit, []).extend(entries)
        for field in TAG_MAP:
            rows, coll, conf, n_anchor = _extract_facts(payload, field, ticker)
            total_collisions += coll
            total_conflicts += conf
            if n_anchor:
                print(f"[{i+1}/{len(US_TICKERS)}] {ticker} {field}: "
                      f"{n_anchor} TTM-anchor rows marked")
            entry["fields"][field] = rows
            used_tags = sorted({r["tag"] for r in rows})
            tag_usage.setdefault(ticker, {})[field] = used_tags
        parsed[ticker] = entry

    OUT_PATH.write_text(json.dumps(parsed, indent=1))
    print(f"[fetch] wrote {OUT_PATH}")
    print(f"[fetch] elapsed {time.time() - t0:.1f}s; same-key value collisions: {total_collisions}; "
          f"cross-tag conflicts: {total_conflicts}")

    for t in parsed:
        used = tag_usage.get(t, {})
        missing = [f for f in TAG_MAP if not used.get(f)]
        counts = {f: len(parsed[t]["fields"].get(f, [])) for f in TAG_MAP}
        print(f"[tag] {t}: counts={counts} MISSING={missing} "
              f"tags={ {f: used.get(f) for f in TAG_MAP if used.get(f)} }")


if __name__ == "__main__":
    main()
