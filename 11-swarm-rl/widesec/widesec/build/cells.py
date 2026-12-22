"""Steps 2-3: the company universe and its candidate cells.

Universe: every corpus company (ticker -> CIK) with at least one 10-K in the corpus, with the attributes tasks filter
on (industry code, HQ state, state of incorporation, exchange, fiscal year end, filer size, 2025 8-K item codes).

Candidate cells: for each corpus 10-K (and DEF 14A), each column's gold value, taken from the XBRL facts tagged in
exactly that filing (its accession number) for the fiscal period it covers. Values are not yet grounded in text.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..columns import COLUMNS, EXCHANGES, STATES


def _d(s: str) -> date:
    return date.fromisoformat(s)


def load_companies(d: Path):
    filings = pq.read_table(d / "corpus" / "filings.parquet").to_pylist()
    tickers = {v["ticker"].upper(): int(v["cik_str"]) for v in json.loads((d / "sec" / "company_tickers.json").read_text()).values()}
    sub_path = d / "sec" / "fsn_sub.parquet"
    adsh_cik = {}
    if sub_path.exists():
        for r in pq.read_table(sub_path, columns=["adsh", "cik"]).to_pylist():
            adsh_cik[r["adsh"]] = int(r["cik"])
    resolved_path = d / "sec" / "resolved.json"  # from EDGAR company search, see edgar.py
    resolved = {t.upper(): c for t, c in json.loads(resolved_path.read_text()).items() if c} if resolved_path.exists() else {}
    by_ticker = defaultdict(list)
    for f in filings:
        by_ticker[f["ticker"].upper()].append(f)
    ticker_cik, how = {}, Counter()
    for t, fs in by_ticker.items():
        if t in tickers:
            ticker_cik[t] = tickers[t]
            how["company_tickers"] += 1
            continue
        # not in today's ticker list (delisted, renamed, a unit or warrant): take the CIK the XBRL data sets record
        # for this ticker's own filings
        ciks = Counter(adsh_cik[f["accn"]] for f in fs if f["accn"] in adsh_cik)
        if ciks:
            ticker_cik[t] = ciks.most_common(1)[0][0]
            how["fsn_accession"] += 1
        elif t in resolved:
            if _lists_filing(d, resolved[t], fs):
                ticker_cik[t] = resolved[t]
                how["edgar_search"] += 1
            else:
                how["edgar_search_rejected"] += 1
    print("ticker -> CIK:", dict(how), "unmapped:", len(by_ticker) - len(ticker_cik))
    return filings, by_ticker, ticker_cik


def _lists_filing(d: Path, cik: int, fs: list[dict]) -> bool:
    """True if the EDGAR submissions record of `cik` lists one of this ticker's corpus filings. EDGAR's company search
    answers with whoever holds a ticker today, and an old ticker may since have passed to another company."""
    p = d / "sec" / "submissions" / f"{cik}.json"
    if not p.exists():
        return False
    recent = json.loads(p.read_text()).get("filings", {}).get("recent", {})
    accns = {a.replace("-", "") for a in recent.get("accessionNumber", [])}
    return any(f["accn"].replace("-", "") in accns for f in fs)


def company_record(sub: dict) -> dict:
    biz = (sub.get("addresses") or {}).get("business") or {}
    recent = (sub.get("filings") or {}).get("recent") or {}
    items_2025 = Counter()
    for form, fdate, items in zip(recent.get("form", []), recent.get("filingDate", []), recent.get("items", [])):
        if form == "8-K" and fdate.startswith("2025") and items:
            for it in items.split(","):
                items_2025[it.strip()] += 1
    return {
        "name": sub.get("name", ""),
        "sic": str(sub.get("sic") or ""),
        "sic_description": sub.get("sicDescription") or "",
        "hq_state": biz.get("stateOrCountry") or "",
        "hq_city_record": (biz.get("city") or "").title(),
        "incorporation_state_record": sub.get("stateOfIncorporation") or "",
        "exchanges": ",".join(e for e in (sub.get("exchanges") or []) if e),
        "fiscal_year_end": sub.get("fiscalYearEnd") or "",
        "entity_type": sub.get("entityType") or "",
        "category": sub.get("category") or "",
        "former_names": json.dumps([f.get("name") for f in sub.get("formerNames") or []]),
        "all_tickers": ",".join(sub.get("tickers") or []),
        "items_8k_2025": json.dumps(dict(items_2025)),
    }


def pick_fact(units: list[dict], accn: str, period: str, prior: bool = False):
    """The fact this filing reports for its own fiscal year: annual duration (330-400 days) or instant, latest end.
    With `prior`, the comparative fiscal year the same filing reports, ending 330-400 days before."""
    rows = [u for u in units if u.get("accn") == accn and u.get("form") in ("10-K", "10-K/A")]
    if period == "any":  # cover-page facts (public float, shares outstanding): one value in the filing, any date
        vals = {u["val"] for u in rows}
        if not vals:
            return None
        end = max(u["end"] for u in rows)
        return {"ambiguous": True, "end": end, "vals": sorted(vals)} if len(vals) != 1 else {"end": end, "val": rows[0]["val"]}
    if period == "duration":
        rows = [u for u in rows if u.get("start") and 330 <= (_d(u["end"]) - _d(u["start"])).days <= 400]
    else:
        rows = [u for u in rows if not u.get("start")]
    if not rows:
        return None
    end = max(u["end"] for u in rows)
    if prior:
        rows = [u for u in rows if 330 <= (_d(end) - _d(u["end"])).days <= 400]
        if not rows:
            return None
        end = max(u["end"] for u in rows)
    vals = {u["val"] for u in rows if u["end"] == end}
    if len(vals) != 1:
        return {"ambiguous": True, "end": end, "vals": sorted(vals)}
    return {"end": end, "val": rows[0]["val"] if len(rows) == 1 else next(iter(vals))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    filings, by_ticker, ticker_cik = load_companies(d)
    fsn_txt = defaultdict(dict)
    fsn_num = defaultdict(list)
    if (d / "sec" / "fsn_txt.parquet").exists():
        for r in pq.read_table(d / "sec" / "fsn_txt.parquet").to_pylist():
            if r["lang"] in ("", "en-US") and r["value"]:
                fsn_txt[r["adsh"]].setdefault(r["tag"], set()).add(r["value"].strip())
        for r in pq.read_table(d / "sec" / "fsn_num.parquet").to_pylist():
            fsn_num[r["adsh"]].append(r)
    fsn_sub = {}
    if (d / "sec" / "fsn_sub.parquet").exists():
        fsn_sub = {r["adsh"]: r for r in pq.read_table(d / "sec" / "fsn_sub.parquet").to_pylist()}

    universe, cells, stats = [], [], Counter()
    for ticker, fs in sorted(by_ticker.items()):
        cik = ticker_cik.get(ticker)
        if cik is None:
            stats["no_cik"] += 1
            continue
        tenks = sorted([f for f in fs if f["form"] == "10-K"], key=lambda f: f["filing_date"])
        if not tenks:
            stats["no_10k"] += 1
            continue
        sp = d / "sec" / "submissions" / f"{cik}.json"
        cp = d / "sec" / "companyfacts" / f"{cik}.json"
        if not sp.exists():
            stats["no_submissions"] += 1
            continue
        sub = json.loads(sp.read_text())
        rec = company_record(sub)
        if rec["entity_type"] and rec["entity_type"] != "operating":
            stats["not_operating"] += 1
            continue
        facts = json.loads(cp.read_text()).get("facts", {}) if cp.exists() else {}
        proxies = sorted([f for f in fs if f["form"] == "DEF 14A"], key=lambda f: f["filing_date"])
        forms = Counter(f["form"] for f in fs)
        universe.append({
            "cik": cik, "ticker": ticker, **rec,
            "tenk_accns": json.dumps([f["accn"] for f in tenks]),
            "proxy_accns": json.dumps([f["accn"] for f in proxies]),
            "n_filings": len(fs), "forms": json.dumps(dict(forms)),
            "afs": (fsn_sub.get(tenks[-1]["accn"]) or {}).get("afs", ""),
        })
        stats["companies"] += 1
        for f in tenks:
            acc = f["accn"]
            period_end = None
            for col in COLUMNS.values():
                if col.source != "10-K":
                    continue
                base = {"cik": cik, "ticker": ticker, "accn": acc, "form": "10-K", "filing_date": f["filing_date"],
                        "column": col.id, "kind": col.kind}
                if col.tags:
                    golds = []
                    for tag in col.tags:
                        units = ((facts.get(col.ns) or {}).get(tag) or {}).get("units", {}).get(col.unit, [])
                        p = pick_fact(units, acc, col.period, col.prior)
                        if p and not p.get("ambiguous"):
                            golds.append((tag, p["val"], p["end"]))
                        elif p:
                            stats["ambiguous_fact"] += 1
                    if not golds:
                        continue
                    tag, val, end = golds[0]
                    if abs(val) < col.min_abs:
                        stats["too_small"] += 1
                        continue
                    alts = sorted({g[1] for g in golds if g[2] == end})
                    cells.append({**base, "gold": json.dumps(val), "alts": json.dumps(alts), "tag": tag, "period_end": end})
                    period_end = period_end or end
                elif col.fsn_tag:
                    if col.kind == "text":
                        vals = fsn_txt.get(acc, {}).get(col.fsn_tag)
                        if not vals or len(vals) != 1:
                            stats[f"{col.id}_missing_or_multi"] += 1
                            continue
                        v = next(iter(vals))
                        alts = [v]
                        if col.id == "incorporation_state" and v.upper() in STATES:
                            alts = [STATES[v.upper()], v.upper()]
                            v = STATES[v.upper()]
                        if col.id == "exchange":
                            if v not in EXCHANGES:
                                stats["exchange_unknown"] += 1
                                continue
                            alts = EXCHANGES[v]
                            v = alts[0]
                        cells.append({**base, "gold": json.dumps(v), "alts": json.dumps(alts), "tag": col.fsn_tag,
                                      "period_end": ""})
                    else:
                        rows = [r for r in fsn_num.get(acc, []) if r["tag"] == col.fsn_tag and not r["segments"]]
                        vals = {float(r["value"]) for r in rows if r["value"]}  # empty = nil in the data set
                        if len(vals) != 1:
                            continue
                        v = next(iter(vals))
                        if v < col.min_abs:
                            continue
                        cells.append({**base, "gold": json.dumps(v), "alts": json.dumps([v]), "tag": col.fsn_tag,
                                      "period_end": ""})
        for f in proxies[-1:]:
            acc = f["accn"]
            names = fsn_txt.get(acc, {}).get("PeoName") or set()
            rows = [r for r in fsn_num.get(acc, []) if r["tag"] == "PeoTotalCompAmt" and r["value"]]
            if any(r["segments"] for r in rows) or len(names) > 1:
                stats["multi_peo"] += 1
                continue
            base = {"cik": cik, "ticker": ticker, "accn": acc, "form": "DEF 14A", "filing_date": f["filing_date"]}
            if rows:
                latest = max(r["ddate"] for r in rows)
                vals = {float(r["value"]) for r in rows if r["ddate"] == latest}
                if len(vals) == 1:
                    cells.append({**base, "column": "ceo_pay", "kind": "money", "gold": json.dumps(next(iter(vals))),
                                  "alts": json.dumps(sorted(vals)), "tag": "PeoTotalCompAmt",
                                  "period_end": f"{latest[:4]}-{latest[4:6]}-{latest[6:]}"})
            if len(names) == 1:
                n = next(iter(names))
                cells.append({**base, "column": "ceo_name", "kind": "text", "gold": json.dumps(n),
                              "alts": json.dumps([n]), "tag": "PeoName", "period_end": ""})
    out = d / "build"
    out.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(universe), out / "universe.parquet")
    pq.write_table(pa.Table.from_pylist(cells), out / "cells.parquet")
    print(dict(stats))
    print("cells by column:", dict(Counter(c["column"] for c in cells)))


if __name__ == "__main__":
    main()
