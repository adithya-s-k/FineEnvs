"""Step 5: task specs. A task is a row set (named companies, a structured filter, or an 8-K event filter), a few
columns, and the gold table built from grounded cells only. Wording is a fixed template per spec here; step 6
(`wording.py`) asks an LLM to rephrase it and checks the rephrasing round-trips to the same spec.

Rows are companies with exactly one 10-K in the library (so "the annual report filed in 2025" is unambiguous).
A gold row keeps only its grounded cells; ungrounded cells are neutral in the grade. A task needs at least 75% of
its row x column cells grounded.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from ..columns import COLUMNS

SIC_GROUPS = {  # 2-to-4-digit SIC prefixes with the plain-English name a request uses
    "283": "pharmaceutical and biological products makers", "2834": "pharmaceutical preparation makers",
    "2836": "biological products makers", "3841": "surgical and medical instrument makers",
    "384": "medical device and instrument makers", "357": "computer and office equipment makers",
    "367": "electronic component and semiconductor makers", "3674": "semiconductor makers",
    "737": "computer programming, software and data processing companies", "7372": "prepackaged software companies",
    "6022": "state commercial banks", "6021": "national commercial banks", "602": "commercial banks",
    "13": "oil and gas extraction companies", "1311": "crude petroleum and natural gas producers",
    "49": "electric, gas and sanitary services companies", "491": "electric utilities",
    "48": "communications companies", "481": "telephone communications companies",
    "28": "chemical and allied products makers", "35": "industrial machinery and equipment makers",
    "36": "electronic and electrical equipment makers", "38": "measuring, analyzing and controlling instrument makers",
    "50": "wholesale distributors (durable goods)", "51": "wholesale distributors (nondurable goods)",
    "58": "eating and drinking places (restaurants)", "59": "miscellaneous retailers", "56": "apparel and accessory stores",
    "63": "insurance carriers", "6331": "fire, marine and casualty insurers", "67": "holding and other investment offices",
    "6798": "real estate investment trusts", "65": "real estate companies", "73": "business services companies",
    "80": "health services companies", "87": "engineering, accounting, research and management services companies",
    "20": "food and kindred products makers", "37": "transportation equipment makers", "3714": "motor vehicle parts makers",
    "45": "air transportation companies", "40": "railroad companies", "42": "trucking and warehousing companies",
    "10": "metal mining companies", "33": "primary metal industries", "34": "fabricated metal products makers",
    "30": "rubber and plastics products makers", "26": "paper and allied products makers", "27": "printing and publishing companies",
    "79": "amusement and recreation services companies", "70": "hotels and lodging companies", "61": "non-depository credit institutions",
    "62": "security and commodity brokers and dealers", "64": "insurance agents and brokers", "15": "building construction contractors",
    "16": "heavy construction contractors", "17": "construction special trade contractors", "24": "lumber and wood products makers",
    "25": "furniture makers", "32": "stone, clay, glass and concrete products makers", "39": "miscellaneous manufacturers",
    "47": "transportation services companies", "52": "building materials and garden supply retailers",
    "53": "general merchandise stores", "54": "food stores", "55": "auto dealers and gasoline stations", "57": "home furniture and equipment stores",
    "72": "personal services companies", "75": "automotive repair and services companies", "78": "motion picture companies",
    "82": "educational services companies", "83": "social services companies",
}
STATE_NAMES = {"MA": "Massachusetts", "CA": "California", "NY": "New York", "TX": "Texas", "NJ": "New Jersey",
               "PA": "Pennsylvania", "IL": "Illinois", "FL": "Florida", "GA": "Georgia", "OH": "Ohio", "MN": "Minnesota",
               "CO": "Colorado", "WA": "Washington", "NC": "North Carolina", "VA": "Virginia", "MD": "Maryland",
               "MI": "Michigan", "CT": "Connecticut", "TN": "Tennessee", "UT": "Utah", "AZ": "Arizona", "WI": "Wisconsin",
               "MO": "Missouri", "IN": "Indiana", "NV": "Nevada", "OR": "Oregon", "DE": "Delaware", "LA": "Louisiana",
               "OK": "Oklahoma", "KY": "Kentucky", "SC": "South Carolina", "AL": "Alabama", "IA": "Iowa", "KS": "Kansas",
               "NH": "New Hampshire", "RI": "Rhode Island", "NE": "Nebraska", "ID": "Idaho", "AR": "Arkansas", "MS": "Mississippi"}
ITEMS = {"5.02": "a change of directors or officers (Item 5.02)", "1.01": "entry into a material definitive agreement (Item 1.01)",
         "2.02": "results of operations (Item 2.02)", "5.07": "the results of a shareholder vote (Item 5.07)",
         "8.01": "other events (Item 8.01)", "7.01": "a Regulation FD disclosure (Item 7.01)",
         "1.02": "termination of a material definitive agreement (Item 1.02)", "2.03": "a new direct financial obligation (Item 2.03)",
         "3.01": "a notice of delisting or failure to meet a listing rule (Item 3.01)", "5.03": "amendments to articles or bylaws (Item 5.03)",
         "2.01": "completion of an acquisition or disposition of assets (Item 2.01)", "1.05": "a material cybersecurity incident (Item 1.05)",
         "4.01": "a change in the company's certifying accountant (Item 4.01)", "3.02": "unregistered sales of equity securities (Item 3.02)"}
QUARTERS = {"Q1": ("2025-01-01", "2025-03-31"), "Q2": ("2025-04-01", "2025-06-30"), "Q3": ("2025-07-01", "2025-09-30"),
            "Q4": ("2025-10-01", "2025-12-31"), "H1": ("2025-01-01", "2025-06-30"), "H2": ("2025-07-01", "2025-12-31")}

MONEY_EASY = ["revenue", "net_income", "rd", "operating_income", "cash", "total_assets", "sga", "operating_cash_flow",
              "total_liabilities", "capex"]
TEXT = ["auditor", "hq_city", "incorporation_state", "auditor_city"]


def load(data: Path):
    uni = {r["cik"]: r for r in pq.read_table(data / "build" / "universe.parquet").to_pylist()}
    cells = pq.read_table(data / "build" / "grounded_cells.parquet").to_pylist()
    g: dict[int, dict[str, dict]] = defaultdict(dict)
    for c in cells:
        if c["status"] != "grounded":
            continue
        u = uni.get(c["cik"])
        if not u or len(json.loads(u["tenk_accns"])) != 1:
            continue
        g[c["cik"]][c["column"]] = c
    # computed growth: needs both years grounded
    for cik, cs in g.items():
        if "revenue" in cs and "revenue_prev" in cs:
            cur, prev = json.loads(cs["revenue"]["gold"]), json.loads(cs["revenue_prev"]["gold"])
            # growth is only defined when each year has one revenue figure (no competing revenue tags)
            if len(set(json.loads(cs["revenue"]["alts"]))) > 1 or len(set(json.loads(cs["revenue_prev"]["alts"]))) > 1:
                continue
            if prev and abs(prev) >= 1e5:
                cs["revenue_growth"] = {"column": "revenue_growth", "kind": "percent",
                                        "gold": json.dumps(round((cur - prev) / abs(prev) * 100, 2)), "alts": "[]",
                                        "support": [cur, prev], "evidence": json.dumps(
                                            json.loads(cs["revenue"]["evidence"]) + json.loads(cs["revenue_prev"]["evidence"])),
                                        "accn": cs["revenue"]["accn"]}
    con = sqlite3.connect(data / "index" / "widesec.sqlite")
    items = defaultdict(list)  # cik -> [(date, item)]
    tick_cik = {}
    for cik, u in uni.items():
        tick_cik[u["ticker"]] = cik
    for t, fd, its in con.execute("SELECT ticker, filing_date, items FROM filings WHERE form='8-K'"):
        cik = tick_cik.get(t)
        if cik:
            for it in json.loads(its or "[]"):
                code = it.replace("Item", "").strip()
                items[cik].append((fd, code))
    return uni, g, items


def gold_row(u: dict, cells: dict, columns: list[str]) -> dict:
    out = {}
    for c in columns:
        x = cells.get(c)
        if not x:
            continue
        e = {"kind": COLUMNS[c].kind if c in COLUMNS else x["kind"], "gold": json.loads(x["gold"]),
             "alts": json.loads(x["alts"]) if isinstance(x["alts"], str) else x["alts"],
             "evidence": json.loads(x["evidence"]), "accn": x["accn"]}
        if "support" in x:
            e["support"] = x["support"]
        out[c] = e
    return {"cik": u["cik"], "ticker": u["ticker"], "tickers": [t for t in (u["all_tickers"] or u["ticker"]).split(",") if t],
            "name": u["name"], "cells": out}


def coverage(rows: list[dict], columns: list[str]) -> float:
    return sum(len(r["cells"]) for r in rows) / max(1, len(rows) * len(columns))


def col_phrase(columns: list[str]) -> str:
    names = [COLUMNS[c].title for c in columns]
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]


def make_easy(rng, uni, g, n_rows=(3, 5)):
    # companies from one industry group, all requested cells grounded
    groups = defaultdict(list)
    for cik, cs in g.items():
        groups[uni[cik]["sic"][:2]].append(cik)
    for _ in range(200):
        grp = rng.choice([k for k, v in groups.items() if len(v) >= 6])
        cols = rng.sample(MONEY_EASY, rng.choice([2, 3]))
        pool = [c for c in groups[grp] if all(x in g[c] for x in cols)]
        k = rng.randint(*n_rows)
        if len(pool) < k:
            continue
        ciks = rng.sample(pool, k)
        rows = [gold_row(uni[c], g[c], cols) for c in ciks]
        names = [uni[c]["name"] for c in ciks]
        req = (f"For {', '.join(names[:-1])} and {names[-1]}, give the {col_phrase(cols)} for the fiscal year covered by "
               f"each company's annual report (Form 10-K) filed in 2025.")
        return {"tier": "easy", "spec": {"type": "named", "ciks": ciks, "columns": cols}, "columns": cols,
                "rows": rows, "request": req}
    return None


def filter_rows(uni, g, sic=None, state=None, inc=None):
    out = []
    for cik, u in uni.items():
        if len(json.loads(u["tenk_accns"])) != 1:
            continue
        if sic and not u["sic"].startswith(sic):
            continue
        if state and u["hq_state"] != state:
            continue
        out.append(cik)
    return out


_POOLS: dict = {}


def make_medium(rng, uni, g, lo=8, hi=16):
    key = ("medium", lo, hi)
    if key in _POOLS:
        return _medium_draw(rng, uni, g, _POOLS[key])
    cands = []
    for sic in SIC_GROUPS:
        rows = filter_rows(uni, g, sic=sic)
        if lo <= len(rows) <= hi:
            cands.append(({"sic": sic}, rows))
        for st in STATE_NAMES:
            r2 = [c for c in rows if uni[c]["hq_state"] == st]
            if lo <= len(r2) <= hi and len(sic) <= 3:
                cands.append(({"sic": sic, "state": st}, r2))
    _POOLS[key] = cands
    return _medium_draw(rng, uni, g, cands)


def _medium_draw(rng, uni, g, cands):
    for _ in range(200):
        f, ciks = rng.choice(cands)
        cols = rng.sample(MONEY_EASY[:7], rng.choice([1, 2])) + rng.sample(TEXT[:3], 1)
        if rng.random() < 0.5:
            cols += rng.sample([c for c in MONEY_EASY if c not in cols], 1)
        rows = [gold_row(uni[c], g.get(c, {}), cols) for c in ciks]
        if coverage(rows, cols) < 0.75:
            continue
        where = SIC_GROUPS[f["sic"]] + f" (SIC code {f['sic']}{'' if len(f['sic']) == 4 else 'x'})"
        if "state" in f:
            where += f" headquartered in {STATE_NAMES[f['state']]}"
        req = (f"List every {where} in the library that filed an annual report (Form 10-K) in 2025, with its "
               f"{col_phrase(cols)} as reported in that annual report.")
        return {"tier": "medium", "spec": {"type": "filter", **f, "columns": cols}, "columns": cols, "rows": rows,
                "request": req}
    return None


def make_hard(rng, uni, g, items, lo=16, hi=30):
    key = ("hard", lo, hi)
    if key in _POOLS:
        return _hard_draw(rng, uni, g, _POOLS[key])
    cands = []
    for sic in SIC_GROUPS:
        base = filter_rows(uni, g, sic=sic)
        if len(base) < lo:
            continue
        for code in ITEMS:
            for q, (a, b) in QUARTERS.items():
                rows = [c for c in base if any(a <= d <= b and it == code for d, it in items.get(c, []))]
                if lo <= len(rows) <= hi:
                    cands.append(({"sic": sic, "item": code, "period": q}, rows))
        if lo <= len(base) <= hi:
            cands.append(({"sic": sic}, base))
    _POOLS[key] = cands
    return _hard_draw(rng, uni, g, cands)


def _hard_draw(rng, uni, g, cands):
    for _ in range(60):
        f, ciks = rng.choice(cands)
        heavy = ["ceo_pay", "revenue_growth"]
        cols = [rng.choice(heavy)] + rng.sample(["net_income", "rd", "operating_cash_flow", "cash", "total_assets", "capex"], 1) \
            + rng.sample(TEXT[:2], 1)
        if rng.random() < 0.5:
            cols.append([h for h in heavy if h not in cols][0])
        rows = [gold_row(uni[c], g.get(c, {}), cols) for c in ciks]
        if coverage(rows, cols) < 0.75:
            continue
        what = SIC_GROUPS[f["sic"]] + f" (SIC code {f['sic']}{'' if len(f['sic']) == 4 else 'x'})"
        if "item" in f:
            a, b = QUARTERS[f["period"]]
            who = (f"every {what} in the library that filed a Form 8-K reporting {ITEMS[f['item']]} between {a} and {b}, "
                   f"and also filed an annual report (Form 10-K) in 2025")
        else:
            who = f"every {what} in the library that filed an annual report (Form 10-K) in 2025"
        extra = []
        if "ceo_pay" in cols:
            extra.append("CEO pay is the total compensation of the principal executive officer for the latest year in the "
                         "pay-versus-performance table of the company's 2025 proxy statement (DEF 14A)")
        if "revenue_growth" in cols:
            extra.append("revenue growth compares the fiscal year in the 2025 annual report with the prior year reported "
                         "in the same report, in percent")
        req = f"List {who}, with its {col_phrase(cols)}. Other columns come from that annual report." + (
            " Notes: " + "; ".join(extra) + "." if extra else "")
        return {"tier": "hard", "spec": {"type": "event" if "item" in f else "filter", **f, "columns": cols},
                "columns": cols, "rows": rows, "request": req}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40, help="candidates per tier")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="", help="task id prefix, e.g. 'train-'")
    ap.add_argument("--exclude", default="", help="tasks file whose companies+columns must not repeat (train vs bench)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    uni, g, items = load(Path(a.data))
    print(f"companies with grounded cells and one 10-K: {len(g)}")
    print("grounded cells per column:", dict(Counter(c for cs in g.values() for c in cs)))
    out, seen = [], set()
    bench_cells: set = set()
    if a.exclude:  # training data must not reuse benchmark specs, and may share at most 10% of its cells with it
        for l in open(a.exclude):
            bt = json.loads(l)
            seen.add(json.dumps(bt["spec"], sort_keys=True))
            bench_cells |= {(r["cik"], c) for r in bt["rows"] for c in r["cells"]}
        print(f"excluding {len(seen)} benchmark specs and {len(bench_cells)} benchmark cells")
    for tier, fn in (("easy", lambda: make_easy(rng, uni, g)), ("medium", lambda: make_medium(rng, uni, g)),
                     ("hard", lambda: make_hard(rng, uni, g, items))):
        k = misses = 0
        for _ in range(a.n * 20):
            if misses > 3000:  # the pool is exhausted for this tier
                break
            t = fn()
            if not t:
                misses += 1
                continue
            key = json.dumps(t["spec"], sort_keys=True)
            if key in seen:
                misses += 1
                continue
            if bench_cells:
                cells = [(r["cik"], c) for r in t["rows"] for c in r["cells"]]
                if cells and sum(x in bench_cells for x in cells) / len(cells) > 0.10:
                    misses += 1
                    continue
            misses = 0
            seen.add(key)
            k += 1
            t["id"] = f"{a.prefix}{tier}-{k:04d}"
            t["n_rows"], t["n_cells"] = len(t["rows"]), sum(len(r["cells"]) for r in t["rows"])
            t["coverage"] = round(coverage(t["rows"], t["columns"]), 3)
            out.append(t)
            if k >= a.n:
                break
        print(f"{tier}: {k} candidates", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    for tier in ("easy", "medium", "hard"):
        ts = [t for t in out if t["tier"] == tier]
        if ts:
            print(tier, "rows", sorted(t["n_rows"] for t in ts)[len(ts) // 2], "cells median",
                  sorted(t["n_cells"] for t in ts)[len(ts) // 2])


if __name__ == "__main__":
    main()
