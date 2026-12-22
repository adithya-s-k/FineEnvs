"""A tiny library (3 companies, a few filings) and two tasks, built with the real index schema."""

import json
import sqlite3
from pathlib import Path

from widesec.build.index import SCHEMA

COMPANIES = [
    ("AAA", 1, "Alpha Medical Corp", "3841", "SURGICAL & MEDICAL INSTRUMENTS", "MA"),
    ("BBB", 2, "Beta Devices Inc", "3841", "SURGICAL & MEDICAL INSTRUMENTS", "MA"),
    ("CCC", 3, "Gamma Software Inc", "7372", "SERVICES-PREPACKAGED SOFTWARE", "CA"),
]
CHUNKS = [
    # chunk_id, accn, ticker, company, form, date, i, item, text
    ("a-0", "0001-25-000001", "AAA", "Alpha Medical Corp", "10-K", "2025-02-20", 0, "",
     "Company: Alpha Medical Corp\nFiling Date: 2025-02-20\nForm: 10-K\n---\nAlpha Medical Corp, Acton, Massachusetts. Auditor: Ernst & Young LLP."),
    ("a-1", "0001-25-000001", "AAA", "Alpha Medical Corp", "10-K", "2025-02-20", 1, "",
     "Company: Alpha Medical Corp\nFiling Date: 2025-02-20\nForm: 10-K\n---\nConsolidated Statements of Operations\n(In thousands)\n 2024 2023\nRevenues\n$\n 120,500\n$\n 100,000\nResearch and development\n 20,100\n 18,000\nNet loss\n(5,250\n)\n(7,000\n)"),
    ("b-0", "0002-25-000002", "BBB", "Beta Devices Inc", "10-K", "2025-03-01", 0, "",
     "Company: Beta Devices Inc\nFiling Date: 2025-03-01\nForm: 10-K\n---\nBeta Devices Inc. Total revenue was $56.3 million in 2024. Research and development expenses were $9.8 million."),
    ("b-1", "0002-25-000002", "BBB", "Beta Devices Inc", "10-K", "2025-03-01", 1, "",
     "Company: Beta Devices Inc\nFiling Date: 2025-03-01\nForm: 10-K\n---\nRevenue 56,300 48,000\nResearch and development 9,800 9,000\nNet income 1,200 (400)\nOur auditor is KPMG LLP."),
    ("b-2", "0002-25-000099", "BBB", "Beta Devices Inc", "8-K", "2025-05-01", 0, "Item 5.02",
     "Company: Beta Devices Inc\nFiling Date: 2025-05-01\nForm: 8-K\nItem: Item 5.02\n---\nOn April 28, 2025 the Chief Financial Officer resigned."),
    ("c-0", "0003-25-000003", "CCC", "Gamma Software Inc", "10-K", "2025-02-11", 0, "",
     "Company: Gamma Software Inc\nFiling Date: 2025-02-11\nForm: 10-K\n---\nRevenues 120,500 (in thousands). Gamma is a software company."),
]
TASKS = [
    {"id": "fx-medium", "tier": "medium", "columns": ["revenue", "rd", "auditor"],
     "request": "List every surgical and medical instrument maker (SIC 3841) headquartered in Massachusetts, with total revenue, R&D expense and auditor.",
     "rows": [
         {"cik": 1, "ticker": "AAA", "tickers": ["AAA"], "name": "Alpha Medical Corp", "cells": {
             "revenue": {"kind": "money", "gold": 120500000, "alts": [], "evidence": ["a-1"], "accn": "0001-25-000001"},
             "rd": {"kind": "money", "gold": 20100000, "alts": [], "evidence": ["a-1"], "accn": "0001-25-000001"},
             "auditor": {"kind": "text", "gold": "Ernst & Young LLP", "alts": [], "evidence": ["a-0"], "accn": "0001-25-000001"}}},
         {"cik": 2, "ticker": "BBB", "tickers": ["BBB"], "name": "Beta Devices Inc", "cells": {
             "revenue": {"kind": "money", "gold": 56300000, "alts": [], "evidence": ["b-0", "b-1"], "accn": "0002-25-000002"},
             "rd": {"kind": "money", "gold": 9800000, "alts": [], "evidence": ["b-0", "b-1"], "accn": "0002-25-000002"},
             "auditor": {"kind": "text", "gold": "KPMG LLP", "alts": [], "evidence": ["b-1"], "accn": "0002-25-000002"}}}]},
    {"id": "fx-easy", "tier": "easy", "columns": ["net_income"],
     "request": "Give net income (loss) for Alpha Medical Corp and Beta Devices Inc.",
     "rows": [
         {"cik": 1, "ticker": "AAA", "tickers": ["AAA"], "name": "Alpha Medical Corp", "cells": {
             "net_income": {"kind": "money", "gold": -5250000, "alts": [], "evidence": ["a-1"], "accn": "0001-25-000001"}}},
         {"cik": 2, "ticker": "BBB", "tickers": ["BBB"], "name": "Beta Devices Inc", "cells": {
             "net_income": {"kind": "money", "gold": 1200000, "alts": [], "evidence": ["b-1"], "accn": "0002-25-000002"}}}]},
]


def build(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    db = root / "widesec.sqlite"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)", [(i + 1, *c) for i, c in enumerate(CHUNKS)])
    con.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
    filings = {}
    for c in CHUNKS:
        f = filings.setdefault(c[1], [c[1], c[2], c[3], c[4], c[5], 0, set()])
        f[5] += 1
        if c[7]:
            f[6].add(c[7])
    con.executemany("INSERT INTO filings VALUES (?,?,?,?,?,?,?)",
                    [(*f[:6], json.dumps(sorted(f[6]))) for f in filings.values()])
    con.executemany("INSERT INTO companies VALUES (?,?,?,?,?,?,?,?,?)",
                    [(t, cik, n, sic, d, st, "[]", 2, json.dumps({"10-K": 1})) for t, cik, n, sic, d, st in COMPANIES])
    con.commit()
    con.close()
    tdir = root / "tasks"
    tdir.mkdir(exist_ok=True)
    with open(tdir / "bench.jsonl", "w") as f:
        for t in TASKS:
            f.write(json.dumps(t) + "\n")
    return db, tdir
