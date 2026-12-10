"""The search index the env's tools read: one SQLite file with every chunk, an FTS5 full-text index (BM25 ranking,
Porter stemming) and a company directory shaped like EDGAR company search (name, ticker, CIK, industry code,
location state). No XBRL values go in here: the agent finds numbers only by reading filings.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

SCHEMA = """
PRAGMA journal_mode=OFF;
PRAGMA synchronous=OFF;
CREATE TABLE chunks(rowid INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, accn TEXT, ticker TEXT, company TEXT,
                    form TEXT, filing_date TEXT, chunk_i INTEGER, item TEXT, text TEXT);
CREATE VIRTUAL TABLE fts USING fts5(text, company, ticker, form, content='chunks', content_rowid='rowid',
                                   tokenize='porter unicode61');
CREATE TABLE companies(ticker TEXT PRIMARY KEY, cik INTEGER, name TEXT, sic TEXT, sic_description TEXT,
                       state TEXT, former_names TEXT, n_filings INTEGER, forms TEXT);
CREATE TABLE filings(accn TEXT PRIMARY KEY, ticker TEXT, company TEXT, form TEXT, filing_date TEXT, n_chunks INTEGER,
                     items TEXT);
"""

_HEAD = re.compile(r"^Company: (.*)\nFiling Date: (.*)\nForm: (.*)\n(?:Item: (.*)\n)?", re.M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    db = d / "index" / "widesec.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    pf = pq.ParquetFile(d / "corpus" / "chunks.parquet")
    names: dict[str, Counter] = defaultdict(Counter)
    items: dict[str, set] = defaultdict(set)
    rowid = 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i).to_pydict()
        rows = []
        for cid, acc, tk, fm, fd, ci, text in zip(t["chunk_id"], t["accn"], t["ticker"], t["form"], t["filing_date"],
                                                   t["chunk_i"], t["text"]):
            m = _HEAD.match(text)
            company = m.group(1).strip() if m else ""
            item = (m.group(4) or "").strip() if m else ""
            names[tk.upper()][company] += 1
            if item:
                items[acc].add(item)
            rowid += 1
            rows.append((rowid, cid, acc, tk.upper(), company, fm, fd, ci, item, text))
        con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        if i % 10 == 0:
            print(f"row group {i}/{pf.num_row_groups}: {rowid:,} chunks", flush=True)
    con.commit()
    print("building FTS index", flush=True)
    con.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
    con.execute("INSERT INTO fts(fts) VALUES ('optimize')")
    con.commit()
    con.execute("CREATE INDEX chunks_accn ON chunks(accn, chunk_i)")
    con.execute("CREATE INDEX chunks_ticker ON chunks(ticker)")

    filings = pq.read_table(d / "corpus" / "filings.parquet").to_pylist()
    by_t = defaultdict(list)
    for f in filings:
        by_t[f["ticker"].upper()].append(f)
    con.executemany("INSERT INTO filings VALUES (?,?,?,?,?,?,?)", [
        (f["accn"], f["ticker"].upper(), names[f["ticker"].upper()].most_common(1)[0][0] if names[f["ticker"].upper()] else "",
         f["form"], f["filing_date"], f["n_chunks"], json.dumps(sorted(items.get(f["accn"], set())))) for f in filings])

    tickers = {v["ticker"].upper(): int(v["cik_str"]) for v in json.loads((d / "sec" / "company_tickers.json").read_text()).values()}
    uni = {r["ticker"]: r for r in pq.read_table(d / "build" / "universe.parquet").to_pylist()} \
        if (d / "build" / "universe.parquet").exists() else {}
    rows = []
    for t, fs in by_t.items():
        u = uni.get(t)
        cik = u["cik"] if u else tickers.get(t)
        sub = {}
        if cik and (d / "sec" / "submissions" / f"{cik}.json").exists():
            sub = json.loads((d / "sec" / "submissions" / f"{cik}.json").read_text())
        name = sub.get("name") or (names[t].most_common(1)[0][0] if names[t] else t)
        biz = (sub.get("addresses") or {}).get("business") or {}
        rows.append((t, cik, name, str(sub.get("sic") or ""), sub.get("sicDescription") or "", biz.get("stateOrCountry") or "",
                     json.dumps([x.get("name") for x in sub.get("formerNames") or []]), len(fs),
                     json.dumps(dict(Counter(f["form"] for f in fs)))))
    con.executemany("INSERT INTO companies VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.execute("VACUUM")
    con.close()
    print(f"done: {rowid:,} chunks, {len(rows)} companies, {len(filings)} filings -> {db}")


if __name__ == "__main__":
    main()
