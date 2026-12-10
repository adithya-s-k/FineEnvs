"""Step 1 from the search index instead of the Harness-1 download: the chunks and filings the agents' tools serve,
exported as the parquet files the later steps read, so every evidence chunk id is one the index holds.

Writes <data>/corpus/chunks.parquet, <data>/corpus/filings.parquet and <data>/build/filings_8k.parquet (ticker,
filing date and item codes of every 8-K, for the event selectors).

    python -m widesec.build.from_index --db /data/index/widesec.sqlite --out <data>
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "corpus").mkdir(parents=True, exist_ok=True)
    (out / "build").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    writer, n = None, 0
    cur = con.execute("SELECT chunk_id, accn, ticker, form, filing_date, chunk_i, text FROM chunks ORDER BY rowid")
    while True:
        rows = cur.fetchmany(50_000)
        if not rows:
            break
        cols = list(zip(*rows))
        tab = pa.table({"chunk_id": list(cols[0]), "accn": list(cols[1]), "ticker": list(cols[2]), "form": list(cols[3]),
                        "filing_date": list(cols[4]), "chunk_i": [int(x) for x in cols[5]], "text": list(cols[6])})
        writer = writer or pq.ParquetWriter(out / "corpus" / "chunks.parquet", tab.schema, compression="zstd")
        writer.write_table(tab, row_group_size=20_000)
        n += len(rows)
        print(f"{n:,} chunks", flush=True)
    writer.close()
    f = con.execute("SELECT accn, ticker, form, filing_date, n_chunks, items FROM filings").fetchall()
    pq.write_table(pa.table({"accn": [r[0] for r in f], "ticker": [r[1] for r in f], "form": [r[2] for r in f],
                             "filing_date": [r[3] for r in f], "n_chunks": [r[4] for r in f]}),
                   out / "corpus" / "filings.parquet")
    k = [r for r in f if r[2] == "8-K"]
    pq.write_table(pa.table({"ticker": [r[1] for r in k], "filing_date": [r[3] for r in k], "items": [r[5] for r in k]}),
                   out / "build" / "filings_8k.parquet")
    print(f"chunks {n:,}, filings {len(f):,}, 8-K {len(k):,}")


if __name__ == "__main__":
    main()
