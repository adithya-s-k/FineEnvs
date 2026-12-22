"""Step 1-2 inputs: one row per chunk (text + metadata) and one row per filing, from the Harness-1 SEC corpus.

Writes <data>/corpus/chunks.parquet (chunk_id, accn, ticker, form, filing_date, chunk_i, text) and
<data>/corpus/filings.parquet (accn, ticker, form, filing_date, n_chunks).
"""

import argparse
import glob
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", required=True, help="snapshot dir of pat-jj/harness-1-train-data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(f"{a.h1}/corpora/sec/train/*.parquet"))
    writer = None
    filings: dict[str, dict] = {}
    n = 0
    for f in files:
        t = pq.read_table(f, columns=["chunk_id", "document_text", "metadata_json"]).to_pydict()
        meta = [json.loads(m) for m in t["metadata_json"]]
        cols = {
            "chunk_id": t["chunk_id"],
            "accn": [m["source"] for m in meta],
            "ticker": [m.get("ticker") or "" for m in meta],
            "form": [m.get("form_type") or "" for m in meta],
            "filing_date": [m.get("filing_date") or "" for m in meta],
            "chunk_i": [int(m.get("chunk_i", -1)) for m in meta],
            "text": t["document_text"],
        }
        tab = pa.table(cols)
        writer = writer or pq.ParquetWriter(out / "chunks.parquet", tab.schema, compression="zstd")
        writer.write_table(tab, row_group_size=20000)
        for acc, tk, fm, fd in zip(cols["accn"], cols["ticker"], cols["form"], cols["filing_date"]):
            r = filings.setdefault(acc, {"accn": acc, "ticker": tk, "form": fm, "filing_date": fd, "n_chunks": 0})
            r["n_chunks"] += 1
        n += len(meta)
        print(f"{Path(f).name}: {len(meta):,} chunks (total {n:,})", flush=True)
    writer.close()
    pq.write_table(pa.Table.from_pylist(list(filings.values())), out / "filings.parquet")
    print(f"chunks {n:,}  filings {len(filings):,}")


if __name__ == "__main__":
    main()
