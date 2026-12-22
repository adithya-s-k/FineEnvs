"""Step 4, the grounding gate: find each candidate cell's value in its own filing's text.

A money cell is grounded when its value (or an accepted alternative) is printed in the same table row or sentence
as its line-item label; every such chunk is kept as valid evidence. A text cell is grounded when the value appears
verbatim (case and punctuation aside). Cells found only as a bare number, or not at all, are kept in the output with
their status so the drop rate can be inspected, but tasks are built from grounded cells only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..columns import COLUMNS
from ..numbers import label_adjacent, matches, normalize_text, numbers

_CHUNKS: dict[str, list[tuple[str, str]]] = {}


def text_pattern(value: str) -> re.Pattern:
    toks = [re.escape(t) for t in re.split(r"[\s,.&]+", value.replace("&", " ")) if t and t.lower() not in ("and",)]
    return re.compile(r"\b" + r"[\s,.&]+(?:and\s+)?".join(toks) + r"\b", re.I)


def ground_cell(cell: dict, chunks: list[tuple[str, str, str, list]]) -> dict:
    """`chunks`: (chunk_id, raw text, normalised text, parsed numbers) for the cell's filing."""
    col = COLUMNS[cell["column"]]
    golds = [json.loads(cell["gold"])] + [g for g in json.loads(cell["alts"]) if g != json.loads(cell["gold"])]
    label_ev, weak_ev = [], []
    if col.kind == "text":
        pats = [text_pattern(str(g)) for g in golds]
        for cid, raw, _, _ in chunks:
            if any(p.search(raw) for p in pats):
                label_ev.append(cid)
        status = "grounded" if label_ev else "missing"
    elif col.source == "DEF 14A":
        # proxies print pay in whole dollars: require the exact figure, no unit guessing
        for cid, _, _, nums in chunks:
            if any(n.scale == 1.0 and n.decimals == 0 and abs(n.magnitude - abs(g)) < 0.5 for n in nums for g in golds):
                label_ev.append(cid)
        status = "grounded" if label_ev else "missing"
    else:
        lab = col.label_re
        fg = [float(g) for g in golds]
        for cid, _, t, nums in chunks:
            if not any(matches(n, g, kind=col.kind) for n in nums for g in fg):
                continue
            if any(label_adjacent(t, nums, lab, g, kind=col.kind) for g in fg):
                label_ev.append(cid)
            else:
                weak_ev.append(cid)
        status = "grounded" if label_ev else ("number_only" if weak_ev else "missing")
    return {**cell, "status": status, "evidence": json.dumps(label_ev), "weak_evidence": json.dumps(weak_ev[:50]),
            "n_weak": len(weak_ev), "n_filing_chunks": len(chunks)}


def work(args):
    accn, cells = args
    chunks = []
    for cid, raw in _CHUNKS.get(accn, []):
        t = normalize_text(raw)
        chunks.append((cid, raw, t, numbers(t)))
    return [ground_cell(c, chunks) for c in cells]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--procs", type=int, default=28)
    a = ap.parse_args()
    d = Path(a.data)
    cells = pq.read_table(d / "build" / "cells.parquet").to_pylist()
    accns = sorted({c["accn"] for c in cells})
    t = pq.read_table(d / "corpus" / "chunks.parquet", columns=["chunk_id", "accn", "text"],
                      filters=[("accn", "in", accns)])
    for cid, acc, text in zip(t.column("chunk_id").to_pylist(), t.column("accn").to_pylist(), t.column("text").to_pylist()):
        _CHUNKS.setdefault(acc, []).append((cid, text))
    print(f"{len(cells):,} cells over {len(accns):,} filings, {t.num_rows:,} chunks loaded", flush=True)
    by_accn = defaultdict(list)
    for c in cells:
        by_accn[c["accn"]].append(c)
    out = []
    with Pool(a.procs) as pool:  # fork: workers share the loaded chunks
        for i, res in enumerate(pool.imap_unordered(work, by_accn.items(), chunksize=4)):
            out.extend(res)
            if i % 500 == 0:
                print(f"{i}/{len(by_accn)} filings", flush=True)
    pq.write_table(pa.Table.from_pylist(out), d / "build" / "grounded_cells.parquet")
    tab = Counter((c["column"], c["status"]) for c in out)
    for col in COLUMNS:
        n = sum(v for (c, s), v in tab.items() if c == col)
        if n:
            g = tab[(col, "grounded")]
            print(f"{col:22s} {n:6d} cells  grounded {g/n:6.1%}  number-only {tab[(col,'number_only')]/n:6.1%}")
    print("overall", Counter(c["status"] for c in out))


if __name__ == "__main__":
    main()
