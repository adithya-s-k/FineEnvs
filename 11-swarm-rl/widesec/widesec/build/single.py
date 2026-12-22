"""Single-answer tasks: one company, one figure, cut from gated training tasks (FinanceBench-shaped questions).

Wide SEC training tasks are tables; public QA benchmarks mostly ask for one fact, where an agent that keeps searching
and never commits scores nothing. Each task here keeps one graded cell of a named training task (not held out, with a
gold value) and asks for it as a question. Gold, evidence and held-out rules are inherited unchanged, so no new gate is
needed. The grader is the table grader: one row, one column.

    python -m widesec.build.single --tasks train_v3.jsonl.gz --out single_v1.jsonl.gz --n 7000 --seed 11
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import random

from ..columns import COLUMNS
from .taskgen import NOTES, col_title

ASK = ["What was {who}'s {col} for the fiscal year in its annual report (Form 10-K) filed in 2025?",
       "From {who}'s 2025 annual report (Form 10-K), what is its {col}?",
       "I need one number: {who}'s {col}, as reported in its Form 10-K filed in 2025.",
       "Look up {who}'s {col} in the annual report it filed in 2025 (Form 10-K).",
       "According to the 10-K {who} filed in 2025, what was its {col}?"]
ASK_TEXT = ["What is {who}'s {col}, per its annual report (Form 10-K) filed in 2025?",
            "From {who}'s 2025 Form 10-K: {col}?"]
ASK_PROXY = ["What was {who}'s {col}, as disclosed in its 2025 proxy statement (DEF 14A)?",
             "From the proxy statement (DEF 14A) {who} filed in 2025, what was its {col}?"]
TAIL = " Write the answer as the one cell of the table, citing the passage it comes from, then submit."


def who(rng, row: dict) -> str:
    name, tic = row["name"], row.get("ticker")
    if not tic:
        return name
    return rng.choice([f"{name} ({tic})", name, f"{tic}"]) if rng.random() < 0.5 else f"{name} ({tic})"


def singles(tasks: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = []  # (task, row index, column): every graded cell of a named training task
    for t in tasks:
        if (t.get("spec") or {}).get("type") != "named":
            continue
        for i, r in enumerate(t["rows"]):
            if r.get("heldout"):
                continue
            for c, cell in r["cells"].items():
                if cell.get("gold") in (None, "") or c not in COLUMNS:
                    continue
                if COLUMNS[c].kind == "text" and rng.random() < 0.8:  # mostly figures, as in FinanceBench
                    continue
                pool.append((t, i, c))
    rng.shuffle(pool)
    seen, out = set(), []
    for t, i, c in pool:
        r = t["rows"][i]
        key = (r["cik"], c)
        if key in seen:
            continue
        seen.add(key)
        col = COLUMNS[c]
        asks = ASK_PROXY if col.source == "DEF 14A" else ASK_TEXT if col.kind == "text" else ASK
        title = col_title(rng, c)
        ask = rng.choice(asks)
        if "fiscal year" in title:
            ask = ask.replace(" for the fiscal year", "")
        req = ask.format(who=who(rng, r), col=title)
        if c in NOTES:
            req += " Note: " + NOTES[c] + "."
        req += TAIL
        row = copy.deepcopy(r)
        row["cells"] = {c: row["cells"][c]}
        out.append({"tier": "single", "selector": "named",
                    "spec": {"type": "named", "ciks": [r["cik"]], "ref": "name", "columns": [c]},
                    "columns": [c], "rows": [row], "request": req, "wording": {"opener": "single", "source": t["id"]},
                    "n_rows": 1, "n_cells": 1, "coverage": 1.0, "id": f"v4-single-{len(out):05d}"})
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="gated training tasks (.jsonl or .jsonl.gz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=7000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    op = gzip.open if a.tasks.endswith(".gz") else open
    tasks = [json.loads(line) for line in op(a.tasks, "rt")]
    out = singles(tasks, a.n, a.seed)
    wp = gzip.open if a.out.endswith(".gz") else open
    with wp(a.out, "wt") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    print(f"{len(out)} single-answer tasks from {len(tasks)} tasks -> {a.out}")


if __name__ == "__main__":
    main()
