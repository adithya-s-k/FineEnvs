"""Long-horizon eval tasks: unions of 2-3 hard-tier company universes with 3-5 columns.

Each task asks for every company in any of its parts (an industry + 8-K event window, or an industry), so a solver has
to discover 35-90 companies and fill 150-400 cells: several times a hard task, and far beyond one agent's context
and call budget. Gold cells come from the grounded cells of the existing tasks (`--tasks`, the training pool and the
benchmark), so every cell is graded exactly like the benchmark's.

Held out: the hard universes a long-horizon task uses are listed in the output's `holdout` file; training splits
must drop every task on those universes (`run.py --holdout`), so no run trains on a company list it is evaluated on.

    python -m widesec.build.long_horizon --tasks train.jsonl bench.jsonl --out lh.jsonl --n 20 --seed 0

Training mode (`--train`): the same unions for RL, drawn from medium and hard universes and reusing them across
tasks, but never on an eval long-horizon universe (`--exclude-eval` holdout), never mostly the eval tasks'
companies, and with every benchmark gold cell removed from the gold (ungraded), so no reward ever pays for a
benchmark answer.

    python -m widesec.build.long_horizon --train --tasks train.jsonl bench.jsonl --exclude-eval lh.jsonl \
        --bench bench.jsonl --out train_long.jsonl --n 300 --seed 1
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

from ..columns import COLUMNS

HEAVY = ["ceo_pay", "revenue_growth"]
MONEY = ["net_income", "total_assets", "operating_cash_flow", "cash", "revenue", "operating_income", "sga", "capex",
         "total_liabilities", "rd"]
TEXT = ["hq_city", "auditor", "incorporation_state"]


def universe_key(spec: dict) -> str:
    return json.dumps({k: v for k, v in spec.items() if k != "columns"}, sort_keys=True)


def who_clause(request: str) -> str:
    """The row-set part of a hard request: 'every X ... in 2025' (before ', with its')."""
    head = request.split(", with its", 1)[0]
    return head[len("List "):] if head.startswith("List ") else head


def col_phrase(columns: list[str]) -> str:
    names = [COLUMNS[c].title for c in columns]
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", required=True, help="task files: hard universes come from the first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-rows", type=int, default=35)
    ap.add_argument("--max-rows", type=int, default=90)
    ap.add_argument("--min-coverage", type=float, default=0.75)
    ap.add_argument("--train", action="store_true", help="training tasks (see the module docstring)")
    ap.add_argument("--exclude-eval", default="", help="train: the eval long-horizon tasks (+ .holdout.json) to avoid")
    ap.add_argument("--bench", default="", help="train: benchmark tasks whose gold cells are removed")
    ap.add_argument("--max-parts", type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tasks = [json.loads(l) for f in a.tasks for l in open(f)]
    pool: dict[int, dict] = defaultdict(dict)  # cik -> column -> grounded gold cell
    meta: dict[int, dict] = {}
    for t in tasks:
        for r in t["rows"]:
            meta[r["cik"]] = {k: r[k] for k in ("cik", "ticker", "tickers", "name")}
            for c, x in r["cells"].items():
                pool[r["cik"]][c] = x
    first = [json.loads(l) for l in open(a.tasks[0])]
    unis: dict[str, dict] = {}
    tiers = ("medium", "hard") if a.train else ("hard",)
    for t in first:
        if t["tier"] not in tiers:
            continue
        k = universe_key(t["spec"])
        unis.setdefault(k, {"spec": {kk: v for kk, v in t["spec"].items() if kk != "columns"},
                            "ciks": [r["cik"] for r in t["rows"]], "who": who_clause(t["request"])})
    bench_cells: set = set()
    eval_ciks: set = set()
    if a.train:
        if a.bench:
            bench_cells = {(r["cik"], c) for l in open(a.bench) for b in [json.loads(l)] for r in b["rows"]
                           for c in b["columns"]}
        if a.exclude_eval:
            ev = [json.loads(l) for l in open(a.exclude_eval)]
            eval_ciks = {r["cik"] for t in ev for r in t["rows"]}
            hold = set(json.loads(Path(a.exclude_eval).with_suffix(".holdout.json").read_text()))
            for k in hold:
                unis.pop(k, None)
        for k in [k for k, u in unis.items() if len(set(u["ciks"]) & eval_ciks) > 0.5 * len(u["ciks"])]:
            unis.pop(k)  # mostly the eval tasks' companies
        print(f"training mode: {len(unis)} universes after excluding the eval set; {len(bench_cells)} benchmark cells "
              f"removed from gold")
    keys = sorted(unis)
    used: set = set()
    combos: set = set()
    out = []
    tries = 0
    while len(out) < a.n and tries < 20000:
        tries += 1
        k = rng.choice([2, 2, 3, 4][: a.max_parts])
        pool_keys = keys if a.train else [x for x in keys if x not in used]  # training may reuse universes
        parts = rng.sample(pool_keys, k) if len(pool_keys) >= k else None
        if not parts:
            break
        ciks: list[int] = []
        for p in parts:
            ciks += [c for c in unis[p]["ciks"] if c not in ciks]
        if not (a.min_rows <= len(ciks) <= a.max_rows):
            continue
        if not a.train and any(set(unis[p]["ciks"]) & set(unis[q]["ciks"]) for p, q in itertools.combinations(parts, 2)):
            continue  # eval parts must not overlap; training unions may (a company is listed once either way)
        ncol = rng.choice([3, 4, 4, 5])
        cols = rng.sample(HEAVY, 1) + rng.sample(MONEY, ncol - 2) + rng.sample(TEXT, 1)
        rows = [{**meta[c], "cells": {col: pool[c][col] for col in cols
                                      if col in pool[c] and (c, col) not in bench_cells}} for c in ciks]
        combo = (tuple(sorted(parts)), tuple(sorted(cols)))
        if combo in combos:
            continue
        cov = sum(len(r["cells"]) for r in rows) / (len(rows) * len(cols))
        if cov < a.min_coverage:
            continue
        clauses = [unis[p]["who"] for p in parts]
        extra = []
        if "ceo_pay" in cols:
            extra.append("CEO pay is the total compensation of the principal executive officer for the latest year in the "
                         "pay-versus-performance table of the company's 2025 proxy statement (DEF 14A)")
        if "revenue_growth" in cols:
            extra.append("revenue growth compares the fiscal year in the 2025 annual report with the prior year reported "
                         "in the same report, in percent")
        req = ("List every company in the library that matches any of these descriptions: "
               + "; ".join(f"({i + 1}) {c}" for i, c in enumerate(clauses))
               + f". For each company give its {col_phrase(cols)}. Other columns come from its 2025 annual report."
               + (" Notes: " + "; ".join(extra) + "." if extra else ""))
        used.update(parts)
        combos.add(combo)
        out.append({"id": f"{'train-long' if a.train else 'lh'}-{len(out) + 1:04d}", "tier": "long", "columns": cols, "rows": rows, "request": req,
                    "spec": {"type": "union", "parts": [unis[p]["spec"] for p in parts], "columns": cols},
                    "n_rows": len(rows), "n_cells": sum(len(r["cells"]) for r in rows), "coverage": round(cov, 3)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    hold = Path(a.out).with_suffix(".holdout.json")
    hold.write_text(json.dumps(sorted(used)))
    sizes = sorted(t["n_rows"] for t in out)
    cells = sorted(t["n_cells"] for t in out)
    print(f"{len(out)} long-horizon tasks; rows {sizes[0]}-{sizes[-1]} (median {sizes[len(sizes) // 2]}); cells median "
          f"{cells[len(cells) // 2]}; {len(used)} hard universes held out -> {hold}")


if __name__ == "__main__":
    main()
