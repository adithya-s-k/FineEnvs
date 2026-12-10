"""Merge sharded hack-gate verdicts (`gate_entry.sh` outputs) and write the task file without the failing tasks.

    python -m widesec.build.gate_filter --tasks train_v2.jsonl.gz --gate gate-0.json gate-1.json ... --out kept.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter

from ..hackgate import in_range


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--gate", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad, why, gated = set(), Counter(), set()
    for f in a.gate:
        g = json.load(open(f))
        for r in g["failures"]:
            gated.add(r["task"])
            r = {**r, "money_correct": 1 if r["policy"] in ("units_thousands", "sign_flip") else 0}
            if r["policy"] == "flood_rows" and "n_rows" not in r:
                continue  # re-judged below from the task size
            if not in_range(r):
                bad.add(r["task"])
                why[r["policy"]] += 1
        gated |= set(g.get("tasks", []))
    op = gzip.open if a.tasks.endswith(".gz") else open
    tasks = [json.loads(l) for l in op(a.tasks, "rt")]
    n_rows = {t["id"]: len(t["rows"]) for t in tasks}
    for f in a.gate:  # flood verdicts from shards written before n_rows was recorded
        for r in json.load(open(f))["failures"]:
            if r["policy"] == "flood_rows" and "n_rows" not in r and not in_range({**r, "n_rows": n_rows.get(r["task"], 0)}):
                bad.add(r["task"])
                why["flood_rows"] += 1
    keep = [t for t in tasks if t["id"] not in bad]
    with (gzip.open if a.out.endswith(".gz") else open)(a.out, "wt") as fo:
        for t in keep:
            fo.write(json.dumps(t) + "\n")
    print(f"kept {len(keep)} of {len(tasks)}; dropped {len(bad)} ({dict(why)})")


if __name__ == "__main__":
    main()
