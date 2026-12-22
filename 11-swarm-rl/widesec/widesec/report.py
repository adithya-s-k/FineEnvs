"""Aggregate eval runs: per model x design x tier, mean cell F1, whole-table success, tokens, tool calls, wall time,
and why cells were wrong. Writes report.json next to the runs and prints a table.

    python -m widesec.report runs/pilot
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    rows = []
    for f in sorted(root.glob("*/results.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if not r.get("errored"):
                rows.append(r)
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], r["design"], r["tier"])].append(r)
        agg[(r["model"], r["design"], "all")].append(r)
    out = []
    print(f"{'model':20s} {'design':12s} {'tier':6s} {'n':>3s} {'F1':>6s} {'P':>5s} {'R':>5s} {'succ':>5s} "
          f"{'calls':>6s} {'Mtok':>6s} {'wall s':>7s}  top wrong reasons")
    for (m, d, tier), rs in sorted(agg.items()):
        n = len(rs)
        reasons = Counter()
        for r in rs:
            reasons.update({k: v for k, v in r["reasons"].items() if k != "ok"})
        row = {"model": m, "design": d, "tier": tier, "n": n,
               "f1": sum(r["f1"] for r in rs) / n, "precision": sum(r["precision"] for r in rs) / n,
               "recall": sum(r["recall"] for r in rs) / n, "success": sum(r["table_success"] for r in rs) / n,
               "calls": sum(r["turns"] for r in rs) / n,
               "mtok": sum(r["usage"].get("prompt", 0) + r["usage"].get("completion", 0) for r in rs) / n / 1e6,
               "wall": sum(r["wall_s"] for r in rs) / n, "reasons": dict(reasons.most_common(4))}
        out.append(row)
        print(f"{m:20s} {d:12s} {tier:6s} {n:3d} {row['f1']:6.3f} {row['precision']:5.2f} {row['recall']:5.2f} "
              f"{row['success']:5.2f} {row['calls']:6.1f} {row['mtok']:6.2f} {row['wall']:7.0f}  {row['reasons']}")
    (root / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
