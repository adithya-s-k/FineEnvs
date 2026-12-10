"""Pick the benchmark: 10 tasks per tier from candidates that passed every gate (oracle 1.0 and every cheat in range
in the hack gate, coverage >= 0.75), preferring tasks whose natural wording round-tripped, spreading industries and
columns. Writes the frozen task file plus a manifest with a content hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .. import hackgate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="worded candidates")
    ap.add_argument("--hackgate", required=True, help="hackgate.json over the candidates")
    ap.add_argument("--out", required=True, help="bench directory")
    ap.add_argument("--per-tier", type=int, default=10)
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    hg = json.load(open(a.hackgate))["all"]
    bad = set()
    for r in hg:
        if not hackgate.in_range(r):
            bad.add(r["task"])
    picked = []
    for tier in ("easy", "medium", "hard"):
        pool = [t for t in tasks if t["tier"] == tier and t["id"] not in bad and t["coverage"] >= 0.75]
        pool.sort(key=lambda t: (not t.get("wording", {}).get("ok", False), t["id"]))
        sics, cols, kinds, chosen = Counter(), Counter(), Counter(), []
        while pool and len(chosen) < a.per_tier:
            def score(t):
                s = t["spec"]
                sic = (s.get("sic") or str([r["ticker"] for r in t["rows"]]))[:2]
                return (sics[sic] * 3 + sum(cols[c] for c in t["columns"]) + kinds[s["type"]] * 2
                        - (2 if t.get("wording", {}).get("ok") else 0))
            best = min(pool, key=score)
            pool.remove(best)
            s = best["spec"]
            sics[(s.get("sic") or str([r["ticker"] for r in best["rows"]]))[:2]] += 1
            cols.update(best["columns"])
            kinds[s["type"]] += 1
            chosen.append(best)
        print(f"{tier}: picked {len(chosen)} (rows {sorted(t['n_rows'] for t in chosen)}, cells {sorted(t['n_cells'] for t in chosen)})")
        picked += chosen
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(picked):
        t["candidate_id"] = t["id"]
        t["id"] = f"wsb-{t['tier'][0]}{sum(1 for x in picked[:i] if x['tier'] == t['tier']) + 1:02d}"
    body = "".join(json.dumps(t, sort_keys=True) + "\n" for t in picked)
    (out / "tasks.jsonl").write_text(body)
    manifest = {"version": "v1", "n_tasks": len(picked), "sha256": hashlib.sha256(body.encode()).hexdigest(),
                "tiers": dict(Counter(t["tier"] for t in picked)),
                "companies": sorted({r["cik"] for t in picked for r in t["rows"]}),
                "columns": dict(Counter(c for t in picked for c in t["columns"])),
                "excluded_candidates": sorted(bad)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("bench", manifest["sha256"][:12], manifest["tiers"], "excluded by gates:", len(bad))


if __name__ == "__main__":
    main()
