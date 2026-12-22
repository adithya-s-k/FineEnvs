"""Regrade saved episodes with the current grader (tables and seen-chunk sets are in the trajectories), rewriting
results.jsonl (the old one is kept as results.prev.jsonl).

    python -m widesec.regrade --db index/widesec.sqlite --tasks bench/v1/tasks.jsonl runs/pilot
"""

import argparse
import json
from pathlib import Path

from .env import Library
from .grader import Cell, Row, grade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("root")
    a = ap.parse_args()
    lib = Library(a.db)
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks)}
    for res in sorted(Path(a.root).glob("*/results.jsonl")):
        out, changed = [], 0
        for l in open(res):
            r = json.loads(l)
            if r.get("errored") or r["design"] == "closed_book":
                out.append(r)
                continue
            traj = res.parent / "traj" / r["model"] / r["design"] / f"{r['task_id']}-s{r['seed']}.json"
            d = json.load(open(traj))
            if "seen" not in d:
                out.append(r)
                continue
            rows = [Row(t["label"], t["cik"], {c: Cell(x["value"], x["chunk_id"], x["agent"]) for c, x in t["cells"].items()})
                    for t in d["table"]]
            g = grade(tasks[r["task_id"]], rows, set(d["seen"]), lib.chunk_lookup)
            new = {**r, "f1": g.f1, "precision": g.precision, "recall": g.recall, "table_success": g.table_success,
                   "reward": g.f1 - (0.1 if r["malformed"] else 0.0), "correct": g.correct, "predicted": g.predicted,
                   "gold": g.gold, "extra_rows": g.extra_rows, "missing_rows": g.missing_rows, "reasons": g.reasons}
            changed += abs(new["f1"] - r["f1"]) > 1e-9
            out.append(new)
            d.update({k: new[k] for k in ("f1", "precision", "recall", "reasons")})
            d["per_cell"] = g.per_cell
            json.dump(d, open(traj, "w"))
        res.rename(res.with_name("results.prev.jsonl"))
        with open(res, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"{res.parent.name}: {len(out)} episodes, {changed} changed")


if __name__ == "__main__":
    main()
