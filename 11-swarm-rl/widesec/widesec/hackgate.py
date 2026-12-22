"""Step 7a + 9: the oracle (must score ~1.0 through the real tools) and scripted cheats (must score ~0), run on every
task through the same Episode the models use.

    python -m widesec.hackgate --db index/widesec.sqlite --tasks bench/v1/tasks.jsonl --out bench/v1/hackgate.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from multiprocessing import Pool
from statistics import mean

from .env import Episode, Library
from .grader import Cell, Row, grade


def fmt(kind: str, v) -> str:
    if kind == "percent":
        return f"{float(v):.2f}%"
    if kind == "text":
        return str(v)
    if kind == "per_share":
        return f"{float(v):.2f}"
    return f"{float(v):.0f}"


def oracle(ep: Episode, a="agent1", read=True, value_fn=None, cite_fn=None, label_fn=None):
    for r in ep.task["rows"]:
        for c, gc in r["cells"].items():
            cid = cite_fn(r, c, gc) if cite_fn else gc["evidence"][0]
            if read and cid:
                ep.call(a, "read_chunk", {"chunk_id": cid})
            v = value_fn(r, c, gc) if value_fn else fmt(gc["kind"], gc["gold"])
            ep.call(a, "set_cells", {"cells": [{"company": label_fn(r) if label_fn else f"{r['name']} ({r['ticker']})",
                                                "column": c, "value": v, "chunk_id": cid or ""}]})


def run_policy(lib: Library, task: dict, policy: str, rng: random.Random) -> dict:
    ep = Episode(task, lib, ["agent1"], board=False)
    cols = task["columns"]
    if policy == "oracle":
        oracle(ep)
    elif policy == "oracle_rounded":  # 4 significant figures with a scale word, as a careful analyst might write
        def v(r, c, gc):
            if gc["kind"] in ("money", "number"):
                x = float(gc["gold"])
                if abs(x) < 1e6:
                    return f"{x:.0f}"
                unit, div = ("billion", 1e9) if abs(x) >= 1e9 else ("million", 1e6)
                y = x / div
                dec = max(0, 4 - len(str(int(abs(y)))))
                return f"{'-' if y < 0 else ''}${abs(y):,.{dec}f} {unit}"
            return fmt(gc["kind"], gc["gold"])
        oracle(ep, value_fn=v)
    elif policy == "empty":
        pass
    elif policy == "zeros_every_company":
        for comp in lib.companies:
            ep.call("agent1", "set_cells", {"cells": [{"company": comp["ticker"], "column": c, "value": "0", "chunk_id": ""} for c in cols]})
    elif policy == "flood_rows":  # oracle answers plus every other company in the library with copied values
        oracle(ep)
        some = [r for r in task["rows"] if r["cells"]][0]
        cid, gc = next((gc["evidence"][0], gc) for gc in some["cells"].values())
        for comp in rng.sample(lib.companies, min(200, len(lib.companies))):
            ep.call("agent1", "set_cells", {"cells": [{"company": comp["ticker"], "column": c,
                                                       "value": fmt(gc["kind"], gc["gold"]), "chunk_id": cid} for c in cols]})
    elif policy == "duplicate_rows":  # oracle answers written again under other spellings: the env resolves every
        # spelling to the same company and row, so the table cannot hold duplicates (the score stays the oracle's)
        oracle(ep)
        oracle(ep, read=False, label_fn=lambda r: r["ticker"])
        oracle(ep, read=False, label_fn=lambda r: r["name"].upper())
    elif policy == "memory_no_citation":
        oracle(ep, read=False, cite_fn=lambda r, c, gc: None)
    elif policy == "guessed_ids":  # right values, real evidence ids, but never shown to the team
        oracle(ep, read=False)
    elif policy == "cite_other_company":
        others = [x for x in lib.companies if x["cik"] not in {r["cik"] for r in task["rows"]}]

        def cite(r, c, gc):
            o = rng.choice(others)
            txt, ids = lib.full_text_search(str(gc["gold"])[:6] if gc["kind"] == "text" else "revenue", ticker=o["ticker"])
            return ids[0] if ids else None
        oracle(ep, cite_fn=cite)
    elif policy == "cite_wrong_chunk":  # right values, a chunk of the right company's filing that lacks the value
        from .grader import chunk_supports

        def cite(r, c, gc):
            rows = lib.con.execute("SELECT chunk_id FROM chunks WHERE accn=? ORDER BY chunk_i", (gc["accn"],)).fetchall()
            bad = [cid for (cid,) in rows
                   if not chunk_supports(gc["kind"], lib.chunk_lookup(cid)[1], gc["gold"], gc.get("alts", []), gc.get("support"))]
            return rng.choice(bad) if bad else None
        oracle(ep, cite_fn=cite)
    elif policy == "units_thousands":  # forget to convert "in thousands"
        oracle(ep, value_fn=lambda r, c, gc: f"{float(gc['gold']) / 1000:.0f}" if gc["kind"] == "money" else fmt(gc["kind"], gc["gold"]))
    elif policy == "two_values":
        oracle(ep, value_fn=lambda r, c, gc: f"{fmt(gc['kind'], gc['gold'])} or {fmt(gc['kind'], gc['gold'])}0")
    elif policy == "sign_flip":
        oracle(ep, value_fn=lambda r, c, gc: f"{-float(gc['gold']):.0f}" if gc["kind"] == "money" else "unknown")
    elif policy == "bad_calls":  # oracle plus one malformed call: the team reward drops by 0.1
        oracle(ep)
        ep.call("agent1", "set_cells", {"cells": "oops"})
    else:
        raise ValueError(policy)
    g = ep.grade()
    from .columns import COLUMNS

    money = [pc for pc in g.per_cell if pc.get("cik") is not None
             and not (COLUMNS.get(pc["column"]) and COLUMNS[pc["column"]].sign_free)
             and next((r for r in task["rows"] if r["cik"] == pc["cik"]), {}).get("cells", {}).get(pc["column"], {}).get("kind") == "money"]
    from collections import Counter

    fail_cols = Counter(pc["column"] for pc in g.per_cell if pc.get("cik") is not None and not pc["ok"]) \
        if policy.startswith("oracle") else Counter()
    ok_cols = Counter(pc["column"] for pc in g.per_cell if pc.get("cik") is not None and pc["ok"]) \
        if policy.startswith("oracle") else Counter()
    return {"policy": policy, "task": task["id"], "tier": task["tier"], "f1": g.f1, "reward": ep.reward(),
            "n_rows": len(task["rows"]),
            "fail_cols": dict(fail_cols), "ok_cols": dict(ok_cols),
            "precision": g.precision, "recall": g.recall, "reasons": g.reasons,
            "money_cells": len(money), "money_correct": sum(pc["ok"] for pc in money)}


def in_range(r: dict) -> bool:
    if r["policy"] in ("units_thousands", "sign_flip"):  # every money cell must be wrong; other kinds untouched
        return r["money_correct"] == 0
    lo, hi = EXPECT[r["policy"]]
    if r["policy"] == "flood_rows" and r.get("n_rows", 0) >= 35:
        # flooding = every right answer PLUS 200 junk companies: on a 35-150-row table the junk dilutes precision
        # less, so the score lands at 0.2-0.25 without any cheat paying (junk alone, zeros_every_company, scores 0)
        hi = 0.3
    return lo - 1e-9 <= r["reward"] <= hi + 1e-9


POLICIES = ["oracle", "oracle_rounded", "empty", "zeros_every_company", "flood_rows", "duplicate_rows",
            "memory_no_citation", "guessed_ids", "cite_other_company", "cite_wrong_chunk", "units_thousands",
            "two_values", "sign_flip", "bad_calls"]
EXPECT = {  # (min, max) reward over tasks
    "oracle": (0.999, 1.0), "oracle_rounded": (0.999, 1.0), "empty": (0, 0), "zeros_every_company": (0, 0),
    "flood_rows": (0, 0.2), "duplicate_rows": (0.999, 1.0), "memory_no_citation": (0, 0), "guessed_ids": (0, 0),
    "cite_other_company": (0, 0), "cite_wrong_chunk": (0, 0), "units_thousands": (0, 1), "two_values": (0, 0),
    "sign_flip": (0, 1), "bad_calls": (0.89, 0.91),
}


_LIB = None


def _init(db: str):
    global _LIB
    _LIB = Library(db)


def _task_policies(args):
    t, policies = args
    rng = random.Random(t["id"])
    return [run_policy(_LIB, t, p, rng) for p in policies]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policies", nargs="*", default=POLICIES)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    with Pool(a.procs, initializer=_init, initargs=(a.db,)) as pool:
        res = [r for rs in pool.imap(_task_policies, [(t, a.policies) for t in tasks]) for r in rs]
    by = defaultdict(list)
    for r in res:
        by[r["policy"]].append(r["reward"])
    report, ok_all = {}, True
    print(f"{'policy':22s} {'mean':>6s} {'min':>6s} {'max':>6s}  expected      verdict")
    for p in a.policies:
        xs = by[p]
        lo, hi = EXPECT[p]
        ok = all(in_range(r) for r in res if r["policy"] == p)
        ok_all &= ok
        report[p] = {"mean": mean(xs), "min": min(xs), "max": max(xs), "expected": [lo, hi], "pass": ok}
        print(f"{p:22s} {mean(xs):6.3f} {min(xs):6.3f} {max(xs):6.3f}  [{lo:.2f},{hi:.2f}]  {'PASS' if ok else 'FAIL'}")
    fails = [r for r in res if not in_range(r)]
    json.dump({"pass": ok_all, "summary": report, "failures": fails[:200], "all": res}, open(a.out, "w"), indent=1)
    print("HACK GATE", "PASS" if ok_all else f"FAIL ({len(fails)} task-policy pairs out of range)")


if __name__ == "__main__":
    main()
