"""Build the rollout viewer's data from evaluate.py trajectories: one JSON per episode, one per task, and an index.

Per episode: every agent's steps (what it said, each tool call with its arguments and output), the board with who read
which message when, the graded table cell by cell, and the score. Tool outputs that the runner folded away to save
context are recomputed from the library when the tool is a pure lookup (search, list, open, read, find); stateful
outputs (read_table, read_board, set_cells, post) that were folded stay marked as folded.
Per task: the request, the gold table and the text of every chunk any episode cited or the gold came from, so the
viewer can show the cited text next to each value.

    python -m widesec.viz.build --db .../widesec.sqlite --tasks bench.jsonl --traj runs/v1/*/traj --out runs/v1/viz
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from widesec.agents import FOLD_NOTE
from widesec.columns import COLUMNS
from widesec.env import Episode, Library

PURE = {"company_search", "list_filings", "full_text_search", "open_filing", "read_chunk", "find_in_filing"}
OUT_CLIP = 12000
BOARD_LINE = re.compile(r"^\[(\d+)\] (agent\d+):", re.M)
BOARD_NOTE = re.compile(r"\[board: (\d+) new message")


def chunk_record(lib: Library, cid: str) -> dict | None:
    r = lib.con.execute("SELECT accn,chunk_i,text,company,form,filing_date,ticker FROM chunks WHERE chunk_id=?",
                        (cid,)).fetchone()
    if not r:
        return None
    return {"accn": r[0], "i": r[1], "text": r[2], "company": r[3], "form": r[4], "filed": r[5], "ticker": r[6]}


def neighbours(lib: Library, cid: str) -> list[str]:
    r = lib.con.execute("SELECT accn,chunk_i FROM chunks WHERE chunk_id=?", (cid,)).fetchone()
    if not r:
        return []
    return [x[0] for x in lib.con.execute("SELECT chunk_id FROM chunks WHERE accn=? AND chunk_i BETWEEN ? AND ? "
                                          "ORDER BY chunk_i", (r[0], r[1] - 1, r[1] + 1))]


def agent_steps(lib: Library, task: dict, name: str, messages: list[dict], scratch: Episode) -> dict:
    """An agent's transcript as steps: say (assistant text), call (tool, args, output), note (runner nudges)."""
    sysm = next((m for m in messages if m["role"] == "system"), {})
    system = sysm.get("content", "")
    outs = {m.get("tool_call_id"): m for m in messages if m["role"] == "tool"}
    steps, first_user = [], True
    for m in messages:
        if m["role"] == "user":
            if first_user:
                first_user = False
                continue
            steps.append({"k": "note", "text": m["content"], "t": m.get("_t")})
        elif m["role"] == "assistant":
            text = (m.get("content") or "").strip()
            if text:
                steps.append({"k": "say", "text": text, "t": m.get("_t")})
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    bad = not isinstance(args, dict)
                except json.JSONDecodeError:
                    args, bad = fn.get("arguments"), True
                tm = outs.get(tc["id"], {})
                out, src = tm.get("_full") or tm.get("content"), "live"
                if tm.get("_full"):
                    src = "unfolded"
                elif out == FOLD_NOTE:
                    if fn["name"] in PURE and not bad:
                        out, src = scratch.call(name, fn["name"], args), "recomputed"
                    else:
                        src = "folded"
                step = {"k": "call", "name": fn["name"], "args": args, "malformed": bad, "out": (out or "")[:OUT_CLIP],
                        "clipped": len(out or "") > OUT_CLIP, "src": src, "t": tm.get("_t") or m.get("_t"), "t0": m.get("_t")}
                n = BOARD_NOTE.search(out or "")
                if n:
                    step["unread"] = int(n.group(1))
                if fn["name"] == "read_board" and src != "folded":
                    step["read"] = [int(i) for i, _ in BOARD_LINE.findall(out or "")]
                steps.append(step)
    return {"name": name, "system": system, "steps": steps, "t_start": sysm.get("_t")}


def build_episode(lib: Library, task: dict, d: dict) -> tuple[dict, set[str]]:
    names = [a["name"] for a in d.get("agents", [])] or ["agent1"]
    scratch = Episode(task, lib, names, board=len(names) > 1)
    msgs = d.get("messages") or {}
    if isinstance(msgs, list):
        msgs = {names[0]: msgs}
    agents = []
    for a in d.get("agents", []) or [{"name": n} for n in names]:
        ag = agent_steps(lib, task, a["name"], msgs.get(a["name"], []), scratch)
        ag.update({k: a.get(k) for k in ("turns", "end", "folds", "errors", "usage")})
        agents.append(ag)
    # board: link each post to its message index (an agent's k-th post is its k-th message) and each read to messages
    board = d.get("board") or []
    by_sender = defaultdict(list)
    for b in board:
        by_sender[b["sender"]].append(b["i"])
    for ag in agents:
        k = 0
        for s_i, s in enumerate(ag["steps"]):
            if s["k"] == "call" and s["name"] == "post" and k < len(by_sender[ag["name"]]):
                s["post"] = by_sender[ag["name"]][k]
                k += 1
    reads = defaultdict(list)  # message index -> [(agent, step index)]
    for ag in agents:
        for s_i, s in enumerate(ag["steps"]):
            for i in s.get("read", []):
                reads[i].append([ag["name"], s_i])
    for b in board:
        b["read_by"] = reads.get(b["i"], [])
    cited = {c["chunk_id"] for c in d.get("per_cell", []) if c.get("chunk_id")}
    for r in d.get("table", []):
        for c in r["cells"].values():
            if c.get("chunk_id"):
                cited.add(c["chunk_id"])
    seen = set(d.get("seen", []))
    gold_seen = {}
    for r in task["rows"]:
        for c, g in r["cells"].items():
            if c in task["columns"]:
                gold_seen[f"{r['cik']}|{c}"] = any(e in seen for e in g.get("evidence", []))
    ep = {
        "model": d["model"], "design": d["design"], "task_id": d["task_id"], "tier": d["tier"], "seed": d.get("seed", 0),
        "score": {k: d.get(k) for k in ("reward", "f1", "precision", "recall", "correct", "predicted", "gold", "malformed",
                                         "extra_rows", "missing_rows", "reasons", "table_success", "wall_s", "usage")},
        "agents": agents, "board": board, "table": d.get("table", []), "per_cell": d.get("per_cell", []),
        "seen_n": len(seen), "gold_seen": gold_seen, "timed": any(s.get("t") for ag in agents for s in ag["steps"]),
    }
    return ep, cited


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="v1", help="name of this eval run (keys of runs other than v1 are prefixed)")
    ap.add_argument("--append", action="store_true", help="merge into an existing viewer dataset in --out (.json or "
                    ".json.gz): episodes rebuilt here replace their old copies, task chunk stores are unioned")
    a = ap.parse_args()
    lib = Library(a.db)
    tasks = {t["id"]: t for t in map(json.loads, open(a.tasks))}
    out = Path(a.out)
    (out / "ep").mkdir(parents=True, exist_ok=True)
    (out / "task").mkdir(parents=True, exist_ok=True)
    index, cited_by_task = [], defaultdict(set)

    def read_existing(path: Path):
        for p in (path, path.with_name(path.name + ".gz")):
            if p.exists():
                return json.loads(gzip.open(p).read() if p.suffix == ".gz" else p.read_text())
        return None
    files = sorted(f for root in a.traj for f in Path(root).rglob("*.json"))
    for f in files:
        try:
            d = json.load(open(f))
        except json.JSONDecodeError:  # an episode still being written by a running eval
            print("skipping unreadable", f)
            continue
        if d.get("task_id") not in tasks:
            continue
        ep, cited = build_episode(lib, tasks[d["task_id"]], d)
        cited_by_task[d["task_id"]] |= cited
        key = ("" if a.run == "v1" else f"{a.run}__") + f"{ep['model']}__{ep['design']}__{ep['task_id']}__s{ep['seed']}"
        (out / "ep" / f"{key}.json").write_text(json.dumps(ep, separators=(",", ":")))
        calls = sum(1 for ag in ep["agents"] for s in ag["steps"] if s["k"] == "call")
        u = ep["score"].get("usage") or {}
        index.append({"key": key, "run": a.run, "model": ep["model"], "design": ep["design"], "task_id": ep["task_id"],
                      "tier": ep["tier"], "seed": ep["seed"], "f1": ep["score"]["f1"], "reward": ep["score"]["reward"],
                      "correct": ep["score"]["correct"], "predicted": ep["score"]["predicted"],
                      "gold": ep["score"]["gold"], "malformed": ep["score"]["malformed"], "agents": len(ep["agents"]),
                      "calls": calls, "posts": len(ep["board"]), "tokens": (u.get("prompt", 0) + u.get("completion", 0)),
                      "timed": ep["timed"]})
    if a.append:
        old = read_existing(out / "index.json") or {"episodes": []}
        new_keys = {e["key"] for e in index}
        index = [e for e in old["episodes"] if e["key"] not in new_keys] + index
    task_index = []
    for tid, t in tasks.items():
        store = {}
        prev = read_existing(out / "task" / f"{tid}.json") if a.append else None
        for r in t["rows"]:
            for c, g in r["cells"].items():
                if c in t["columns"] and g.get("evidence"):
                    for cid in g["evidence"][:1]:
                        store[cid] = None
        for cid in cited_by_task.get(tid, ()):
            for n in neighbours(lib, cid) or [cid]:
                store[n] = None
        chunks = {cid: rec for cid in store if (rec := chunk_record(lib, cid))}
        if prev:
            chunks = {**prev.get("chunks", {}), **chunks}
        cols = [{"id": c, "title": COLUMNS[c].title, "kind": COLUMNS[c].kind} for c in t["columns"]]
        rows = [{"name": r["name"], "ticker": r.get("ticker"), "cik": r["cik"],
                 "cells": {c: {"gold": g["gold"], "alts": g.get("alts", []), "kind": g.get("kind"), "accn": g.get("accn"),
                               "evidence": g.get("evidence", [])[:1], "evidence_n": len(g.get("evidence", []))}
                           for c, g in r["cells"].items() if c in t["columns"]}} for r in t["rows"]]
        doc = {"id": tid, "tier": t["tier"], "request": t["request"], "template": t.get("request_template"),
               "spec": t.get("spec"), "columns": cols, "rows": rows, "chunks": chunks}
        (out / "task" / f"{tid}.json").write_text(json.dumps(doc, separators=(",", ":")))
        task_index.append({"id": tid, "tier": t["tier"], "request": t["request"], "rows": len(rows),
                           "cells": sum(len(r["cells"]) for r in rows), "columns": [c["id"] for c in cols]})
    (out / "index.json").write_text(json.dumps({"episodes": index, "tasks": task_index}, separators=(",", ":")))
    total = sum(p.stat().st_size for p in out.rglob("*.json"))
    print(f"{len(index)} episodes, {len(task_index)} tasks, {total / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()
