"""OpenEnv parity smoke: the server must grade exactly like the library the benchmark was run on.

`replay` takes recorded benchmark episodes (evaluate.py trajectories) and rebuilds each one's end state twice, once on
an in-process `Episode` and once over a running OpenEnv server (one WebSocket session per agent, same team_id): every
chunk the team was shown is read again, every cell of the final table is written by the agent that wrote it, in table
order, the recorded number of malformed calls is made, and every agent submits. Both rewards must equal the recorded
one. Designs whose end state is not one shared table are skipped (independent: 4 tables merged by vote; closed_book:
graded from memory without tools).

`live` plays fresh episodes with an API model through the server (`team_rollout.run_team`) and writes them next to the
library's benchmark scores for the same model, design and tasks.

    python openenv/smoke.py replay --url http://127.0.0.1:8100 --db .../widesec.sqlite --tasks bench.jsonl \
        --traj runs/v1/*/traj --out smoke/replay.jsonl
    python openenv/smoke.py live --url http://127.0.0.1:8100 --model gemini-3.8-flash --designs team solo \
        --task-ids wsb-e01 wsb-m01 --library-results runs/v1/gemini-3.8-flash/results.jsonl --out smoke/live.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]

from openenv.core.env_server.mcp_types import CallToolAction  # noqa: E402
from openenv.core.mcp_client import MCPToolClient  # noqa: E402

from widesec.env import Episode, Library  # noqa: E402

REPLAYABLE = {"solo": 1, "solo_long": 1, "team": None, "team2": None, "team8": None, "boss": None}
KEYS = ("reward", "f1", "correct", "predicted", "gold")


def plan(d: dict) -> dict:
    """The end state of a recorded episode as per-agent actions."""
    names = [a["name"] for a in d["agents"]] or ["agent1"]
    if REPLAYABLE[d["design"]] == 1:
        names = names[:1]
    reads = defaultdict(list)
    for i, cid in enumerate(sorted(d.get("seen", []))):
        reads[names[i % len(names)]].append(cid)
    writes = []  # (agent, cell) in table order: the order rows were created in
    for row in d["table"]:
        for col, c in row["cells"].items():
            agent = c.get("agent") if c.get("agent") in names else names[0]
            writes.append((agent, {"company": row["label"], "column": col, "value": c["value"], "chunk_id": c.get("chunk_id", "")}))
    return {"names": names, "reads": reads, "writes": writes, "malformed": int(d.get("malformed", 0))}


def replay_library(lib: Library, task: dict, p: dict) -> dict:
    ep = Episode(task, lib, p["names"], board=len(p["names"]) > 1)
    for a, ids in p["reads"].items():
        for cid in ids:
            ep.call(a, "read_chunk", {"chunk_id": cid})
    for a, cell in p["writes"]:
        ep.call(a, "set_cells", {"cells": [cell]})
    for _ in range(p["malformed"]):
        ep.call(p["names"][0], "no_such_tool", {})
    g = ep.grade()
    return {"reward": g.f1 - (0.1 if ep.malformed else 0.0), "f1": g.f1, "correct": g.correct, "predicted": g.predicted,
            "gold": g.gold}


async def replay_server(url: str, d: dict, p: dict) -> dict:
    team_id = uuid.uuid4().hex
    names = p["names"]
    budget = 10 + sum(len(v) for v in p["reads"].values()) + len(p["writes"]) + p["malformed"]
    clients = {a: MCPToolClient(base_url=url) for a in names}
    for c in clients.values():
        await c.__aenter__()
    try:
        for a in names:
            await clients[a].reset(split="bench", task_id=d["task_id"], team_id=team_id, agent=a, n_agents=len(names),
                                   design=d["design"] if d["design"] in ("team", "boss") else None, max_tool_calls=budget)

        async def reads(a):
            for cid in p["reads"].get(a, []):
                await clients[a].step(CallToolAction(tool_name="read_chunk", arguments={"chunk_id": cid}))

        await asyncio.gather(*(reads(a) for a in names))
        for a, cell in p["writes"]:
            await clients[a].step(CallToolAction(tool_name="set_cells", arguments={"cells": [cell]}))
        for _ in range(p["malformed"]):
            await clients[names[0]].step(CallToolAction(tool_name="no_such_tool", arguments={}))
        finals = await asyncio.gather(*(clients[a].step(CallToolAction(tool_name="submit", arguments={})) for a in names))
    finally:
        for c in clients.values():
            await c.__aexit__(None, None, None)
    rewards = {f.reward for f in finals}
    if len(rewards) != 1 or not all(f.done for f in finals):
        raise RuntimeError(f"agents got different or missing rewards: {[(f.done, f.reward) for f in finals]}")
    res = finals[0].observation.metadata["team_result"]
    return {"reward": finals[0].reward, **{k: res[k] for k in KEYS[1:]}}


def same(a: dict, b: dict) -> bool:
    return all(abs(float(a[k]) - float(b[k])) < 1e-9 for k in KEYS)


async def cmd_replay(a) -> None:
    tasks = {t["id"]: t for t in map(json.loads, open(a.tasks))}
    lib = Library(a.db)
    files = sorted(f for root in a.traj for f in Path(root).rglob("*.json"))
    eps = [d for d in (json.load(open(f)) for f in files) if d.get("design") in REPLAYABLE and not d.get("errored")]
    if a.limit:
        eps = eps[: a.limit]
    out = open(a.out, "w")
    sem = asyncio.Semaphore(a.concurrency)
    bad = []

    async def one(d):
        p = plan(d)
        rec = {k: d[k] for k in KEYS}
        lib_r = await asyncio.to_thread(replay_library, lib, tasks[d["task_id"]], p)
        async with sem:
            t0 = time.time()
            srv = await replay_server(a.url, d, p)
        row = {"model": d["model"], "design": d["design"], "task_id": d["task_id"], "seed": d.get("seed"),
               "agents": len(p["names"]), "calls": sum(map(len, p["reads"].values())) + len(p["writes"]) + p["malformed"],
               "recorded": rec, "library": lib_r, "server": srv, "server_s": round(time.time() - t0, 2),
               "library_ok": same(lib_r, rec), "server_ok": same(srv, rec)}
        out.write(json.dumps(row) + "\n")
        out.flush()
        if not (row["library_ok"] and row["server_ok"]):
            bad.append(row)
        return row

    rows = await asyncio.gather(*(one(d) for d in eps))
    by = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = by[r["design"]]
        k[0] += 1
        k[1] += r["library_ok"]
        k[2] += r["server_ok"]
    print(f"{'design':12} {'episodes':>8} {'library==recorded':>18} {'server==recorded':>17}")
    for dn, (n, lo, so) in sorted(by.items()):
        print(f"{dn:12} {n:8d} {lo:18d} {so:17d}")
    n = len(rows)
    print(f"ALL {n} episodes: library {sum(r['library_ok'] for r in rows)}/{n}, server {sum(r['server_ok'] for r in rows)}/{n}, "
          f"{sum(r['calls'] for r in rows)} tool calls over the server")
    for r in bad[:10]:
        print("MISMATCH", json.dumps({k: r[k] for k in ("model", "design", "task_id", "recorded", "library", "server")}))
    print("REPLAY_DONE")


async def cmd_live(a) -> None:
    from widesec.agents import make_client
    from widesec.models import MODELS
    from widesec_openenv.team_rollout import run_team

    client = make_client(MODELS[a.model])
    usage = defaultdict(int)

    async def chat(agent, messages, tools):
        msg, u = await client.complete(messages, tools)
        for k, v in u.items():
            usage[k] += v
        return msg

    tasks = {t["id"]: t for t in map(json.loads, open(a.tasks))}
    lib_scores = defaultdict(list)
    for r in map(json.loads, open(a.library_results)):
        lib_scores[(r["design"], r["task_id"])].append(r["f1"])
    out = open(a.out, "w")
    sem = asyncio.Semaphore(a.concurrency)
    n_agents = {"solo": 1, "team": 4, "boss": 4, "team2": 2, "team8": 8}

    async def one(design, tid):
        async with sem:
            t0 = time.time()
            try:
                ep = await run_team(a.url, split="bench", task_id=tid, n_agents=n_agents[design], chat=chat,
                                    design=design if design != "solo" else None, max_turns=40)
                res, err = ep["team_result"] or {}, None
            except Exception as e:  # noqa: BLE001
                ep, res, err = None, {}, f"{type(e).__name__}: {e}"
        lib = lib_scores.get((design, tid), [])
        row = {"model": a.model, "design": design, "task_id": tid, "tier": tasks[tid]["tier"],
               "server_f1": res.get("f1"), "server_reward": ep["reward"] if ep else None,
               "consistent": ep["consistent"] if ep else None, "malformed": res.get("malformed"),
               "tool_calls": [x["tool_calls"] for x in ep["agents"]] if ep else None,
               "library_f1_mean": sum(lib) / len(lib) if lib else None, "library_n": len(lib),
               "wall_s": round(time.time() - t0, 1), "error": err}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(json.dumps(row), flush=True)
        return row

    rows = await asyncio.gather(*(one(d, t) for d in a.designs for t in a.task_ids))
    print(f"\n{'design':8} {'tier':7} {'server F1':>10} {'library F1':>11} {'n':>3}")
    for d in a.designs:
        for tier in ("easy", "medium", "hard"):
            rs = [r for r in rows if r["design"] == d and r["tier"] == tier and r["server_f1"] is not None]
            ls = [r["library_f1_mean"] for r in rs if r["library_f1_mean"] is not None]
            if rs:
                print(f"{d:8} {tier:7} {sum(r['server_f1'] for r in rs) / len(rs):10.3f} "
                      f"{(sum(ls) / len(ls) if ls else float('nan')):11.3f} {len(rs):3d}")
    print(f"errors {sum(r['error'] is not None for r in rows)}, inconsistent rewards "
          f"{sum(r['consistent'] is False for r in rows)}, tokens {dict(usage)}")
    print("LIVE_DONE")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--url", required=True)
    r.add_argument("--db", required=True)
    r.add_argument("--tasks", required=True)
    r.add_argument("--traj", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--concurrency", type=int, default=16)
    lv = sub.add_parser("live")
    lv.add_argument("--url", required=True)
    lv.add_argument("--model", required=True)
    lv.add_argument("--designs", nargs="+", default=["team", "solo"])
    lv.add_argument("--task-ids", nargs="+", required=True)
    lv.add_argument("--tasks", required=True)
    lv.add_argument("--library-results", required=True)
    lv.add_argument("--out", required=True)
    lv.add_argument("--concurrency", type=int, default=6)
    lv.add_argument("--dotenv", default="")
    a = ap.parse_args()
    if a.cmd == "live" and a.dotenv:
        from widesec.evaluate import load_dotenv

        load_dotenv(a.dotenv)
    asyncio.run(cmd_replay(a) if a.cmd == "replay" else cmd_live(a))


if __name__ == "__main__":
    main()
