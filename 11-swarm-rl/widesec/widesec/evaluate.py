"""Run models x designs x tasks x seeds and write one JSON line per episode (results.jsonl) plus full trajectories
(traj/<model>/<design>/<task>-s<seed>.json). Episodes already in results.jsonl are skipped, so a run can resume.

    python -m widesec.evaluate --db index/widesec.sqlite --tasks bench/v1/tasks.jsonl --out runs/pilot \
        --models claude-sonnet-5.5 --designs solo team --seeds 1
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from .agents import DESIGNS, make_client, run_design
from widesec.latency import derived_latency
from .env import Library
from .models import MODELS


def load_dotenv(path: str):
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get("HF_TOKEN") and os.environ.get("HF_TOKEN_INFERENCE_JOBS"):  # the workspace's router token
        os.environ["HF_TOKEN"] = os.environ["HF_TOKEN_INFERENCE_JOBS"]


async def main_async(a):
    lib = Library(a.db)
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.task_ids:
        tasks = [t for t in tasks if t["id"] in set(a.task_ids)]
    if a.tiers:
        tasks = [t for t in tasks if t["tier"] in set(a.tiers)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for l in open(res_path):
            r = json.loads(l)
            if not r.get("errored"):
                done.add((r["model"], r["design"], r["task_id"], r["seed"]))
    lock = asyncio.Lock()
    jobs = []
    for m in a.models:
        spec = MODELS[m]
        if a.base_url:
            spec = dataclasses.replace(spec, base_url=a.base_url)
        if a.concurrency:
            spec = dataclasses.replace(spec, concurrency=a.concurrency)
        client = make_client(spec)
        for dname in a.designs:
            d = DESIGNS[dname]
            if a.turns:
                d = dataclasses.replace(d, turns=a.turns)
            for t in tasks:
                for s in range(a.seeds):
                    if (m, dname, t["id"], s) in done:
                        continue
                    jobs.append((m, client, d, t, s))
    print(f"{len(jobs)} episodes to run ({len(done)} already done)", flush=True)
    sem = asyncio.Semaphore(a.episodes)
    t0 = time.time()
    n_done = 0

    async def one(m, client, d, t, s):
        nonlocal n_done
        async with sem:
            try:
                r = await run_design(lib, t, d, client, context=a.context, prompt=a.prompt)
            except Exception as e:  # noqa: BLE001
                r = {"task_id": t["id"], "tier": t["tier"], "design": d.name, "errored": True, "error": repr(e)[:800]}
        r.update({"model": m, "seed": s, "design": d.name})
        traj = r.pop("messages", None)
        if traj and not r.get("errored"):
            r["dlat"] = derived_latency(traj)
        tdir = out / "traj" / m / d.name
        tdir.mkdir(parents=True, exist_ok=True)
        with open(tdir / f"{t['id']}-s{s}.json", "w") as f:
            json.dump({**r, "request": t["request"], "messages": traj}, f)
        r.pop("per_cell", None)
        r.pop("table", None)
        r.pop("board", None)
        r.pop("seen", None)
        async with lock:
            with open(res_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            n_done += 1
            if n_done % 5 == 0 or n_done == len(jobs):
                print(f"[{time.time() - t0:7.0f}s] {n_done}/{len(jobs)} {m} {d.name} {t['id']} f1={r.get('f1', 'ERR')}",
                      flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    summarize(res_path)


def summarize(res_path: Path):
    rows = [json.loads(l) for l in open(res_path)]
    agg = defaultdict(list)
    for r in rows:
        if r.get("errored"):
            continue
        agg[(r["model"], r["design"], r["tier"])].append(r)
    print(f"{'model':22s} {'design':12s} {'tier':7s} {'n':>3s} {'F1':>6s} {'succ':>5s} {'turns':>6s} {'ktok':>7s} {'wall':>6s}")
    for (m, d, tier), rs in sorted(agg.items()):
        n = len(rs)
        f1 = sum(r["f1"] for r in rs) / n
        su = sum(r["table_success"] for r in rs) / n
        turns = sum(r["turns"] for r in rs) / n
        tok = sum(r["usage"].get("prompt", 0) + r["usage"].get("completion", 0) for r in rs) / n / 1000
        wall = sum(r["wall_s"] for r in rs) / n
        print(f"{m:22s} {d:12s} {tier:7s} {n:3d} {f1:6.3f} {su:5.2f} {turns:6.1f} {tok:7.0f} {wall:6.0f}")
    errs = sum(1 for r in rows if r.get("errored"))
    if errs:
        print(f"{errs} errored episodes (rerun to retry)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--designs", nargs="+", default=["solo"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=8, help="episodes in flight")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--turns", type=int, default=0, help="override the design's tool-call budget")
    ap.add_argument("--task-ids", nargs="*")
    ap.add_argument("--tiers", nargs="*")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--prompt", default="base", help="team instructions variant (widesec.agents.PROMPTS)")
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--dotenv", default=os.environ.get("WIDESEC_DOTENV", ""))
    a = ap.parse_args()
    load_dotenv(a.dotenv)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
