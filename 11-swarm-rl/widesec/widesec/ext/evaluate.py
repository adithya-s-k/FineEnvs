"""Models x swarm setups x tasks x seeds on an external benchmark, as `widesec.evaluate` does for Wide SEC: one JSON line
per episode (results.jsonl), full trajectories under traj/<model>/<setup>/<task>-s<seed>.json, resumable.

    python -m widesec.ext.evaluate --bench browsecomp_plus --limit 30 --out runs/ext/bcp-pilot \
        --models gpt-oss-120b --setups solo talk3 --seeds 1

Setups: solo, solo120, team3 (fixed split), talk3 (fixed split + talk protocol), spawn; each runs with its best Wide SEC
prompt (`widesec.ext.prompts.BEST_PROMPT`) unless --prompt is given. To reproduce a published number, run solo with
the benchmark's own budget, e.g. BrowseComp-Plus `--setups solo --turns 100 --context 120000` (no folding).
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

from ..agents import DESIGNS, make_client
from ..evaluate import load_dotenv
from ..models import MODELS
from . import benchmarks
from .prompts import setup as setup_of
from .runner import run_ext_design


class CappedClient:
    """One episode's client with a conversation-wide output-token budget, as BrowseComp-Plus's official clients run
    (max_output_tokens 10,000 across the whole conversation): once spent, replies come back empty, so the agent ends and
    its stored answer (or last message) is graded."""

    def __init__(self, inner, cap: int):
        self.inner, self.cap, self.used = inner, cap, 0

    async def complete(self, messages, tools):
        if self.used >= self.cap:
            return {"role": "assistant", "content": ""}, {"prompt": 0, "completion": 0, "capped": 1}
        msg, usage = await self.inner.complete(messages, tools)
        self.used += usage.get("completion", 0)
        return msg, usage


async def main_async(a):
    bench = benchmarks.get(a.bench, **json.loads(a.bench_args or "{}"))
    tasks = bench.load(a.split, limit=a.limit, sample=a.sample, seed=a.sample_seed)
    if a.task_ids:
        tasks = [t for t in tasks if t["id"] in set(a.task_ids)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for l in open(res_path):
            r = json.loads(l)
            if not r.get("errored"):
                done.add((r["model"], r["setup"], r["task_id"], r["seed"]))
    lock = asyncio.Lock()
    jobs = []
    for entry in a.models:
        m, _, own = entry.partition("@")  # model@setup+setup: this model's own setups
        label, _, url = m.partition("=")  # label=http://host:port/v1[|http://...]: a served policy, one URL per replica
        urls = url.split("|") if url else []
        if url:
            spec = dataclasses.replace(MODELS[a.policy_spec], name=label, base_url=urls[0])
            m = label
        else:
            spec = MODELS[m]
        if a.base_url:
            spec = dataclasses.replace(spec, base_url=a.base_url)
        if a.served_name:
            spec = dataclasses.replace(spec, model=a.served_name)
        if a.concurrency:
            spec = dataclasses.replace(spec, concurrency=a.concurrency)
        clients = [make_client(dataclasses.replace(spec, base_url=u)) for u in urls] if len(urls) > 1 else [make_client(spec)]
        for s_name in (own.split("+") if own else a.setups):
            dname, prompt = setup_of(s_name)
            d = DESIGNS[dname]
            if a.turns:
                d = dataclasses.replace(d, turns=a.turns, pool=a.turns if d.pool else 0)
            prompt = a.prompt or prompt
            for t in tasks:
                for s in range(a.seeds):
                    if (m, s_name, t["id"], s) not in done:
                        jobs.append((m, clients, s_name, d, prompt, t, s))
    # interleave models and setups (round robin over task order), so every served policy is busy from the start
    # instead of the first model in the list taking every slot of the episode semaphore
    groups: dict = {}
    for j in jobs:
        groups.setdefault((j[0], j[2]), []).append(j)
    jobs = [g[i] for i in range(max((len(g) for g in groups.values()), default=0)) for g in groups.values() if i < len(g)]
    print(f"{bench.name}: {len(tasks)} tasks, {len(jobs)} episodes to run ({len(done)} already done)", flush=True)
    sem = asyncio.Semaphore(a.episodes)
    t0 = time.time()
    n_done = 0
    active: dict = defaultdict(int)  # id(client) -> episodes running on that replica

    async def one(m, clients, s_name, d, prompt, t, s):
        nonlocal n_done
        async with sem:
            # an episode stays on one replica (prefix cache), picked when it starts: the least loaded one, so a replica
            # that drew long episodes does not keep a queue while the others idle
            client = min(clients, key=lambda c: active[id(c)])
            active[id(client)] += 1
            try:
                c = CappedClient(client, a.max_output_tokens) if a.max_output_tokens else client
                r = await run_ext_design(bench, t, d, c, context=a.context, prompt=prompt)
            except Exception as e:  # noqa: BLE001
                r = {"task_id": t["id"], "tier": bench.tier(t), "design": d.name, "errored": True, "error": repr(e)[:800]}
            finally:
                active[id(client)] -= 1
        r.update({"model": m, "seed": s, "setup": s_name, "bench": bench.name})
        traj = r.pop("messages", None)
        try:  # Avalon-M1 derived latency from the per-call usage agents.py records (widesec.latency)
            from ..latency import derived_latency
            r["dlat"] = derived_latency(traj) if isinstance(traj, dict) else {}
        except Exception as e:  # noqa: BLE001
            r["dlat"] = {"error": repr(e)[:200]}
        tdir = out / "traj" / m / s_name
        tdir.mkdir(parents=True, exist_ok=True)
        with open(tdir / f"{t['id']}-s{s}.json", "w") as f:
            json.dump({**r, "question": bench.question(t), "messages": traj}, f)
        for k in ("board", "seen", "answers", "table", "judge"):
            r.pop(k, None)
        async with lock:
            with open(res_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            n_done += 1
            if n_done % 5 == 0 or n_done == len(jobs):
                print(f"[{time.time() - t0:7.0f}s] {n_done}/{len(jobs)} {m} {s_name} {t['id']} score={r.get('score', 'ERR')}",
                      flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    summarize(res_path)


def summarize(res_path: Path) -> list[dict]:
    rows = [json.loads(l) for l in open(res_path)]
    agg = defaultdict(list)
    for r in rows:
        if not r.get("errored"):
            agg[(r["model"], r["setup"])].append(r)
    out = []
    print(f"{'model':24s} {'setup':8s} {'n':>4s} {'score':>6s} {'calls':>6s} {'Mtok':>6s} {'wall':>6s}  extra")
    for (m, s), rs in sorted(agg.items()):
        n = len(rs)
        keys = sorted({k for r in rs for k, v in r.items() if k.startswith("m_") and isinstance(v, (int, float))})
        row = {"model": m, "setup": s, "n": n, "score": sum(r["score"] for r in rs) / n,
               "calls": sum(r["turns"] for r in rs) / n,
               "mtok": sum(r["usage"].get("prompt", 0) + r["usage"].get("completion", 0) for r in rs) / n / 1e6,
               "wall": sum(r["wall_s"] for r in rs) / n, **{k: sum(r.get(k, 0) for r in rs) / n for k in keys}}
        out.append(row)
        print(f"{m:24s} {s:8s} {n:4d} {row['score']:6.3f} {row['calls']:6.1f} {row['mtok']:6.2f} {row['wall']:6.0f}  "
              + " ".join(f"{k[2:]}={row[k]:.3f}" for k in keys))
    errs = sum(1 for r in rows if r.get("errored"))
    if errs:
        print(f"{errs} errored episodes (rerun to retry)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=benchmarks.NAMES)
    ap.add_argument("--bench-args", default="", help="JSON keyword arguments for the benchmark (paths, judge model)")
    ap.add_argument("--split", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", action="store_true", help="a seeded random sample of --limit tasks instead of the first")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--task-ids", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="model names from widesec.models.MODELS, or label=URL for a served policy; @setup+setup gives a "
                         "model its own setups")
    ap.add_argument("--policy-spec", default="qwen3.5-4b", help="the ModelSpec served policies copy (sampling, no thinking)")
    ap.add_argument("--setups", nargs="+", default=["solo"])
    ap.add_argument("--prompt", default="", help="override the setups' prompt variant")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--turns", type=int, default=0, help="override the design's research-call budget")
    ap.add_argument("--max-output-tokens", type=int, default=0,
                    help="per-episode output-token budget across all turns (BrowseComp-Plus official: 10000)")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--served-name", default="")
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--dotenv", default=os.environ.get("WIDESEC_DOTENV", ""))
    a = ap.parse_args()
    load_dotenv(a.dotenv)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
