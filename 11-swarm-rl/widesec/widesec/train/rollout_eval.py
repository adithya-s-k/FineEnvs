"""Team episodes played exactly as in RL training, for the prompt ablation and for before/after evals of a run.

Same path as a training rollout: the OpenEnv server, `team_rollout.run_team`, and token-level agents (`TokenAgent`)
whose context only grows up to `--context`, sampled from a served model at temperature 1 (`VLLMSampler` on token ids).
The benchmark's own runner (`widesec.evaluate`) folds old tool results instead, so its scores are not comparable to
training rewards; this one is.

    python -m widesec.train.rollout_eval --env-url http://127.0.0.1:8100 --vllm-url http://127.0.0.1:8200 \
        --model Qwen/Qwen3.5-4B --split bench --tiers easy --seeds 3 --prompts base protocol_tools --out runs/ablate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "s3"))
sys.path.insert(0, str(HERE.parents[2] / "openenv"))

from harness import Chat, VLLMSampler  # noqa: E402

from widesec.agents import DESIGNS, PROMPTS  # noqa: E402
from widesec.env import tool_schemas  # noqa: E402
from widesec.train.token_chat import TokenAgent  # noqa: E402
from widesec_openenv.team_rollout import run_team  # noqa: E402


def episode_row(ep: dict, agents: dict, meta: dict) -> dict:
    res = ep.get("team_result") or {}
    pa = res.get("per_agent", {})
    by_name = {r["agent"]: r for r in ep["agents"]}
    extra = {"spawn": {k: v for k, v in res["spawn"].items() if k != "tree"}} if res.get("spawn") else {}
    return {**meta, **extra, "f1": res.get("f1", 0.0), "precision": res.get("precision", 0.0), "recall": res.get("recall", 0.0),
            "malformed": res.get("malformed", 0), "predicted": res.get("predicted", 0), "correct": res.get("correct", 0),
            "gold": res.get("gold", 0), "balance": res.get("balance", 0.0), "overlap": res.get("overlap", 0.0),
            "agents": {n: {"tool_calls": by_name.get(n, {}).get("tool_calls", 0), "end": ag.finish or "",
                           "sampled": ag.sampled, **pa.get(n, {})} for n, ag in agents.items()}}


def summarise(rows: list[dict]) -> dict:
    out = {}
    by = defaultdict(list)
    for r in rows:
        by[(f"{r['design']}:{r['prompt']}" if r.get("design") else r["prompt"], r["split"])].append(r)
    for (p, sp_), rs in sorted(by.items()):  # p is "design:prompt" (or the prompt alone for plain teams)
        n = len(rs)
        ag = [a for r in rs for a in r["agents"].values()]
        out[f"{p}/{sp_}"] = {
            "n": n, "f1": round(sum(r["f1"] for r in rs) / n, 4),
            "balance": round(sum(r["balance"] for r in rs) / n, 3),
            "posts_per_team": round(sum(a.get("posts", 0) for a in ag) / n, 2),
            "teams_posting": round(sum(any(a.get("posts", 0) for a in r["agents"].values()) for r in rs) / n, 3),
            "overlap": round(sum(r["overlap"] for r in rs) / n, 3),
            "malformed_teams": round(sum(r["malformed"] > 0 for r in rs) / n, 3),
            "empty_tables": round(sum(r["predicted"] == 0 for r in rs) / n, 3),
            "context_full": round(sum(a["end"] == "context" for a in ag) / len(ag), 3),
            "tool_calls": round(sum(a["tool_calls"] for a in ag) / len(ag), 1),
            "sampled_tokens": round(sum(a["sampled"] for a in ag) / len(ag)),
            "agents_per_team": round(len(ag) / n, 2),
            # cost and speed, for comparing search systems: calls and sampled tokens for the whole team, and the
            # wall-clock time of an episode (agents run in parallel; spawned copies start when spawned)
            "calls_per_team": round(sum(a["tool_calls"] for a in ag) / n, 1),
            "sampled_tokens_per_team": round(sum(a["sampled"] for a in ag) / n),
            "wall_s": round(sum(r.get("wall_s", 0) for r in rs) / n, 1),
        }
        sp = [r["spawn"] for r in rs if r.get("spawn")]
        if sp:
            out[f"{p}/{sp_}"].update({
                "spawns_per_team": round(sum(x["spawns"] for x in sp) / len(sp), 2),
                "teams_spawning": round(sum(x["spawns"] > 0 for x in sp) / len(sp), 3),
                "max_depth": max(x["max_depth"] for x in sp),
                "critical_path": round(sum(x["critical_path"] for x in sp) / len(sp), 1),
                "calls_used": round(sum(x["calls_used"] for x in sp) / len(sp), 1),
                "empty_copies_per_team": round(sum(sum(1 for k, v in r["agents"].items() if k != "agent1" and not v.get("found"))
                                                   for r in rs) / n, 2)})
            al = [x["alloc"] for x in sp if x.get("alloc")]
            for k in ("plan_coverage", "claimed", "plan_precision", "delivered", "covered", "companies_per_copy",
                      "calls_per_company", "root_calls_before_first_spawn"):
                v = [x[k] for x in al if k in x and (x.get("copies") or k in ("claimed", "covered"))]
                if v:
                    out[f"{p}/{sp_}"][f"alloc_{k}"] = round(sum(v) / len(v), 3)
    return out


async def main_async(a) -> None:
    from transformers import AutoTokenizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
    chat = Chat(tok, tools=tool_schemas(board=True), enable_thinking=False)
    chat_spawn = Chat(tok, tools=tool_schemas(board=True, spawn=True), enable_thinking=False)
    configs = []  # (design or None, prompt, agents)
    for c in a.configs or []:
        d, _, p = c.partition(":")
        configs.append((d, p or "base", DESIGNS[d].n))
    if not configs:
        configs = [(None, p, a.agents) for p in a.prompts]
    sampler = VLLMSampler(a.vllm_url, a.served_name or a.model, a.temperature)
    jobs = []
    for split, path in zip(a.splits, a.tasks):
        tasks = [json.loads(l) for l in open(path)]
        if a.tiers:
            tasks = [t for t in tasks if t.get("tier") in a.tiers]
        if a.per_tier:  # a fixed sample per tier (the prompt-selection dev set), the same for every config
            import random as _random

            picked = []
            for tier in sorted({t.get("tier") for t in tasks}):
                pool = [t for t in tasks if t.get("tier") == tier]
                _random.Random(a.sample_seed).shuffle(pool)
                picked += pool[: a.per_tier]
            tasks = picked
        tasks = tasks[: a.limit] if a.limit else tasks
        for d, p, n in configs:
            for t in tasks:
                for s in range(a.seeds):
                    jobs.append((split, (d, p, n), t, s))
    path = out / "results.jsonl"
    done = set()
    if path.exists():
        for l in path.open():
            r = json.loads(l)
            done.add((r["split"], r.get("design"), r["prompt"], r["task_id"], r["seed"]))
    jobs = [j for j in jobs if (j[0], j[1][0], j[1][1], j[2]["id"], j[3]) not in done]
    print(f"{len(jobs)} team episodes to run ({len(done)} done)", flush=True)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    t0, n_done = time.time(), 0

    async def one(split, cfg, t, s):
        nonlocal n_done
        design, p, n_agents = cfg
        async with sem:
            ch = chat_spawn if design and DESIGNS[design].roles == "spawn" else chat
            agents = {f"agent{i + 1}": TokenAgent(ch, sampler, a.turn_tokens, a.context) for i in range(n_agents)}

            async def policy(agent, messages, tools_):  # spawned copies get a token agent on first use
                if agent not in agents:
                    agents[agent] = TokenAgent(ch, sampler, a.turn_tokens, a.context)
                return await agents[agent](agent, messages, tools_)

            meta = {"split": split, "design": design, "prompt": p, "task_id": t["id"], "tier": t.get("tier"), "seed": s}
            try:
                t0 = time.time()
                ep = await run_team(a.env_url, split=split, task_id=t["id"], n_agents=n_agents, chat=policy,
                                    max_turns=a.max_tool_calls, prompt=p, design=design)
                row = episode_row(ep, agents, {**meta, "wall_s": round(time.time() - t0, 1)})
                if a.traj:  # full transcripts for audits (private: the detail holds graded cells)
                    tdir = Path(a.traj) / split / (f"{design}:{p}" if design else p)
                    tdir.mkdir(parents=True, exist_ok=True)
                    msgs = {r["agent"]: [{k: v for k, v in m.items() if k != "_t"} for m in r["messages"]]
                            for r in ep["agents"]}
                    (tdir / f"{t['id']}-s{s}.json").write_text(json.dumps(
                        {**meta, "request": t.get("request"), "columns": t.get("columns"),
                         "team_result": ep.get("team_result"), "row": row, "messages": msgs}))
            except Exception as e:  # noqa: BLE001
                row = {**meta, "error": f"{type(e).__name__}: {e}"[:500]}
        async with lock:
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n_done += 1
            if n_done % 10 == 0:
                print(f"{n_done}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    rows = [r for r in (json.loads(l) for l in path.open()) if "error" not in r]
    errors = sum(1 for l in path.open() if '"error"' in l)
    summary = summarise(rows)
    summary["_errors"] = errors
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-url", required=True)
    ap.add_argument("--vllm-url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--served-name", default="", help="model name on the vLLM server (default --model)")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--splits", nargs="+", required=True, help="server split names, one per --tasks file")
    ap.add_argument("--tasks", nargs="+", required=True, help="task files for the splits (ids and tiers are read)")
    ap.add_argument("--tiers", nargs="*")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks of each split")
    ap.add_argument("--per-tier", type=int, default=0, help="N tasks per tier, shuffled with --sample-seed")
    ap.add_argument("--sample-seed", type=int, default=1)
    ap.add_argument("--prompts", nargs="+", default=["base"], help="prompt variants (widesec.agents.prompt_parts)")
    ap.add_argument("--configs", nargs="*", help="design:prompt pairs (e.g. boss3:tools verify3:rule_tools); the "
                                                  "team size comes from the design. Overrides --prompts/--agents")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--context", type=int, default=28672)
    ap.add_argument("--turn-tokens", type=int, default=2048)
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=48, help="teams in flight")
    ap.add_argument("--out", required=True)
    ap.add_argument("--traj", default="", help="write each episode's transcripts here (private storage only)")
    a = ap.parse_args()
    if len(a.splits) != len(a.tasks):
        ap.error("--splits and --tasks must pair up")
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
