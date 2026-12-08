"""Run one design on one external-benchmark task: the agents' loop is `widesec.agents.run_agent` (same budgets, folding
and write rules as the Wide SEC benchmark runner); the episode is `ExtEpisode`; the score is the benchmark's own."""

from __future__ import annotations

import asyncio
import time
from collections import Counter

from ..agents import AgentRun, Design, run_agent
from .core import ExtEpisode, tool_schemas
from .prompts import clone_prompt, system_prompt


def _result(bench, task, design, prompt, ep, runs, t0, score: dict) -> dict:
    usage = Counter()
    for a in runs.values():
        usage.update(a.usage)
    return {
        "task_id": task["id"], "tier": bench.tier(task), "design": design.name, "prompt": prompt,
        **score, "malformed": ep.malformed, "wall_s": time.time() - t0, "usage": dict(usage),
        "turns": sum(a.turns for a in runs.values()),
        "agents": [{"name": a.name, "turns": a.turns, "end": a.end, "folds": a.folds, "errors": a.errors,
                    "usage": dict(a.usage)} for a in runs.values()],
        "errored": any(a.end == "error" for a in runs.values()),
        "spawn": ep.spawn_stats() if ep.spawn_pool else None,
        "answer": ep.answer if bench.kind == "answer" else None, "answers": ep.answers if bench.kind == "answer" else None,
        "table": ep.table() if bench.kind == "table" else None,
        "board": [m.__dict__ for m in ep.msgs], "seen": sorted(ep.seen), "calls": len(ep.log),
        "tool_counts": dict(Counter(e["tool"] for e in ep.log)),
        "messages": {a.name: a.messages for a in runs.values()},
    }


async def run_ext_design(bench, task: dict, design: Design, client, context: int = 32768, prompt: str = "base") -> dict:
    if design.separate or design.roles == "verify" or design.name == "closed_book":
        raise ValueError(f"design {design.name} is not ported to external benchmarks")
    spawn = design.roles == "spawn"
    names = ["agent1"] if spawn else [f"agent{i + 1}" for i in range(design.n)]
    ep = ExtEpisode(task, bench.backend(), names, kind=bench.kind, columns=bench.columns(task),
                    board=design.board, spawn_pool=design.pool if spawn else 0, unit=bench.unit)
    tools = tool_schemas(ep.backend, bench.kind, board=design.board, spawn=spawn, unit=bench.unit)
    t0 = time.time()
    runs: dict[str, AgentRun] = {}
    futs: list[asyncio.Future] = []

    def start(name: str) -> None:
        if name in runs:
            return
        info = ep.spawn_info(name)
        a = AgentRun(name, [{"role": "system", "content": system_prompt(bench, design, name, ep.agents, prompt, info)},
                            {"role": "user", "content": clone_prompt(bench, task, info) if info else bench.user_prompt(task)}])
        runs[name] = a
        futs.append(asyncio.ensure_future(run_agent(client, ep, a, tools, design.pool if spawn else design.turns, context,
                                                    on_spawn=start if spawn else None)))

    for n in names:
        start(n)
    while any(not f.done() for f in futs):
        await asyncio.wait([f for f in futs if not f.done()])
    for f in futs:
        if f.exception() is not None:
            raise f.exception()
    # an agent that ends with its answer as plain text (the benchmarks' own harnesses take the final message as the
    # response) is scored on that text when the team stored no answer: the root agent's last non-empty reply
    ep.final_text = next((m.get("content") or "" for m in reversed(runs[names[0]].messages)
                          if m["role"] == "assistant" and (m.get("content") or "").strip()), "")
    score = await bench.score(task, ep)
    return _result(bench, task, design, prompt, ep, runs, t0, score)
