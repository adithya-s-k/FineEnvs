"""BrowseComp-Plus's own gpt-oss agent loop (search_agent/oss_client.py), ported line for line onto our index and judge,
to check the port (corpus, search tool, judge) apart from our harness.

Their loop: one user message (QUERY_TEMPLATE_NO_GET_DOCUMENT, no system prompt), one tool
`local_knowledge_base_retrieval(user_query)` returning top-5 {docid, score, snippet} (512 Qwen3-0.6B tokens), the
Responses API with reasoning effort high, max_output_tokens 10,000 per response, truncation "auto", every output item
(reasoning included) appended to the input; a response that ends in reasoning is dropped and retried; the first
response without a function call ends the episode ("completed"); at most 100 iterations ("incomplete" = wrong).

    python -m widesec.ext.bcp_official --queries q.jsonl --index idx --model-url http://127.0.0.1:8200/v1 \
        --model openai/gpt-oss-20b --label gpt-oss-20b --limit 100 --sample --out runs/bcp-official
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from .browsecomp_plus import SEARCH_DESC, BrowseCompPlus

TEMPLATE = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search tool provided. Please perform reasoning and use the tool step by step, in an interleaved manner. You may use the search tool multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

TOOL = {"type": "function", "name": "local_knowledge_base_retrieval", "description": SEARCH_DESC,
        "parameters": {"type": "object", "properties": {"user_query": {
            "type": "string", "description": "Query to search the local knowledge base for relevant information"}},
            "required": ["user_query"], "additionalProperties": False}, "strict": True}


async def run_one(client, searcher, task: dict, model: str, effort: str, max_tokens: int, max_iter: int) -> dict:
    messages: list = [{"role": "user", "content": TEMPLATE.format(Question=task["question"])}]
    seen, searches, usage, status = set(), 0, {"prompt": 0, "completion": 0, "reasoning": 0, "requests": 0}, "incomplete"
    it = 1
    while it <= max_iter:
        try:
            r = await client.responses.create(model=model, input=messages, tools=[TOOL], max_output_tokens=max_tokens,
                                              truncation="auto", reasoning={"effort": effort, "summary": "detailed"})
        except Exception:  # noqa: BLE001  (as the official loop: count the iteration and retry)
            it += 1
            continue
        usage["requests"] += 1
        if r.usage is not None:
            usage["prompt"] += r.usage.input_tokens or 0
            usage["completion"] += r.usage.output_tokens or 0
        out = r.model_dump(mode="python")["output"]  # as the official loop: response.model_dump()["output"]
        messages.extend(out)
        if out and out[-1]["type"] == "reasoning":
            messages.pop()
            continue
        calls = [o for o in out if o["type"] == "function_call"]
        if not calls:
            status = "completed"
            break
        new = list(messages)
        for c in calls:
            try:
                args = json.loads(c["arguments"])
                hits = await asyncio.to_thread(searcher.search, args["user_query"])
                seen.update(h["docid"] for h in hits)
                searches += 1
                res = json.dumps(hits, indent=2)
            except Exception as e:  # noqa: BLE001
                res = f"Error executing {c['name']}: {e}"
            new.append({"type": "function_call_output", "call_id": c["call_id"], "output": res})
        messages = new
        it += 1
    final = ""
    if status == "completed":
        for o in reversed(messages):
            if isinstance(o, dict) and o.get("type") == "message":
                final = "".join(c.get("text", "") for c in o.get("content", []) if c.get("type") == "output_text")
                break
    return {"final": final, "status": status, "seen": seen, "searches": searches, "usage": usage, "messages": messages}


class _Ep:  # the bits of ExtEpisode the BrowseComp-Plus scorer reads
    def __init__(self, final, seen, searches):
        self.answer, self.final_text, self.seen = {}, final, seen
        self.log = [{"tool": "search"}] * searches


async def main_async(a) -> None:
    from openai import AsyncOpenAI

    bench = BrowseCompPlus(queries=a.queries, index=a.index, judge=a.judge)
    tasks = bench.load(limit=a.limit, sample=a.sample, seed=a.sample_seed)
    searcher = bench.backend().searcher
    client = AsyncOpenAI(base_url=a.model_url, api_key="EMPTY", timeout=1800, max_retries=2)
    out = Path(a.out)
    (out / "traj").mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(a.concurrency)
    t0, done = time.time(), 0

    async def one(t):
        nonlocal done
        async with sem:
            ts = time.time()
            r = await run_one(client, searcher, t, a.model, a.effort, a.max_tokens, a.max_iterations)
            s = await bench.score(t, _Ep(r["final"], r["seen"], r["searches"]))
        row = {"task_id": t["id"], "tier": "bcp", "bench": "browsecomp_plus", "model": a.label, "setup": "official",
               "design": "official", "seed": 0, **{k: v for k, v in s.items() if k != "judge"}, "status": r["status"],
               "usage": r["usage"], "turns": r["searches"], "wall_s": time.time() - ts, "agents": [], "errored": False}
        with open(out / "traj" / f"{t['id']}.json", "w") as f:
            json.dump({**row, "question": t["question"], "judge": s.get("judge"), "messages": r["messages"]}, f, default=str)
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        done += 1
        if done % 5 == 0:
            print(f"[{time.time() - t0:6.0f}s] {done}/{len(tasks)} score={row['score']}", flush=True)

    await asyncio.gather(*(one(t) for t in tasks))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--model-url", required=True)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--label", default="gpt-oss-20b")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=10000)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--judge", default="gpt-4.1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
