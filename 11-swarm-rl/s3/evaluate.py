"""Evaluate a served model on information aggregation at one or more team sizes; one JSON line per team episode.

Adapted from TRL's examples/async_grpo_s3_aggregation/evaluate.py: several team sizes in one call (`--n 1,2,4,8,16`,
the paper's scaling evaluation), teams spread over vLLM data-parallel engines (`--dp-size`, one engine per team), and
a summary.json with success and its standard error per team size.

    python evaluate.py --url http://127.0.0.1:8000 --name base --out-dir runs/eval-base --n 1,2,4,8,16

Held-out problems are ids 1,000,000 + i (training draws ids below --problems); the team seed is the episode index, so
a rerun scores the same teams. `--model` is the served model name.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from harness import DP_RANK, Chat, Settings, VLLMSampler, run_team
from transformers import AutoTokenizer


HELD_OUT = 1_000_000


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tokenizer", help="defaults to --model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", default="4", help="team sizes, comma-separated")
    ap.add_argument("--episodes", type=int, default=192)
    ap.add_argument("--concurrency", type=int, default=64, help="teams in flight")
    ap.add_argument("--dp-size", type=int, default=1)
    ap.add_argument("--work-tokens", type=int, default=8192)
    ap.add_argument("--final-tokens", type=int, default=1024)
    ap.add_argument("--step", type=int, default=0)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = Settings(work_tokens=a.work_tokens, final_tokens=a.final_tokens)
    sampler = VLLMSampler(a.url, a.model, s.temperature)
    chat = Chat(AutoTokenizer.from_pretrained(a.tokenizer or a.model), enable_thinking=s.enable_thinking)
    summary = {"name": a.name, "model": a.model, "step": a.step, "episodes": a.episodes, "results": {}}
    for n in [int(x) for x in a.n.split(",")]:
        sem, load = asyncio.Semaphore(a.concurrency), [0] * a.dp_size
        done, ok, tokens, messages, t0 = 0, 0, 0, 0, time.monotonic()
        path = out_dir / f"n{n}.jsonl"

        async def one(i: int, f) -> None:
            nonlocal done, ok, tokens, messages
            async with sem:
                rank = min(range(a.dp_size), key=lambda r: load[r])
                load[rank] += 1
                token = DP_RANK.set(rank if a.dp_size > 1 else None)
                try:
                    ep = await run_team(sampler, chat, HELD_OUT + i, i, n, s)
                finally:
                    DP_RANK.reset(token)
                    load[rank] -= 1
            row = ep.summary()
            f.write(json.dumps({"model": a.model, "step": a.step, **row}) + "\n")
            f.flush()
            done, ok = done + 1, ok + ep.success
            tokens += ep.tokens
            messages += sum(e["kind"] == "message" for ag in row["agents"] for e in ag["events"])
            if done % 32 == 0 or done == a.episodes:
                print(f"N={n} {done}/{a.episodes} success {ok / done:.1%} ({time.monotonic() - t0:.0f} s)", flush=True)

        with path.open("w") as f:
            await asyncio.gather(*(one(i, f) for i in range(a.episodes)))
        p = ok / a.episodes
        summary["results"][str(n)] = {
            "success": p,
            "se": math.sqrt(p * (1 - p) / a.episodes),
            "solved": ok,
            "tokens_per_team": tokens / a.episodes,
            "messages_per_team": messages / a.episodes,
            "seconds": round(time.monotonic() - t0, 1),
        }
        print(f"{a.name}: N={n} success {p:.1%} ({ok}/{a.episodes}) -> {path}", flush=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    await sampler.aclose()


if __name__ == "__main__":
    asyncio.run(main())
