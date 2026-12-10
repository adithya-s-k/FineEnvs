"""The eval matrix: benchmark x model x setup, with score, tokens, API cost and latency, from results.jsonl files
written by `widesec.ext.evaluate` (external benchmarks) and `widesec.evaluate` (Wide SEC v1 / long-horizon).

    python -m widesec.ext.report --runs DIR [DIR ...] --out matrix.json

Cost = prompt and completion tokens at list price ($ per million). Cached prompt tokens are charged at the cache-read
price where the provider reports them (Anthropic); other providers' implicit caching is not credited, so their cost is
an upper bound. Served policies (our 4B models) cost GPU time, reported as wall clock instead.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# $ per million tokens: input, output, cached input. Sources: Anthropic docs (claude-api skill, cached 2026-11-03);
# Google / OpenAI list prices as aggregated in Nov 2026; HF router open models at the median provider price (estimate).
PRICES = {
    "claude-sonnet-5.5": (2.0, 10.0, 0.10), "claude-opus-5.5-low": (4.0, 20.0, 0.20), "claude-haiku-5.5": (0.10, 0.50, 0.01),
    "gemini-3.1-pro": (2.0, 12.0, None), "gemini-3.8-flash": (0.75, 3.75, None), "gpt-6-luna": (0.10, 0.50, None),
    "gpt-4.1": (2.0, 8.0, None), "gpt-5-mini": (0.25, 2.0, None), "deepseek-r1": (0.50, 2.15, None), "gpt-oss-120b": (0.15, 0.60, None), "gpt-oss-20b-high": (0.05, 0.20, None), "gpt-oss-120b-high": (0.15, 0.60, None),
    "gpt-oss-120b-medium": (0.15, 0.60, None), "kimi-k3": (0.60, 2.50, None), "deepseek-v4-pro": (0.50, 2.00, None),
    "qwen3.5-397b": (0.60, 3.60, None),
}


def cost(model: str, usage: dict) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    pin, pout, pcache = p
    prompt, comp = usage.get("prompt", 0), usage.get("completion", 0)
    cached = usage.get("cache_read", 0) if pcache is not None else 0
    return ((prompt - cached) * pin + cached * (pcache or 0) + comp * pout) / 1e6


def load(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        for f in Path(d).rglob("results.jsonl"):
            for line in open(f):
                r = json.loads(line)
                if r.get("errored"):
                    continue
                if "bench" not in r:  # widesec.evaluate: Wide SEC; label and setup from the path <eval>/<model>/<setup>
                    r["bench"] = "widesec-lh" if r.get("tier") == "long" else "widesec-v1"
                    r["score"] = r["f1"]
                    if f.parent.parent.parent.exists() and r.get("model") == "qwen3.5-4b":
                        r["model"] = f.parent.parent.name
                    r["setup"] = f.parent.name
                rows.append(r)
    return rows


def matrix(rows: list[dict]) -> list[dict]:
    agg = defaultdict(list)
    for r in rows:
        agg[(r["bench"], r["model"], r["setup"])].append(r)
    out = []
    for (b, m, s), rs in sorted(agg.items()):
        n = len(rs)
        c = [cost(m, r.get("usage", {})) for r in rs]
        extra = sorted({k for r in rs for k, v in r.items() if k.startswith("m_") and isinstance(v, (int, float))})
        out.append({"bench": b, "model": m, "setup": s, "n": n, "score": sum(r["score"] for r in rs) / n,
                    "calls": sum(r.get("turns", 0) for r in rs) / n,
                    "mtok": sum(r["usage"].get("prompt", 0) + r["usage"].get("completion", 0) for r in rs) / n / 1e6,
                    "cost": (sum(c) / n) if all(x is not None for x in c) else None,
                    "wall_s": sum(r.get("wall_s", 0) for r in rs) / n,
                    **{k[2:]: sum(r.get(k, 0) for r in rs) / n for k in extra}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = matrix(load(a.runs))
    print(f"{'bench':16s} {'model':22s} {'setup':8s} {'n':>4s} {'score':>6s} {'calls':>6s} {'Mtok':>6s} {'$/ep':>6s} {'wall':>6s}")
    for r in m:
        cs = f"{r['cost']:6.3f}" if r["cost"] is not None else "     -"
        print(f"{r['bench']:16s} {r['model']:22s} {r['setup']:8s} {r['n']:4d} {r['score']:6.3f} {r['calls']:6.1f} "
              f"{r['mtok']:6.2f} {cs} {r['wall_s']:6.0f}")
    if a.out:
        Path(a.out).write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
