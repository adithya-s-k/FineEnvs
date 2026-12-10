"""Aggregate the 4B grid (base model in every setup, each trained checkpoint in its own setup, every training stage)
into one table: benchmark x configuration x stage, with score, benchmark-specific metrics, calls, tokens and wall time.

    python -m widesec.ext.grid_report --runs DIR [DIR ...] --out grid.json

DIRs are synced job outputs (widesec-ext/grid-*): Wide SEC v1/lh as <eval>/<label>/<setup>/scores.jsonl, BrowseComp-Plus
as <eval>/scores.jsonl, QAMPARI and FinanceBench as <eval>/results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

BENCH = {"v1": "Wide SEC v1", "lh": "Wide SEC long-horizon", "bcp": "BrowseComp-Plus", "qampari": "QAMPARI",
         "fb": "FinanceBench", "trqa_wiki2": "TRQA Wiki2", "trqa_ecommerce": "TRQA E-commerce"}
CONFIG = {  # checkpoint label prefix -> (configuration, setup)
    "talk3": ("Talking team x3", "talk3"), "team3": ("Fixed split x3", "team3"), "solo120": ("One agent, 120 calls", "solo120"),
    "spawn": ("Spawn (original prompt)", "spawn"), "spawnsize": ("Spawn, request-sized", "spawnsize"),
    "boss3": ("Lead + 2 workers", "boss3"), "team2loo": ("Fixed split x2 + own credit", "team2"),
    "team3loo": ("Fixed split x3 + own credit", "team3"), "solo": ("One agent, 40 calls", "solo"),
    "team3r2": ("Fixed split x3, round 2", "team3"), "team3r3": ("Fixed split x3, round 3", "team3")}
SETUP_CONFIGS = defaultdict(list)  # setup -> configurations trained in it (a base run in that setup is their stage 0)
for k, (c, s) in CONFIG.items():
    SETUP_CONFIGS[s].append(k)
EXTRA = {"bcp": ["m_recall", "m_searches"], "qampari": ["m_precision", "m_recall", "m_n_pred"],
         "fb": ["m_evidence_recall", "m_doc_found", "m_searches"], "v1": ["precision", "recall"], "lh": ["precision", "recall"],
         "trqa_wiki2": ["m_sm10", "m_gold_recall", "m_answered"], "trqa_ecommerce": ["m_sm10", "m_gold_recall", "m_answered"]}


def rows_of(d: Path) -> list[dict]:
    rows = []
    for name in ("results.jsonl", "scores.jsonl"):
        for f in d.rglob(name):
            if "traj" in f.parts:
                continue
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    if "bench" not in r or str(r.get("bench", "")).startswith("widesec"):
                        r["model"], r["setup"] = f.parent.parent.name, f.parent.name  # <eval>/<label>/<setup>/
                    rows.append(r)
    return rows


def label_info(label: str) -> tuple[str, int]:
    """(config key, stage in updates) of a model label: 'talk3-140' -> ('talk3', 140); the base model -> ('base', 0)."""
    if label.startswith("qwen3.5-4b-base"):
        return "base", 0
    m = re.match(r"(.+)-(\d+)$", label)
    return (m.group(1), int(m.group(2))) if m else (label, -1)


def build(dirs: list[str]) -> dict:
    cells = defaultdict(list)
    for d in dirs:
        for ev in Path(d).iterdir() if Path(d).exists() else []:
            if not ev.is_dir():
                continue
            b = ev.name.split("-")[0]
            if b == "trqa":  # trqa-<split>-<tag>: one benchmark per split
                b = "trqa_" + ev.name.split("-")[1]
            if b not in BENCH:
                continue
            seen = set()
            for r in rows_of(ev):
                key = (r.get("model"), r.get("setup"), r.get("task_id"), r.get("seed", 0))
                if r.get("errored") or key in seen:
                    continue
                seen.add(key)
                cells[(b, r["model"], r["setup"])].append(r)
    out = []
    for (b, model, setup), rs in sorted(cells.items()):
        cfg, stage = label_info(model)
        n = len(rs)
        sc = [float(r.get("score") if r.get("score") is not None else r.get("f1") or 0) for r in rs]
        mean = sum(sc) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in sc) / (n - 1)) if n > 1 else 0.0
        u = [r.get("usage") or {} for r in rs]
        row = {"bench": b, "bench_name": BENCH[b], "model": model, "config": cfg, "stage": stage, "setup": setup,
               "configs_in_setup": SETUP_CONFIGS.get(setup, []), "n": n, "score": mean, "ci95": 1.96 * sd / math.sqrt(n),
               "calls": sum(r.get("turns") or 0 for r in rs) / n,
               "ktok": sum(x.get("prompt", 0) + x.get("completion", 0) for x in u) / n / 1e3,
               "wall_s": sum(r.get("wall_s") or 0 for r in rs) / n,
               "agents": sum(len(r.get("agents") or []) for r in rs) / n}
        lat = [r["dlat"]["latency_s"] for r in rs if isinstance(r.get("dlat"), dict) and r["dlat"].get("latency_s") is not None]
        if lat:
            row["dlat_s"] = sum(lat) / len(lat)
        for k in EXTRA.get(b, []):
            vals = [r.get(k) for r in rs if isinstance(r.get(k), (int, float))]
            if vals:
                row[k.removeprefix("m_")] = sum(vals) / len(vals)
        out.append(row)
    return {"benchmarks": BENCH, "configs": {k: {"name": c, "setup": s} for k, (c, s) in CONFIG.items()}, "rows": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    g = build(a.runs)
    print(f"{'bench':8s} {'model':18s} {'setup':10s} {'n':>4s} {'score':>6s} {'±':>5s} {'calls':>6s} {'ktok':>6s} {'wall':>5s}")
    for r in g["rows"]:
        print(f"{r['bench']:8s} {r['model']:18s} {r['setup']:10s} {r['n']:4d} {r['score']:6.3f} {r['ci95']:5.3f} "
              f"{r['calls']:6.1f} {r['ktok']:6.0f} {r['wall_s']:5.0f}")
    if a.out:
        Path(a.out).write_text(json.dumps(g, indent=1))


if __name__ == "__main__":
    main()
