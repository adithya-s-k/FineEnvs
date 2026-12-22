"""Re-grade finished BrowseComp-Plus and FinanceBench runs with a self-hosted judge (no API key), from the saved
transcripts, and measure how the new judge agrees with the old one (and, for FinanceBench, with the paper's human
labels).

    JUDGE_URL=http://127.0.0.1:8200/v1 python -m widesec.ext.regrade --judge qwen3-32b \
        --runs widesec-ext/grid-base-r3/bcp-base widesec-ext/grid-base-r3/fb-base ... --queries q.jsonl --out DIR

A run path is a folder in the runs bucket: BrowseComp-Plus runs are read from their encrypted run.tar.gz.enc (decrypted
only here), FinanceBench runs from their traj/ folders. Output: regraded.jsonl (ids, old and new verdicts, no text) and
summary.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from .browsecomp_plus import GRADER_QWEN, BrowseCompPlus, open_bundle, parse_judge
from .financebench import JUDGE as FB_JUDGE
from .financebench import FinanceBench, validate_judge
from .judge import Judge

BUCKET = "hf://buckets/AdithyaSK/swarm-rl-runs/"


def final_text(messages: dict) -> str:
    for m in reversed((messages or {}).get("agent1") or []):
        if m.get("role") == "assistant" and (m.get("content") or "").strip():
            return m["content"]
    return ""


def fetch(run: str, work: Path) -> Path:
    """The run's transcripts on local disk: <work>/<run name>/traj/..."""
    name = run.rstrip("/").split("/")[-1]
    dst = work / name
    if (dst / "traj").exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    enc = dst / "run.tar.gz.enc"
    r = subprocess.run(["hf", "buckets", "cp", BUCKET + run.rstrip("/") + "/run.tar.gz.enc", str(enc)], capture_output=True)
    if r.returncode == 0 and enc.exists():
        open_bundle(str(enc), str(work))  # unpacks as <work>/<eval name>/...
        enc.unlink()
    else:
        subprocess.run(["hf", "buckets", "sync", BUCKET + run.rstrip("/"), str(dst), "--format", "quiet"], check=True)
    return dst


async def main_async(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)  # decrypted transcripts: kept out of --out, which is published
    judge = Judge(a.judge, concurrency=a.concurrency)
    bcp = {t["id"]: t for t in BrowseCompPlus(queries=a.queries).load()} if a.queries else {}
    fb = {t["id"]: t for t in FinanceBench().load()}
    rows, sem = [], asyncio.Semaphore(a.concurrency)

    async def one(kind, run, tr):
        async with sem:
            tid = tr["task_id"]
            if kind == "bcp":
                t = bcp.get(tid)
                a_ = tr.get("answer") or {}
                resp = (f"Explanation: {a_.get('explanation', '')}\nExact Answer: {a_['answer']}\nConfidence: "
                        f"{a_.get('confidence') or ''}") if a_.get("answer") else final_text(tr.get("messages"))
                prompt = GRADER_QWEN.format(question=t["question"], response=resp, correct_answer=t["answer"]) if t else None
            else:
                t = fb.get(tid)
                a_ = tr.get("answer") or {}
                resp = (f"{a_['answer']}\n\nExplanation: {a_.get('explanation', '')}".strip() if a_.get("answer")
                        else final_text(tr.get("messages")))
                prompt = FB_JUDGE.format(question=t["question"], answer=t["answer"], justification=t["justification"] or "(none)",
                                         response=resp) if t else None
            new = None
            if prompt and resp:
                ok, _ = parse_judge(await judge(prompt))
                new = float(bool(ok))
            elif prompt:
                new = 0.0
            rows.append({"kind": kind, "run": run, "model": tr.get("model"), "setup": tr.get("setup"), "task_id": tid,
                         "seed": tr.get("seed", 0), "old": tr.get("score"), "new": new})

    jobs = []
    for run in a.runs:
        kind = "bcp" if "/bcp" in run else "fb"
        d = fetch(run, work)
        for f in (p for p in d.rglob("*.json") if "traj" in p.parts):
            tr = json.loads(f.read_text())
            if tr.get("errored"):
                continue
            jobs.append(one(kind, run, tr))
    print(f"re-grading {len(jobs)} episodes with {a.judge} at {judge.client.base_url}", flush=True)
    await asyncio.gather(*jobs)
    with open(out / "regraded.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {}
    by = defaultdict(list)
    for r in rows:
        if r["new"] is not None and r["old"] is not None:
            by[r["kind"]].append(r)
    for k, rs in by.items():
        summ[k] = {"n": len(rs), "old_mean": sum(r["old"] for r in rs) / len(rs), "new_mean": sum(r["new"] for r in rs) / len(rs),
                   "agreement": sum((r["old"] >= 0.5) == (r["new"] >= 0.5) for r in rs) / len(rs)}
    if a.validate_fb:
        summ["fb_human_labels"] = await validate_judge(a.validate_fb, judge=a.judge)
    summ["judge_usage"] = judge.usage
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--judge", default="qwen3-32b")
    ap.add_argument("--queries", default="", help="decrypted BrowseComp-Plus queries (from its prep)")
    ap.add_argument("--validate-fb", type=int, default=300, help="also check the judge on N human-labelled answers")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/regrade-work")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
