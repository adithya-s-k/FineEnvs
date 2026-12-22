"""Step 6: natural wording with a round-trip check.

An LLM rewrites each template request the way an analyst would ask it, keeping every constraint. A second call,
which sees only the rewritten text and the column menu, rebuilds the spec. The rewrite is kept only if the rebuilt
spec equals the original (same row filter, dates, named companies and columns); otherwise the template wording, which
is unambiguous by construction, stays. Both versions are stored (`request_template`, `request`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from ..agents import make_client
from ..columns import COLUMNS
from ..evaluate import load_dotenv
from ..models import MODELS

REWRITE = """Rewrite this research request the way a financial analyst would write it to a research assistant: natural,
concise, no bullet points. Keep EVERY constraint exactly: the industry (keep the SIC code number), the state, the
filing type and date range, the 8-K item number, the named companies, every requested column and any definitions in
"Notes". Do not add constraints or columns. Reply with the rewritten request only.

Request:
{req}"""

PARSE = """Read the request and return only a JSON object describing it:
{{"named_companies": [names, or [] if the rows come from a filter], "sic": "the SIC code or prefix digits, or null",
"state": "two-letter state of headquarters, or null", "form8k_item": "e.g. 5.02, or null",
"date_from": "YYYY-MM-DD or null", "date_to": "YYYY-MM-DD or null", "columns": [column ids from the menu]}}

Column menu (id: meaning):
{menu}

Request:
{req}"""


def spec_key(t: dict) -> dict:
    s = t["spec"]
    from .tasks import QUARTERS
    a, b = QUARTERS.get(s.get("period", ""), (None, None))
    return {"named": sorted(r["name"].lower() for r in t["rows"]) if s["type"] == "named" else [],
            "sic": s.get("sic"), "state": s.get("state"), "item": s.get("item"), "from": a, "to": b,
            "columns": sorted(t["columns"])}


def parsed_key(p: dict, t: dict) -> dict:
    names = [str(n).lower() for n in p.get("named_companies") or []]
    gold_names = sorted(r["name"].lower() for r in t["rows"]) if t["spec"]["type"] == "named" else []
    # named companies match if each parsed name is a prefix-ish match of a gold name
    named = gold_names if gold_names and len(names) == len(gold_names) and all(
        any(re.sub(r"[^a-z0-9]", "", g).startswith(re.sub(r"[^a-z0-9]", "", n)[:12]) for g in gold_names) for n in names) else sorted(names)
    sic = str(p.get("sic") or "") or None
    if sic:
        sic = re.sub(r"[^0-9]", "", sic) or None
    return {"named": named, "sic": sic, "state": (p.get("state") or None), "item": (str(p.get("form8k_item")) if p.get("form8k_item") else None),
            "from": p.get("date_from"), "to": p.get("date_to"), "columns": sorted(p.get("columns") or [])}


def same(want: dict, got: dict) -> bool:
    """Specs match; a whole-2025 date range equals no range (every filing in the library is from 2025)."""
    g = dict(got)
    if (g.get("from"), g.get("to")) in (("2025-01-01", "2025-12-31"), ("2025-01-01", None), (None, "2025-12-31")) \
            and want.get("from") is None:
        g["from"] = g["to"] = None
    return want == g


def recheck(t: dict) -> dict:
    w = t.get("wording", {})
    if "want" not in w:
        return t
    ok = same(w["want"], w["parsed"]) and len(w.get("rewritten", "")) > 40
    t = {**t, "wording": {**w, "ok": ok}}
    t["request"] = w["rewritten"] if ok else t["request_template"]
    return t


async def one(client, t: dict, menu: str) -> dict:
    m, _ = await client.complete([{"role": "user", "content": REWRITE.format(req=t["request"])}], [])
    rewritten = (m.get("content") or "").strip()
    m2, _ = await client.complete([{"role": "user", "content": PARSE.format(menu=menu, req=rewritten)}], [])
    txt = m2.get("content") or ""
    mm = re.search(r"\{.*\}", txt, re.S)
    try:
        p = json.loads(mm.group(0)) if mm else {}
    except json.JSONDecodeError:
        p = {}
    want, got = spec_key(t), parsed_key(p, t)
    ok = same(want, got) and len(rewritten) > 40
    t = {**t, "request_template": t["request"], "wording": {"rewritten": rewritten, "parsed": got, "want": want, "ok": ok}}
    if ok:
        t["request"] = rewritten
    return t


async def main_async(a):
    spec = MODELS[a.model]
    client = make_client(spec)
    menu = "\n".join(f"- {c}: {COLUMNS[c].title}" for c in COLUMNS if not COLUMNS[c].hidden)
    tasks = [json.loads(l) for l in open(a.tasks)]
    sem = asyncio.Semaphore(16)

    async def run(t):
        async with sem:
            try:
                return await one(client, t, menu)
            except Exception as e:  # noqa: BLE001
                return {**t, "request_template": t["request"], "wording": {"ok": False, "error": repr(e)[:300]}}

    out = await asyncio.gather(*(run(t) for t in tasks))
    with open(a.out, "w") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    ok = sum(t["wording"]["ok"] for t in out)
    print(f"rewritten and round-tripped: {ok}/{len(out)}; the rest keep the template wording")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--dotenv", default="")
    ap.add_argument("--recheck", action="store_true", help="recompute the round-trip verdict from stored results")
    a = ap.parse_args()
    if a.recheck:
        ts = [recheck(json.loads(l)) for l in open(a.tasks)]
        with open(a.out, "w") as f:
            for t in ts:
                f.write(json.dumps(t) + "\n")
        print(f"rewritten and round-tripped: {sum(t['wording'].get('ok', False) for t in ts)}/{len(ts)}")
        return
    load_dotenv(a.dotenv)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
