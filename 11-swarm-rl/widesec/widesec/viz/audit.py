"""Audit multi-agent traces for functional problems in the env and runner (not model quality).

Reads the viewer's episode bundles (widesec.viz.build output, .json or .json.gz) and checks, per design:
- prompts: every agent's system prompt names its role (team member, boss, worker) and its teammates correctly
- budget: no agent made more tool calls than its design allows, and the 3-calls-left notice came when it should
- board: posts land on the board in order; read_board returns only teammates' messages, each at most once per
  reader, never before it was posted (timed runs), and in board order (read_board(all=true) re-reads are exempt)
- isolation: designs without a board never see post/read_board succeed; independent agents never see each other
- submit: no tool call after an agent's submit
- table: final rows resolve to distinct companies; cell authors are team members
- folding: board messages an agent read and then lost to context folding (it cannot read them again)
Prints a table of violations per check and design, and a few examples of each.

    python -m widesec.viz.audit widesec/viz/app/data [--models m1 m2] [--designs team boss]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BUDGET = {"solo": 40, "solo_long": 160, "independent": 40, "boss": 40, "team": 40, "team2": 40, "team3": 40,
          "team8": 40, "boss2": 40, "boss3": 40, "closed_book": 0}
BOARD_DESIGNS_PREFIX = ("team", "boss")
NOTICE = re.compile(r"\[board: (\d+) new message")
LINE = re.compile(r"^\[(\d+)\] (agent\d+):", re.M)


def load(p: Path):
    return json.loads(gzip.open(p).read() if p.suffix == ".gz" else p.read_text())


def audit(ep: dict, fails: dict, examples: dict, counts: Counter) -> None:
    d = ep["design"]
    names = [a["name"] for a in ep["agents"]]
    has_board = d.startswith(BOARD_DESIGNS_PREFIX)
    key = ep["model"] + "/" + d + "/" + ep["task_id"]

    def fail(check, msg):
        fails[(check, d)] += 1
        if len(examples[check]) < 6:
            examples[check].append(f"{key}: {msg}")

    counts[("episodes", d)] += 1
    # prompts
    for a in ep["agents"]:
        sp = a.get("system") or ""
        if d == "closed_book":
            continue
        if has_board:
            if f"You are {a['name']}" not in sp:
                fail("prompt_identity", f"{a['name']} prompt does not name it")
            if not all(n in sp for n in names):
                fail("prompt_teammates", f"{a['name']} prompt misses a teammate")
            if d.startswith("boss"):
                want = "lead" if a["name"] == names[0] else "worker"
                if want not in sp:
                    fail("prompt_role", f"{a['name']} should be {want}")
        elif "alone" not in sp:
            fail("prompt_solo", f"{a['name']} prompt is not the solo prompt")
    # budget, submit, board per agent
    board = {b["i"]: b for b in ep["board"]}
    for a in ep["agents"]:
        calls = [s for s in a["steps"] if s["k"] == "call" and not (s.get("out") or "").startswith("Not run")]
        cap = BUDGET.get(d)
        if cap and len(calls) > cap:
            fail("budget_exceeded", f"{a['name']} made {len(calls)} calls (cap {cap})")
        seen_sub = False
        got = []
        for j, s in enumerate(calls):
            if seen_sub:
                fail("call_after_submit", f"{a['name']} called {s['name']} after submit")
                break
            if s["name"] == "submit":
                seen_sub = True
            out = s.get("out") or ""
            if s["name"] in ("post", "read_board") and not has_board:
                if "no board" not in out.lower():
                    fail("board_without_board", f"{a['name']} {s['name']} in a no-board design returned: {out[:80]!r}")
            reread = isinstance(s.get("args"), dict) and bool(s["args"].get("all"))
            if s["name"] == "read_board" and reread:
                counts[("board_rereads", d)] += 1
            if s["name"] == "read_board" and has_board and s.get("src") != "folded" and not reread:
                for i, sender in LINE.findall(out):
                    i = int(i)
                    if sender == a["name"]:
                        fail("read_own_message", f"{a['name']} was shown its own message [{i}]")
                    if i in got:
                        fail("read_twice", f"{a['name']} got message [{i}] twice")
                    if got and i < got[-1]:
                        fail("read_out_of_order", f"{a['name']} got [{i}] after [{got[-1]}]")
                    if i not in board or board[i]["sender"] != sender:
                        fail("read_unknown_message", f"{a['name']} got [{i}] from {sender}, not on the board")
                    got.append(i)
                    counts[("deliveries", d)] += 1
            n = NOTICE.search(out)
            if n and s["name"] == "read_board":
                fail("notice_on_read_board", f"{a['name']} read_board result carries an unread notice")
            if cap and j == cap - 4 and s["name"] != "submit" and "3 tool calls left" not in out and d != "closed_book":
                fail("budget_notice_missing", f"{a['name']} call {j + 1} has no 3-left notice")
        # folding: board content the agent read, then lost (read_board only returns unread messages)
        if has_board:
            lost = sum(1 for s in calls if s["name"] == "read_board" and s.get("src") in ("unfolded", "recomputed", "folded")
                       and LINE.search(s.get("out") or ""))
            if lost:
                counts[("board_reads_folded_away", d)] += lost
    # posts: every post call lands on the board, by its author
    if has_board:
        posts = sum(1 for a in ep["agents"] for s in a["steps"] if s["k"] == "call" and s["name"] == "post"
                    and isinstance(s.get("args"), dict) and str(s["args"].get("message", "")).strip()
                    and not (s.get("out") or "").startswith("Not run"))
        if posts != len(ep["board"]):
            fail("posts_vs_board", f"{posts} post calls but {len(ep['board'])} board messages")
        counts[("posts", d)] += len(ep["board"])
        # timed runs: a message is never delivered before it was posted
        if ep.get("timed"):
            posted = {}
            for a in ep["agents"]:
                for s in a["steps"]:
                    if s["k"] == "call" and s.get("post") is not None:
                        posted[s["post"]] = s.get("t")
            for a in ep["agents"]:
                for s in a["steps"]:
                    if s["k"] == "call" and s["name"] == "read_board":
                        for i in s.get("read", []):
                            if posted.get(i) and s.get("t") and s["t"] < posted[i] - 1e-6:
                                fail("read_before_post", f"{a['name']} read [{i}] before it was posted")
    # table
    ciks = [r.get("cik") for r in ep.get("table", []) if r.get("cik") is not None]
    if len(ciks) != len(set(ciks)):
        fail("duplicate_company_rows", f"{len(ciks) - len(set(ciks))} duplicate company rows")
    for r in ep.get("table", []):
        for c, v in r["cells"].items():
            if v.get("agent") not in names:
                fail("cell_author_unknown", f"cell {r['label']}/{c} by {v.get('agent')}")
    # agents that never submitted (ran out of calls or context)
    for a in ep["agents"]:
        counts[(f"end_{a.get('end')}", d)] += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--designs", nargs="*")
    ap.add_argument("--run", default="", help="only episodes of this run (keys prefixed '<run>__'); v1 = unprefixed")
    a = ap.parse_args()
    root = Path(a.data)
    fails, examples, counts = Counter(), defaultdict(list), Counter()
    for p in sorted((root / "ep").glob("*.json*")):
        parts = p.name.split("__")
        run = parts[0] if len(parts) == 5 else "v1"
        if a.run and run != a.run:
            continue
        model, design = parts[-4:-2]
        if (a.models and model not in a.models) or (a.designs and design not in a.designs):
            continue
        audit(load(p), fails, examples, counts)
    designs = sorted({d for _, d in counts})
    checks = sorted({c for c, _ in fails})
    print(f"{'check':28}" + "".join(f"{d:>13}" for d in designs))
    print(f"{'episodes':28}" + "".join(f"{counts[('episodes', d)]:13d}" for d in designs))
    for c in checks:
        print(f"{c:28}" + "".join(f"{fails[(c, d)]:13d}" for d in designs))
    print("\ncounts")
    for c in sorted({c for c, _ in counts if c != "episodes"}):
        print(f"{c:28}" + "".join(f"{counts[(c, d)]:13d}" for d in designs))
    for c in checks:
        print(f"\n{c}:")
        for e in examples[c]:
            print("  ", e)


if __name__ == "__main__":
    main()
