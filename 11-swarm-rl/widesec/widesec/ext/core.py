"""A benchmark-agnostic episode for the Wide SEC swarm designs.

`ExtEpisode` has the surface `widesec.agents.run_agent` drives (`call`, `budget`, `spawn_pool`, `count_call`,
`malformed`, `unread`, `board`, `submitted`), so every design (solo, solo120, team3, talk3, spawn) runs unchanged on an
external benchmark. The research tools come from a `Backend` (BM25 over a fixed corpus, or web search); the answer is
either one shared answer slot (`set_answer`, for single-answer benchmarks) or one shared table (`set_cells`). Board,
spawn ledger and budgets follow `widesec.env.Episode`; scoring is the benchmark's own and runs after the episode.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

SPAWN_MAX_AGENTS = 8  # as widesec.env
SPAWN_MAX_DEPTH = 2
SPAWN_MIN_CALLS = 5
MAX_OUT = 9000


def clip(s: str, n: int = MAX_OUT) -> str:
    return s if len(s) <= n else s[:n] + f"\n[... cut at {n} characters]"


class Backend:
    """Research tools. `specs()` lists (name, description, {arg: (type, description)}, required); `call()` returns
    (text, ids shown) where ids are documents or URLs the agent was shown."""

    def specs(self) -> list[tuple]:
        raise NotImplementedError

    def call(self, name: str, args: dict) -> tuple[str, list[str]]:
        raise NotImplementedError


@dataclass
class BoardMsg:
    i: int
    sender: str
    text: str


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.%-]", " ", str(s).lower())).strip()


@dataclass
class TableCell:
    value: str
    source: str
    agent: str


@dataclass
class ExtEpisode:
    """One task for one team. kind "answer": one shared answer; kind "table": one shared table with `columns`."""

    task: dict
    backend: Backend
    agents: list[str]
    kind: str = "answer"
    columns: list[str] = field(default_factory=list)
    board: bool = True
    spawn_pool: int = 0
    unit: str = "leads"  # what a spawn hands out: "rows" or "leads"
    answer: dict = field(default_factory=dict)  # kind "answer": {answer, explanation, confidence, agent}
    answers: list[dict] = field(default_factory=list)  # every set_answer, in order
    rows: dict = field(default_factory=dict)  # kind "table": key -> {"label": str, "cells": {col: TableCell}}
    items: dict = field(default_factory=dict)  # kind "list": normalised answer -> {"text", "agent", "source"}
    msgs: list[BoardMsg] = field(default_factory=list)
    seen: set = field(default_factory=set)
    submitted: set = field(default_factory=set)
    log: list = field(default_factory=list)
    malformed: int = 0

    def __post_init__(self):
        self.agents = list(self.agents)
        self.read_upto = {a: 0 for a in self.agents}
        self._lock = threading.Lock()
        self.budget = {self.agents[0]: self.spawn_pool} if self.spawn_pool else {}
        self.used = {a: 0 for a in self.agents}
        self.depth = {self.agents[0]: 0} if self.spawn_pool else {}
        self.assigned: dict[str, set] = {}
        self.spawns: list[dict] = []
        self.start_at = {self.agents[0]: 0} if self.spawn_pool else {}
        self.research = {n for n, *_ in self.backend.specs()}

    # ---- spawn (as widesec.env.Episode.spawn, keyed by normalised text instead of CIK) ----
    def spawn(self, agent: str, brief: str, items, calls) -> str:
        if not self.spawn_pool:
            raise ValueError("spawn is not available in this setup")
        if isinstance(items, str):
            items = [c.strip() for c in items.split(",") if c.strip()]
        if not isinstance(items, list) or not items or not all(isinstance(c, str) and c.strip() for c in items):
            raise ValueError(f"{self.unit} must be a non-empty list of strings")
        items = [re.sub(r"[\[\]]", "", c).strip()[:200] for c in items]
        if not all(items):
            raise ValueError(f"{self.unit} must be a non-empty list of strings")
        calls = int(calls)
        with self._lock:
            if len(self.agents) >= SPAWN_MAX_AGENTS:
                return f"Not started: the team already has {SPAWN_MAX_AGENTS} agents."
            if agent in self.submitted:
                return "Not started: you have already submitted."
            if self.depth.get(agent, 0) + 1 > SPAWN_MAX_DEPTH:
                return f"Not started: agents {SPAWN_MAX_DEPTH} levels below agent1 cannot start copies."
            left = self.budget.get(agent, 0) - self.used.get(agent, 0)
            if calls < SPAWN_MIN_CALLS or calls > left - 1:
                return (f"Not started: give between {SPAWN_MIN_CALLS} and {max(SPAWN_MIN_CALLS, left - 1)} calls "
                        f"(you have {left} left and keep at least 1).")
            keys = {norm_key(c): c for c in items}
            for other, own in self.assigned.items():
                if other == agent or other in self.submitted:
                    continue
                clash = [keys[k] for k in keys if k in own]
                if clash:
                    return f"Not started: {', '.join(clash)} already assigned to {other}."
            child = f"agent{len(self.agents) + 1}"
            self.agents.append(child)
            self.read_upto[child] = 0
            self.used[child] = 0
            self.budget[child] = calls
            self.budget[agent] -= calls
            self.depth[child] = self.depth.get(agent, 0) + 1
            self.assigned[child] = set(keys)
            if agent in self.assigned:
                self.assigned[agent] -= set(keys)
            self.start_at[child] = self.start_at.get(agent, 0) + self.used.get(agent, 0)
            self.spawns.append({"parent": agent, "child": child, "items": list(keys.values()), "calls": calls,
                                "brief": str(brief)[:1000], "parent_used": self.used.get(agent, 0),
                                "depth": self.depth[child]})
            names = "; ".join(keys.values())
            self.msgs.append(BoardMsg(len(self.msgs), agent, f"[started {child} on {names} with {calls} calls] {str(brief)[:300]}"))
        return f"Started {child} on {names} with {calls} research calls; you have {left - calls - 1} left. [spawned:{child}]"

    def spawn_info(self, agent: str) -> dict | None:
        return next((x for x in self.spawns if x["child"] == agent), None)

    def count_call(self, agent: str) -> None:
        with self._lock:
            self.used[agent] = self.used.get(agent, 0) + 1

    def spawn_stats(self) -> dict:
        crit = max((self.start_at.get(a, 0) + self.used.get(a, 0) for a in self.agents), default=0)
        return {"agents": len(self.agents), "spawns": len(self.spawns), "max_depth": max(self.depth.values(), default=0),
                "critical_path": crit, "calls_used": sum(self.used.values()), "pool": self.spawn_pool,
                "tree": self.spawns}

    # ---- the answer ----
    def set_answer(self, agent: str, answer: str, explanation: str = "", confidence="") -> str:
        answer = str(answer).strip()
        if not answer:
            return "Not stored: the answer is empty."
        with self._lock:
            prev = self.answer.get("answer")
            self.answer = {"answer": answer[:2000], "explanation": str(explanation)[:4000],
                           "confidence": str(confidence)[:20], "agent": agent}
            self.answers.append(dict(self.answer))
        return f"Stored the team's answer: {answer[:300]}" + (f" (replaces {prev[:200]!r})" if prev and prev != answer else "")

    def read_answer(self) -> str:
        if not self.answer:
            return "No answer has been stored yet."
        a = self.answer
        hist = "; ".join(f"{x['agent']}: {x['answer'][:120]}" for x in self.answers[-6:])
        return clip(f"Current answer ({a['agent']}): {a['answer']}\nConfidence: {a['confidence']}\nExplanation: "
                     f"{a['explanation']}\nRecent answers: {hist}")

    # ---- the table ----
    def set_cell(self, agent: str, row: str, column: str, value: str, source: str = "") -> str:
        if column not in self.columns:
            self.malformed += 1
            return f"Unknown column {column!r}. Columns: {', '.join(self.columns)}."
        if not str(row).strip():
            self.malformed += 1
            return "row is required."
        key = norm_key(row)
        with self._lock:
            if str(value).strip() == "":
                r = self.rows.get(key)
                if r is None or column not in r["cells"]:
                    return f"Nothing to clear: {row!r} has no {column} cell."
                r["cells"].pop(column)
                return f"Cleared {column} for {r['label']}."
            r = self.rows.setdefault(key, {"label": str(row).strip()[:300], "cells": {}})
            r["cells"][column] = TableCell(str(value).strip()[:1000], str(source or "").strip()[:500], agent)
        return f"Stored {column} = {str(value)[:200]} in row '{r['label']}'."

    def read_table(self) -> str:
        if not self.rows:
            return "The table is empty."
        out = ["row | " + " | ".join(self.columns)]
        for r in self.rows.values():
            out.append(r["label"] + " | " + " | ".join(
                f"{r['cells'][c].value} [{r['cells'][c].agent}]" if c in r["cells"] else "" for c in self.columns))
        filled = sum(len(r["cells"]) for r in self.rows.values())
        return clip(f"{len(self.rows)} rows, {filled} cells filled\n" + "\n".join(out), 12000)

    def table(self) -> list[dict]:
        """The final table: one dict per row, column -> value (the row label under the first column if unset)."""
        out = []
        for r in self.rows.values():
            d = {c: r["cells"][c].value for c in self.columns if c in r["cells"]}
            if d:
                out.append({"_label": r["label"], **d})
        return out

    # ---- the answer list ----
    def add_answers(self, agent: str, answers, source: str = "") -> str:
        if isinstance(answers, str):
            answers = [answers]
        if not isinstance(answers, list) or not answers:
            raise ValueError("answers must be a non-empty list of strings")
        added, dup = [], 0
        with self._lock:
            for a in answers[:50]:
                a = str(a).strip()[:300]
                k = norm_key(a)
                if not k:
                    continue
                if k in self.items:
                    dup += 1
                    continue
                self.items[k] = {"text": a, "agent": agent, "source": str(source)[:300]}
                added.append(a)
            total = len(self.items)
        return f"Added {len(added)} answer(s)" + (f", {dup} already in the list" if dup else "") + f"; the list has {total}."

    def remove_answers(self, agent: str, answers) -> str:
        if isinstance(answers, str):
            answers = [answers]
        with self._lock:
            gone = [a for a in answers if self.items.pop(norm_key(str(a)), None) is not None]
        return f"Removed {len(gone)} answer(s); the list has {len(self.items)}."

    def read_answers(self) -> str:
        if not self.items:
            return "The answer list is empty."
        return clip(f"{len(self.items)} answers:\n" + "\n".join(f"- {v['text']} [{v['agent']}]" for v in self.items.values()))

    # ---- the board ----
    def post(self, agent: str, text: str) -> str:
        if not self.board:
            return "There is no board in this setup."
        with self._lock:
            self.msgs.append(BoardMsg(len(self.msgs), agent, str(text)[:2000]))
        return "Posted."

    def unread(self, agent: str) -> int:
        return len([m for m in self.msgs[self.read_upto.get(agent, 0):] if m.sender != agent])

    def read_board(self, agent: str, all_messages: bool = False) -> str:
        if not self.board:
            return "There is no board in this setup."
        with self._lock:
            start = 0 if all_messages else self.read_upto[agent]
            new = [m for m in self.msgs[start:] if all_messages or m.sender != agent]
            self.read_upto[agent] = len(self.msgs)
        if not new:
            return "The board is empty." if all_messages else "No new messages."
        return clip("\n".join(f"[{m.i}] {m.sender}: {m.text}" for m in new))

    # ---- dispatch ----
    def call(self, agent: str, name: str, args: dict) -> str:
        try:
            if name in self.research:
                out, ids = self.backend.call(name, args)
                with self._lock:
                    self.seen.update(ids)
            elif name == "set_answer" and self.kind == "answer":
                out = self.set_answer(agent, args["answer"], args.get("explanation", ""), args.get("confidence", ""))
            elif name == "read_answer" and self.kind == "answer":
                out = self.read_answer()
            elif name == "set_cells" and self.kind == "table":
                cells = args["cells"]
                if isinstance(cells, dict):
                    cells = [cells]
                if not isinstance(cells, list) or not cells:
                    raise ValueError("cells must be a non-empty list")
                if len(cells) > 25:
                    raise ValueError("at most 25 cells per call")
                outs = []
                for c in cells:
                    if not isinstance(c, dict):
                        raise ValueError("each cell must be an object")
                    outs.append(self.set_cell(agent, c["row"], c["column"], str(c.get("value", "")), c.get("source", "") or ""))
                out = "\n".join(outs)
            elif name == "read_table" and self.kind == "table":
                out = self.read_table()
            elif name == "add_answers" and self.kind == "list":
                out = self.add_answers(agent, args["answers"], args.get("source", ""))
            elif name == "remove_answers" and self.kind == "list":
                out = self.remove_answers(agent, args["answers"])
            elif name == "read_answers" and self.kind == "list":
                out = self.read_answers()
            elif name == "post":
                out = self.post(agent, args["message"])
            elif name == "read_board":
                out = self.read_board(agent, bool(args.get("all", False)))
            elif name == "spawn":
                out = self.spawn(agent, args.get("brief", ""), args.get(self.unit, args.get("items")), args["calls"])
            elif name == "submit":
                self.submitted.add(agent)
                out = "Submitted. Your work is done; the team's answer is graded when every agent has submitted."
            else:
                self.malformed += 1
                out = f"Unknown tool {name!r}."
        except (KeyError, TypeError, ValueError) as e:
            self.malformed += 1
            out = f"Bad arguments for {name}: {e!r}"
        if name not in ("set_cells", "set_answer", "submit", "add_answers", "remove_answers"):
            with self._lock:
                self.used[agent] = self.used.get(agent, 0) + 1
        self.log.append({"agent": agent, "tool": name, "args": args, "out_chars": len(out)})
        return out


# ---------------- tool schemas ----------------

def _prop(t, d: str) -> dict:
    if isinstance(t, dict):
        return {**t, "description": d}
    if t == "strings":
        return {"type": "array", "items": {"type": "string"}, "description": d}
    return {"type": t, "description": d}


CELL = {"type": "object", "properties": {
    "row": {"type": "string", "description": "the row's key: the entity this row is about, as the request names it"},
    "column": {"type": "string", "description": "one of the requested column names, exactly"},
    "value": {"type": "string", "description": "the value"},
    "source": {"type": "string", "description": "URL of the page that shows the value"}},
    "required": ["row", "column", "value"]}


def tool_schemas(backend: Backend, kind: str, board: bool, spawn: bool, unit: str = "leads") -> list[dict]:
    specs = list(backend.specs())
    if kind == "answer":
        specs += [("set_answer", "Store the team's final answer (free: does not count against your research calls). "
                   "A later set_answer by anyone replaces it. Give the exact answer, a short explanation citing the "
                   "documents that support it, and your confidence.",
                   {"answer": ("string", "the exact final answer, short"), "explanation": ("string", "why, citing document ids"),
                    "confidence": ("string", "your confidence, 0% to 100%")}, ["answer"]),
                  ("read_answer", "Show the team's current answer and recent answers.", {}, [])]
    elif kind == "list":
        specs += [("add_answers", "Add answers to the team's answer list (free: does not count against your research "
                   "calls). One entity per item, named as the question expects; duplicates are ignored.",
                   {"answers": ("strings", "the answers to add"), "source": ("string", "optional: where you read them")},
                   ["answers"]),
                  ("remove_answers", "Remove wrong answers from the team's list (free).",
                   {"answers": ("strings", "the answers to remove")}, ["answers"]),
                  ("read_answers", "Show the team's answer list so far.", {}, [])]
    else:
        specs += [("set_cells", "Write cells of the team's table, up to 25 per call (free: does not count against "
                   "your research calls). One value per cell; an empty value clears a cell.",
                   {"cells": ({"type": "array", "items": CELL}, "the cells to write")}, ["cells"]),
                  ("read_table", "Show the team's table so far.", {}, [])]
    if board:
        specs += [("post", "Post a message on the team board, visible to every teammate.", {"message": ("string", "the message")}, ["message"]),
                  ("read_board", "Read teammates' board messages you have not seen yet. all=true returns the whole board again.",
                   {"all": ("boolean", "return every message on the board")}, [])]
    if spawn:
        what = "rows (entities)" if unit == "rows" else "leads (clues to resolve or candidate answers to check)"
        specs += [("spawn", f"Start a copy of yourself with a fresh context to work on some {what} in parallel. It shares "
                   "the team's answer and the board, and gets `calls` of your remaining research calls (between 5 and all "
                   f"but one of what you have left). Give it a short brief. {unit.capitalize()} already given to another "
                   "agent cannot be given again.",
                   {"brief": ("string", "what the copy should do"), unit: ("strings", f"the {unit} it takes"),
                    "calls": ("integer", "research calls to hand over")}, ["brief", unit, "calls"])]
    specs += [("submit", "Finish your work. Call it once, when you have nothing more to add. The episode ends when every "
               "agent has submitted.", {}, [])]
    return [{"type": "function", "function": {"name": n, "description": d, "parameters": {
        "type": "object", "properties": {k: _prop(t, dd) for k, (t, dd) in props.items()}, "required": req}}}
        for n, d, props, req in specs]
