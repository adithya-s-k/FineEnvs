# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wide SEC tables as a team world: one shared table, board and spawn pool per team episode.

A port of `widesec_openenv.environment.WideSecEnvironment` (the OpenEnv-only path) onto the swarm
primitives. The tools, budgets, notices and malformed-call accounting are the same code paths on the
same `widesec` library; what changed is who owns what:

| OpenEnv-only path                      | here                                                   |
|----------------------------------------|--------------------------------------------------------|
| one MCP session per agent, `team_id`   | one `WideSecWorld` per team; members call it directly   |
| blocking `submit` barrier in the env   | `submit` returns `Done`; the team runtime's barrier     |
| `Team.finish()` grades in the server   | `snapshot()` -> the task's verifier grades (same code)  |
| spawn starts a session via the client  | `spawn` returns `Spawn(name=agentN)`; the runtime starts it |

The world never sees gold: it reads only the task's public spec (`[metadata.widesec]` in task.toml),
and the verifier joins the snapshot with the gold table kept in the task's `tests/`.

    WIDESEC_DB=/data/index/widesec.sqlite  (the shared library; loaded once per process)
"""

from __future__ import annotations

import inspect
import os
import re
import threading
import tomllib
from pathlib import Path
from typing import Any

import pydantic
from widesec.agents import (DESIGNS, FREE_TOOLS, NOT_RUN, NOT_RUN_WRITES, NOTE_3_LEFT, NOTE_USED_UP, WRITE_LIMIT,
                            Design, clone_prompt, role_sets, system_prompt, user_prompt)
from widesec.env import Episode, Library, tool_schemas

from openenv.harbor.swarm import Done, Spawn, World

REFUSED_LIMIT = 8  # as in the OpenEnv-only path: refused calls past the budget before the agent is submitted for it
SPAWNED = re.compile(r"\[spawned:(agent\d+)\]$")

_LIB: dict[str, Library] = {}
_LIB_LOCK = threading.Lock()
_PY = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
_UNSET = object()


def arg_validator(name: str, params: dict) -> Any:
    """`validate_call` over a function with the tool's signature: what fastmcp runs before the OpenEnv-only server's
    tool function (pydantic lax mode, unknown arguments rejected). Returns the arguments that were given, validated."""
    req = set(params.get("required", []))
    sig = inspect.Signature([inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY, annotation=_PY.get(p.get("type"), Any),
                                               default=inspect.Parameter.empty if k in req else _UNSET)
                             for k, p in params.get("properties", {}).items()])

    def call(**kw: Any) -> dict:
        return {k: v for k, v in kw.items() if v is not _UNSET}

    call.__signature__, call.__name__, call.__qualname__ = sig, name, name
    call.__annotations__ = {q.name: q.annotation for q in sig.parameters.values()} | {"return": dict}
    return pydantic.validate_call(call)


def mcp_error_kind(message: str) -> str:
    """How OpenEnv's `MCPEnvironment` classifies a tool exception (by its text). Only `invalid_args` and
    `tool_not_found` are malformed there; a mistyped argument ("Input should be a valid integer") is an
    `execution_error`: an error text, no -0.1, no call used."""
    m = message.lower()
    if "not found" in m or "unknown tool" in m:
        return "tool_not_found"
    return "invalid_args" if "invalid" in m or "argument" in m else "execution_error"


def library(db: str | None = None) -> Library:
    db = db or os.environ.get("WIDESEC_DB", "/data/index/widesec.sqlite")
    with _LIB_LOCK:
        if db not in _LIB:
            _LIB[db] = Library(db)
        return _LIB[db]


def public_task(task_dir: str | Path) -> dict:
    """The task's public spec (id, tier, request, columns), from task.toml `[metadata.widesec]`."""
    meta = tomllib.loads((Path(task_dir) / "task.toml").read_text()).get("metadata", {})
    if "widesec" not in meta:
        raise ValueError(f"{task_dir}: task.toml has no [metadata.widesec] (build tasks with make_tasks.py)")
    return dict(meta["widesec"])


def coerce_args(args: dict, schema: dict | None) -> dict:
    """Fit argument types to the tool's schema (copied from widesec_openenv.team_rollout): token-level parsing of
    Qwen's XML tool calls turns "20" into 20; the server path accepted those after this coercion."""
    props = (schema or {}).get("properties", {})
    out = dict(args)
    for k, v in args.items():
        t = (props.get(k) or {}).get("type")
        if t == "string" and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = str(v)
        elif t == "string" and isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif t == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
            out[k] = int(v.strip())
        elif t == "boolean" and isinstance(v, str) and v.strip().lower() in ("", "true", "false", "1", "0", "yes", "no"):
            out[k] = v.strip().lower() in ("true", "1", "yes")
        elif t == "array" and isinstance(v, str):
            out[k] = [x.strip() for x in v.split(",") if x.strip()] if (props[k].get("items") or {}).get("type") == "string" else v
    return out


class WideSecWorld(World):
    """One team's Wide SEC episode. `design` and `prompt` are the Wide SEC design and prompt variant."""

    name = "widesec"
    version = "1.0"
    concurrent = True  # `Episode` guards its own state, as it did behind one MCP session per agent

    def __init__(self, context: Any = None, design: str = "team", prompt: str = "base", max_tool_calls: int = 40,
                 db: str | None = None, task: dict | None = None, names: list[str] | None = None) -> None:
        self.context = context
        if task is None:
            task = public_task(context.task["dir"])
        self.task = task
        if names is None:
            names = [n for n, _ in context.config.initial_members()]
        d0 = DESIGNS[design]
        self.spawning = d0.roles == "spawn"
        self.prompt = prompt
        lib = library(db)
        if self.spawning:
            self.ep = Episode(task, lib, names[:1], board=True, spawn_pool=d0.pool)
            self.design = d0
        else:
            self.ep = Episode(task, lib, names, board=len(names) > 1, **role_sets(d0.roles, names))
            self.design = Design(d0.name, len(names), max_tool_calls, len(names) > 1, roles=d0.roles)
        self.schemas = {s["function"]["name"]: s["function"] for s in tool_schemas(board=self.ep.board, spawn=self.spawning)}
        self.validators = {n: arg_validator(n, s["parameters"]) for n, s in self.schemas.items()}
        self.calls: dict[str, int] = {}
        self.writes: dict[str, int] = {}
        self.refused: dict[str, int] = {}
        self.done: set[str] = set()
        self._lock = threading.Lock()

    # -- what members see -------------------------------------------------------------------------
    def manifest(self) -> dict[str, Any]:
        return {"world_api": "v1", "name": self.name, "version": self.version,
                "tools": [{"name": n, "description": s["description"], "parameters": s["parameters"]}
                          for n, s in self.schemas.items()]}

    def prompts(self, agent: Any) -> dict[str, str]:
        names = list(self.ep.agents)
        if self.spawning:
            info = self.ep.spawn_info(agent.name)
            return {"system": system_prompt(self.design, agent.name, names, self.prompt, info),
                    "user": clone_prompt(self.task, info) if info else user_prompt(self.task)}
        return {"system": system_prompt(self.design, agent.name, names, self.prompt), "user": user_prompt(self.task)}

    # -- tools ------------------------------------------------------------------------------------
    def _max_calls(self, a: str) -> int:
        return self.ep.budget.get(a, 0) if self.ep.spawn_pool else self.design.turns

    def _submit(self, a: str) -> None:
        with self._lock:
            self.done.add(a)
        with self.ep._lock:
            self.ep.submitted.add(a)

    def call(self, tool_name: str, args: dict[str, Any], agent: Any) -> Any:
        a, ep = agent.name, self.ep
        if a in self.done:
            return "This agent has already submitted."
        if tool_name == "submit":
            self._submit(a)
            return Done("Submitted. The team's table has been graded.")
        spec = self.schemas.get(tool_name)
        args = coerce_args(args, spec["parameters"] if spec else None)
        try:  # what MCP validates before a tool runs; the same accounting as the OpenEnv-only path
            args = self.validators[tool_name](**args)
        except pydantic.ValidationError as e:
            if mcp_error_kind(str(e)) == "execution_error":
                return f"Error: {e}"
            out = self.on_malformed(agent, tool_name, args)
            return out if isinstance(out, Done) else f"Error: {e}"
        free = tool_name in FREE_TOOLS
        with self._lock:
            calls, writes = self.calls.get(a, 0), self.writes.get(a, 0)
            if (not free and calls >= self._max_calls(a)) or (free and writes >= WRITE_LIMIT):
                self.refused[a] = self.refused.get(a, 0) + 1
                over = self.refused[a] > REFUSED_LIMIT
            else:
                over = None
                if free:
                    self.writes[a] = writes + 1
                else:
                    self.calls[a] = calls + 1
        if over is not None:
            if over:
                self._submit(a)
                return Done("Budget used up and further calls refused: your work was submitted.")
            return NOT_RUN if not free else NOT_RUN_WRITES
        if tool_name in ("post", "read_board") and not ep.board:
            return "There is no board when working alone."
        out = ep.call(a, tool_name, args)
        n = ep.unread(a) if ep.board else 0
        if n and tool_name != "read_board":
            out += f"\n[board: {n} new message(s); read_board to see them]"
        left = self._max_calls(a) - self.calls.get(a, 0)
        if not free and left == 3:
            out += NOTE_3_LEFT
        elif not free and left == 0:
            out += NOTE_USED_UP
        if tool_name == "spawn":
            child = SPAWNED.findall(out.strip().split("\n")[0])
            if child:
                info = ep.spawn_info(child[0])
                return Spawn(role="agent", name=child[0], prompt=clone_prompt(self.task, info), text=out)
        return out

    def on_malformed(self, agent: Any, tool_name: str, raw: Any) -> Done | None:
        """A call that never reached a tool (unknown tool, arguments not JSON, missing a field): -0.1 for the
        team and one research call, as in `WideSecEnvironment._bad_call`."""
        a, ep = agent.name, self.ep
        if a in self.done:
            return None
        with ep._lock:
            ep.malformed += 1
        with self._lock:
            calls = self.calls.get(a, 0)
            if calls < self._max_calls(a):
                ep.count_call(a)
            if calls >= self._max_calls(a):
                self.refused[a] = self.refused.get(a, 0) + 1
                over = self.refused[a] > REFUSED_LIMIT
            else:
                self.calls[a] = calls + 1
                over = False
        if over:
            self._submit(a)
            return Done("Budget used up and further calls refused: your work was submitted.")
        return None

    # -- for the verifier -------------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return snapshot_episode(self.ep, self.task)


def _cell(c: Any) -> dict | None:
    return None if c is None else {"value": c.value, "chunk_id": c.chunk_id, "agent": c.agent}


def snapshot_episode(ep: Episode, task: dict) -> dict[str, Any]:
    """Everything `Team.finish()` reads, as JSON: the table and its write history, what each agent was shown,
    the board, the tool log, the spawn ledger, and the library lookups grading needs (cited chunks and the
    company names the lead's assignment post uses), so the verifier needs no 10 GB index."""
    with ep._lock:
        ep.closed = True
        rows = [{"label": r.label, "cik": r.cik, "cells": {c: _cell(x) for c, x in r.cells.items()}} for r in ep.rows]
        history = [{c: [[who, _cell(x)] for who, x in ep.history.get(id(r), {}).get(c, [])]
                    for c in ep.history.get(id(r), {})} for r in ep.rows]
        cited = {x["chunk_id"] for row in rows for x in row["cells"].values() if x and x["chunk_id"]}
        cited |= {x["chunk_id"] for h in history for entries in h.values() for _, x in entries if x and x["chunk_id"]}
        chunks = {cid: ep.lib.chunk_lookup(cid) for cid in sorted(cited)}
        names = set()
        for m in ep.msgs:
            if "assign" in m.text.lower():
                for _, part in re.findall(r"(agent\d+)\s*[:=]\s*([^;\n]+)", m.text):
                    names |= {n.strip().strip(".") for n in re.split(r",|\band\b", part) if n.strip().strip(".")}
        return {
            "task_id": task["id"], "agents": list(ep.agents), "board": ep.board, "spawn_pool": ep.spawn_pool,
            "verifiers": sorted(ep.verifiers), "workers": list(ep.workers), "rows": rows, "history": history,
            "seen": sorted(ep.seen), "seen_full": sorted(ep.seen_full),
            "seen_by": {a: sorted(v) for a, v in ep.seen_by.items()},
            "msgs": [{"i": m.i, "sender": m.sender, "text": m.text} for m in ep.msgs],
            "submitted": sorted(ep.submitted), "log": ep.log, "malformed": ep.malformed,
            "budget": ep.budget, "used": ep.used, "depth": ep.depth, "start_at": ep.start_at,
            "assigned": {a: [[type(k).__name__, k] for k in ks] for a, ks in ep.assigned.items()},
            "spawns": ep.spawns, "chunks": {k: list(v) if v else None for k, v in chunks.items()},
            "resolve": {n: ep.lib.resolver.resolve(n) for n in sorted(names)},
        }
