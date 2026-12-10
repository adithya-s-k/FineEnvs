"""Wide SEC tables as an OpenEnv MCP environment, for single agents and for teams.

One WebSocket session is one agent. `reset(team_id=..., agent=..., n_agents=N)` puts the session on a team: the first
session to reset with a new team_id creates the team's episode (shared table, board, seen-chunk set), the others join
it. Every agent has its own tool-call budget. `submit` ends the agent's turn and waits until every teammate has
submitted (or the team deadline passes); then each agent's final observation carries done=True and the same team
reward, exactly once. No tool reveals a score or the gold table before that (single graded submit).

Solo use is the same with n_agents=1 (the default): submit returns the reward at once.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools import Tool
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolObservation
from openenv.core.env_server.types import EnvironmentMetadata, Observation, State

from widesec.agents import (DESIGNS, clone_prompt, role_sets, FREE_TOOLS, NOT_RUN, NOT_RUN_WRITES, NOTE_3_LEFT, NOTE_USED_UP, WRITE_LIMIT,
                            STRICT_3_LEFT, STRICT_ENDED, STRICT_USED_UP, Design, system_prompt, user_prompt)

REFUSED_LIMIT = 8  # calls refused after the research budget is used before the agent is submitted for it
from widesec.env import STRICT_SUBMIT, Episode, Library, tool_schemas

ENV_NAME = "widesec"
DB = os.getenv("WIDESEC_DB", "/data/index/widesec.sqlite")
TASKS_DIR = os.getenv("WIDESEC_TASKS_DIR", "/data/tasks")  # <split>.jsonl files
MAX_TOOL_CALLS = int(os.getenv("WIDESEC_MAX_TOOL_CALLS", "40"))
TEAM_TIMEOUT_S = float(os.getenv("WIDESEC_TEAM_TIMEOUT_S", "3600"))
TOOL_TIMEOUT_S = float(os.getenv("WIDESEC_TOOL_TIMEOUT_S", "120"))
# Attach the graded cells, table, board and tool log to the team result. Off in training (the result is what the
# agents' final observation carries); on for private evals that audit transcripts. Grades reveal the gold answers.
RESULT_DETAIL = os.getenv("WIDESEC_RESULT_DETAIL", "0") == "1"


class Shared:
    _inst = None
    _lock = threading.Lock()

    def __init__(self):
        self.lib = Library(DB)
        self.splits: dict[str, list[dict]] = {}
        for p in sorted(Path(TASKS_DIR).glob("*.jsonl")):
            self.splits[p.stem] = [json.loads(l) for l in p.open()]
        self.teams: dict[str, "Team"] = {}
        self.teams_lock = threading.Lock()

    @classmethod
    def get(cls) -> "Shared":
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst


@dataclass
class Team:
    team_id: str
    episode: Episode
    n_agents: int
    created: float = field(default_factory=time.time)
    joined: set = field(default_factory=set)
    all_submitted: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def expected(self) -> int:
        """Agents the barrier waits for: fixed for a team, every agent spawned so far for a spawn swarm."""
        return len(self.episode.agents) if self.episode.spawn_pool else self.n_agents

    def submit(self, agent: str):
        with self.lock:
            self.episode.submitted.add(agent)
            if len(self.episode.submitted) >= self.expected():
                self.all_submitted.set()

    def finish(self) -> dict:
        with self.lock, self.episode._lock:  # no write lands while grading (a timed-out team's agents may still write)
            if self.result is None:
                self.episode.closed = True
                g = self.episode.grade()
                malformed = self.episode.malformed
                per_agent = {a: {"correct": 0, "predicted": 0} for a in self.episode.agents}
                for pc in g.per_cell:
                    if pc.get("agent") in per_agent:
                        per_agent[pc["agent"]]["predicted"] += 1
                        per_agent[pc["agent"]]["correct"] += int(pc["ok"])
                # who did the work (for logs and the trainer's optional collaboration bonus; the reward is F1 only)
                contrib = self.episode.contributions(g.per_cell)
                loo = self.episode.leave_one_out(g.f1)
                for a, pa in per_agent.items():
                    pa.update(found=contrib["found"].get(a, 0), posts=contrib["posts"].get(a, 0),
                              filings=contrib["filings"].get(a, 0), loo=loo.get(a, 0.0))
                self.result = {"reward": g.f1 - (0.1 if malformed else 0.0), "f1": g.f1, "precision": g.precision,
                               "recall": g.recall, "table_success": g.table_success, "malformed": malformed,
                               "correct": g.correct, "predicted": g.predicted, "gold": g.gold,
                               "submitted": sorted(self.episode.submitted), "timed_out": not self.all_submitted.is_set(),
                               "dropped": sorted(self.episode.dropped),
                               "per_agent": per_agent, "balance": contrib["balance"], "overlap": contrib["overlap"],
                               "adherence": contrib["adherence"]}
                if self.episode.spawn_pool:
                    self.result["spawn"] = {**self.episode.spawn_stats(), "alloc": self.episode.allocation(g.per_cell)}
                if RESULT_DETAIL:  # audits only (private evals): graded cells, final table, board and tool log
                    ep = self.episode
                    self.result["detail"] = {
                        "per_cell": g.per_cell, "reasons": g.reasons, "extra_rows": g.extra_rows,
                        "missing_rows": g.missing_rows,
                        "table": [{"label": r.label, "cik": r.cik, "cells": {c: {"value": x.value, "chunk_id": x.chunk_id,
                                                                                  "agent": x.agent}
                                                                              for c, x in r.cells.items()}} for r in ep.rows],
                        "board": [m.__dict__ for m in ep.msgs], "log": ep.log,
                        "seen_by": {a: sorted(v) for a, v in ep.seen_by.items()},
                        # correct cells whose cited chunk the team saw only as a search snippet (citation watch)
                        "snippet_only_correct": sum(1 for pc in g.per_cell if pc.get("ok")
                                                    and pc.get("chunk_id") not in ep.seen_full)}
            return self.result


class WideSecState(State):
    split: str = ""
    task_id: str = ""
    team_id: str = ""
    agent: str = ""
    n_agents: int = 1
    tool_calls: int = 0
    max_tool_calls: int = MAX_TOOL_CALLS
    done: bool = False
    reward: float | None = None


def _threaded(fn):
    @functools.wraps(fn)
    async def run(*a, **k):
        return await asyncio.to_thread(fn, *a, **k)
    return run


class WideSecEnvironment(MCPEnvironment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        try:
            self._init()
        except BaseException:  # OpenEnv reports only "factory failed": log why (threads, files, memory) first
            import sys
            import traceback

            n_thr = threading.active_count()
            try:
                n_fd = len(os.listdir("/proc/self/fd"))
            except OSError:
                n_fd = -1
            print(f"WideSecEnvironment() failed: threads={n_thr} fds={n_fd}\n{traceback.format_exc()}",
                  file=sys.stderr, flush=True)
            raise

    def _init(self):
        self.shared = Shared.get()
        self.team: Team | None = None
        self._state = WideSecState()
        self._final: dict | None = None
        self._writes = self._refused = 0
        mcp = FastMCP("widesec")
        schemas = {s["function"]["name"]: s["function"] for s in tool_schemas(board=True, spawn=True)}
        for name, fn in self._handlers().items():
            spec = schemas[name]
            wrapped = fn if asyncio.iscoroutinefunction(fn) else _threaded(fn)
            tool = Tool.from_function(wrapped, name=name, description=spec["description"])
            mcp.add_tool(tool.model_copy(update={"parameters": spec["parameters"]}))
        super().__init__(mcp)

    # ---- tools ----
    def _call(self, name: str, args: dict) -> str:
        if self.team is None:
            return "Call reset first."
        if self._state.done:
            return "This agent has already submitted."
        free = name in FREE_TOOLS  # writing the answer does not use the research budget (see widesec.agents)
        ep = self.team.episode
        if ep.spawn_pool:  # a spawn swarm: the agent's share of the pool, which shrinks when it spawns
            self._state.max_tool_calls = ep.budget.get(self._state.agent, 0)
        if STRICT_SUBMIT and self._state.tool_calls >= self._state.max_tool_calls and name != "submit":
            return self._end_ungraded()
        if (not free and self._state.tool_calls >= self._state.max_tool_calls) or (free and self._writes >= WRITE_LIMIT):
            self._refused += 1
            if self._refused > REFUSED_LIMIT:
                self._submit()
                return "Budget used up and further calls refused: your work was submitted."
            return NOT_RUN if not free else NOT_RUN_WRITES
        if free:
            self._writes += 1
        else:
            self._state.tool_calls += 1
        self._state.step_count += 1
        if name in ("post", "read_board") and not ep.board:
            return "There is no board when working alone."
        out = ep.call(self._state.agent, name, args)
        n = ep.unread(self._state.agent) if ep.board else 0
        if n and name != "read_board":
            out += f"\n[board: {n} new message(s); read_board to see them]"
        left = self._state.max_tool_calls - self._state.tool_calls
        if not free and left == 3:
            out += STRICT_3_LEFT if STRICT_SUBMIT else NOTE_3_LEFT
        elif not free and left == 0:
            out += STRICT_USED_UP if STRICT_SUBMIT else NOTE_USED_UP
        return out

    def _end_ungraded(self) -> str:
        """Strict submit: the agent made a call other than submit after its research budget: it is done, its cells are
        not graded, and it joins the barrier so teammates are not kept waiting."""
        with self.team.lock:
            self.team.episode.dropped.add(self._state.agent)
        self._submit()
        return STRICT_ENDED

    def _submit(self) -> str:
        team = self.team
        team.submit(self._state.agent)
        deadline = team.created + TEAM_TIMEOUT_S
        team.all_submitted.wait(timeout=max(0.0, deadline - time.time()))
        res = team.finish()
        self._final = res
        self._state.done = True
        self._state.reward = res["reward"]
        return "Submitted. The team's table has been graded."

    async def _submit_async(self) -> str:
        """`_submit` without holding a worker thread while waiting at the barrier: with many teams, threads parked
        in submit exhausted the pool and stalled every other tool call until the team deadline."""
        team = self.team
        await asyncio.to_thread(team.submit, self._state.agent)
        deadline = team.created + TEAM_TIMEOUT_S
        while not team.all_submitted.is_set():
            left = deadline - time.time()
            if left <= 0:
                break
            await asyncio.sleep(min(0.25, left))
        res = await asyncio.to_thread(team.finish)
        self._final = res
        self._state.done = True
        self._state.reward = res["reward"]
        return "Submitted. The team's table has been graded."

    def _handlers(self) -> dict[str, Any]:
        c = self._call

        def company_search(query: str = "", state: str = "", industry_code: str = "", page: int = 1) -> str:
            return c("company_search", {"query": query, "state": state, "industry_code": industry_code, "page": page})

        def list_filings(ticker: str, form: str = "") -> str:
            return c("list_filings", {"ticker": ticker, "form": form})

        def full_text_search(query: str, form: str = "", ticker: str = "", industry_code: str = "",
                             date_from: str = "", date_to: str = "", page: int = 1) -> str:
            return c("full_text_search", {"query": query, "form": form, "ticker": ticker, "industry_code": industry_code,
                                          "date_from": date_from, "date_to": date_to, "page": page})

        def open_filing(accession: str, page: int = 1) -> str:
            return c("open_filing", {"accession": accession, "page": page})

        def read_chunk(chunk_id: str) -> str:
            return c("read_chunk", {"chunk_id": chunk_id})

        def find_in_filing(accession: str, text: str) -> str:
            return c("find_in_filing", {"accession": accession, "text": text})

        def set_cells(cells: list) -> str:
            return c("set_cells", {"cells": cells})

        def read_table() -> str:
            return c("read_table", {})

        def post(message: str) -> str:
            return c("post", {"message": message})

        def read_board(all: bool = False) -> str:  # noqa: A002  (the tool's argument name)
            return c("read_board", {"all": all})

        def spawn(brief: str, companies: list, calls: int) -> str:
            return c("spawn", {"brief": brief, "companies": companies, "calls": calls})

        async def submit() -> str:  # async: the barrier wait must not hold a worker thread
            if self.team is None:
                return "Call reset first."
            if self._state.done:
                return "Already submitted."
            self._state.step_count += 1
            return await self._submit_async()

        return {f.__name__: f for f in (company_search, list_filings, full_text_search, open_filing, read_chunk,
                                        find_in_filing, set_cells, read_table, post, read_board, spawn,
                                        submit)}

    # ---- task API ----
    def list_splits(self) -> list[dict]:
        return [{"name": s, "num_tasks": len(t)} for s, t in self.shared.splits.items()]

    def num_tasks(self, split: str) -> int:
        return len(self.shared.splits[split])

    def get_task(self, split: str, index: int) -> dict:
        t = self.shared.splits[split][int(index)]
        return {"index": int(index), "id": t["id"], "tier": t.get("tier"), "request": t["request"], "columns": t["columns"]}

    # ---- episode ----
    def reset(self, seed: int | None = None, episode_id: str | None = None, split: str | None = None,
              index: int | None = None, task_id: str | None = None, team_id: str | None = None,
              agent: str | None = None, n_agents: int = 1, design: str | None = None,
              max_tool_calls: int | None = None, prompt: str = "base", **kwargs) -> Observation:
        sh = self.shared
        split = split or next(iter(sh.splits))
        tasks = sh.splits[split]
        if task_id:
            task = next(t for t in tasks if t["id"] == task_id)
        else:
            import random
            task = tasks[int(index) if index is not None else random.Random(seed).randrange(len(tasks))]
        n_agents = max(1, int(n_agents))
        d0 = DESIGNS.get(design or ("team" if n_agents > 1 else "solo"))
        spawning = d0.roles == "spawn"
        if spawning:
            n_agents = 1
        names = [f"agent{i + 1}" for i in range(n_agents)]
        agent = agent or names[0]
        team_id = team_id or episode_id or uuid.uuid4().hex
        with sh.teams_lock:
            team = sh.teams.get(team_id)
            if spawning and team is not None:
                names = list(team.episode.agents)  # a copy joining: it must have been spawned already
            if agent not in names:
                raise ValueError(f"agent must be one of {names}")
            if team is None:
                ep = (Episode(task, sh.lib, names, board=True, spawn_pool=d0.pool) if spawning else
                      Episode(task, sh.lib, names, board=n_agents > 1, **role_sets(d0.roles, names)))
                team = Team(team_id, ep, n_agents)
                sh.teams[team_id] = team
            elif team.episode.task["id"] != task["id"]:
                raise ValueError(f"team {team_id} is working on {team.episode.task['id']}, not {task['id']}")
            if agent in team.joined:
                raise ValueError(f"{agent} already joined team {team_id}")
            team.joined.add(agent)
            # forget finished teams after a while
            for k in [k for k, t in sh.teams.items() if t.result and time.time() - t.created > 2 * TEAM_TIMEOUT_S]:
                sh.teams.pop(k, None)
        self.team = team
        self._final = None
        self._writes = self._refused = 0
        userp = user_prompt(task)
        if spawning:
            d = d0
            budget = team.episode.budget.get(agent, 0)
            info = team.episode.spawn_info(agent)
            sysp = system_prompt(d, agent, names, prompt, info)
            if info:
                userp = clone_prompt(task, info)
        else:
            d = Design(d0.name, n_agents, max_tool_calls or MAX_TOOL_CALLS, n_agents > 1, roles=d0.roles)
            budget = d.turns
            sysp = system_prompt(d, agent, names, prompt)
        tools = [t["function"]["name"] for t in tool_schemas(board=team.episode.board, spawn=spawning)]
        self._state = WideSecState(episode_id=team_id, split=split, task_id=task["id"], team_id=team_id, agent=agent,
                                   n_agents=n_agents, max_tool_calls=budget)
        return Observation(done=False, reward=None, metadata={
            "system_prompt": sysp, "prompt": userp, "task_id": task["id"], "tier": task.get("tier"),
            "team_id": team_id, "agent": agent, "agents": names, "columns": task["columns"], "max_tool_calls": budget,
            "tools": tools})

    def step(self, action: Any, timeout_s: float | None = None, **kwargs) -> Observation:
        obs = super().step(action, timeout_s=timeout_s or TEAM_TIMEOUT_S + TOOL_TIMEOUT_S, **kwargs)
        if self._bad_call(obs):
            self._submit()
        return self._terminal(obs)

    async def step_async(self, action: Any, timeout_s: float | None = None, **kwargs) -> Observation:
        obs = await super().step_async(action, timeout_s=timeout_s or TEAM_TIMEOUT_S + TOOL_TIMEOUT_S, **kwargs)
        if self._bad_call(obs):
            await self._submit_async()
        return self._terminal(obs)

    def _bad_call(self, obs: Observation) -> bool:
        """A call MCP rejects before it reaches a tool (unknown tool, arguments that are not JSON or miss a required
        field) is malformed, as in the library (`Episode.call`): it costs the -0.1 and one tool call of the budget.
        Returns True when the budget was already used up, so the agent's work is submitted."""
        err = getattr(obs, "error", None) if isinstance(obs, CallToolObservation) else None
        kind = getattr(getattr(err, "error_type", None), "value", None)
        if kind not in ("invalid_args", "tool_not_found") or self.team is None or self._state.done:
            return False
        with self.team.lock:
            self.team.episode.malformed += 1
        if self._state.tool_calls < self._state.max_tool_calls:  # it uses a research call: keep the ledger in step
            self.team.episode.count_call(self._state.agent)
        if self._state.tool_calls >= self._state.max_tool_calls:
            self._refused += 1
            return self._refused > REFUSED_LIMIT
        self._state.tool_calls += 1
        self._state.step_count += 1
        return False

    def _terminal(self, obs: Observation) -> Observation:
        if self._state.done and isinstance(obs, CallToolObservation) and self._final is not None:
            obs.done = True
            obs.reward = self._final["reward"]
            obs.metadata = {**(obs.metadata or {}), "team_result": self._final}
            self._final = None  # the reward is reported exactly once
        return obs

    def _step_impl(self, action: Any, timeout_s: float | None = None, **kwargs) -> Observation:
        return Observation(done=self._state.done, reward=None, metadata={"error": "Use MCP actions: list_tools, then call_tool."})

    @property
    def state(self) -> WideSecState:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(name=ENV_NAME, version="0.1.0", description=(
            "Wide SEC tables: fill a table about many companies by searching 2025 SEC filings with EDGAR-like tools. "
            "Single agents or teams (sessions sharing a team_id share one table and a message board); one team reward, "
            "cell F1 with citation checks, given once at submit."))
