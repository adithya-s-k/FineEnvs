"""Run a design (solo, solo-long, independent, boss + workers, board team) on one task with any chat model.

Messages are kept in OpenAI chat format; `AnthropicClient` converts them (and replays Claude's thinking blocks).
Every agent has the same budget: `turns` tool calls and a `context` limit on the prompt the provider reports. When a
prompt gets long, old tool results are folded (replaced by a one-line note) so the agent can keep working; the
shared table is its memory. The trajectory, token usage, wall-clock time and grade are returned for logging.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field

from .env import Episode, Library, column_help, tool_schemas
from .grader import Cell, Row, grade
from .numbers import norm_text, parse_agent_number

LIBRARY_NOTE = (
    "The library holds the SEC filings made in calendar year 2025 by about 1,400 US-listed companies: annual reports "
    "(10-K), quarterly reports (10-Q), current reports (8-K), proxy statements (DEF 14A), prospectuses and others. "
    "\"Every company\" in a request means every company whose filings are in this library."
)

RULES = """How to answer:
- Build the answer with set_cells: one row per company (name it by ticker or name, e.g. "Insulet Corp (PODD)"), one cell per requested column, and cite the chunk id where you read the value.
- Use only what you read in the library. A cell counts only if its value is right and the cited chunk (one you were shown) is from that company's own filing and shows the value.
- Wrong values and companies that do not belong lower the score; so do missing cells. Leave a cell empty rather than guess.
- Money in US dollars: in full (205000000) or with a scale word ($205.0 million). Tables often say "in thousands" or "in millions" in their header: convert. Losses and negative values with a minus sign.
- You have {turns} tool calls for searching, reading and the board; set_cells and submit do not count against them. Write cells as you find values, and call submit when you are done."""

TEAM = """You are {me}, one of {n} agents ({names}) working on the same request. All of you write to one shared table (set_cells, read_table) and share a message board (post, read_board). Nobody is in charge: agree among yourselves how to split the work (for example, who takes which companies), avoid doing the same work twice, and share what helps (the company list, where values are found, units). The table is graded once, after everyone has submitted."""

BOSS = """You are {me}, the lead of a team of {n} agents ({names}). Your job: find the full list of companies the request covers, split them among the workers ({workers}) and post each worker's assignment on the board (post), then watch the table (read_table), fill gaps and fix errors yourself. Everyone writes to one shared table, graded after everyone has submitted."""

WORKER = """You are {me}, a worker in a team of {n} agents ({names}); {boss} is the lead and will post your assignment on the board. Read the board first (read_board), fill the cells for the companies assigned to you in the shared table, and post when you are done or blocked. Everyone writes to one shared table, graded after everyone has submitted."""

SOLO = "You are a research agent working alone."

# Extra instructions for leaderless teams, compared in the prompt ablation (`--prompt`). "base" is the benchmark's.
PROTOCOL = """How to work as a team:
1. Start with read_board. If a teammate has posted a plan, follow it.
2. If there is no plan yet, find the companies the request covers, then post a plan that splits them, for example "plan: agent1 takes AAPL, MSFT; agent2 takes GOOG, AMZN". If two plans cross, follow the one from the lowest-numbered agent.
3. Work only on your own companies. Post one short line when you finish them, or when you learn something a teammate needs (another company that belongs, where a value is reported, the units).
4. Before you submit, read_board and read_table, and fill cells your teammates left empty if you still have calls."""

SPLIT_RULE = """How to work as a team:
1. Start with read_board. If a teammate has posted the company list, use it.
2. If not, find the companies the request covers and post the list sorted by ticker, for example "list: AAPL, AMZN, GOOG, MSFT".
3. Split rule, no discussion needed: with {n} agents, agent K takes the companies at positions K, K+{n}, K+{n2}, ... of the sorted list ({example}).
4. Work only on your own companies. Post one short line when you finish them, or when you learn something a teammate needs (another company that belongs, where a value is reported, the units).
5. Before you submit, read_board and read_table, and fill cells your teammates left empty if you still have calls."""

TOOL_TIPS = """Using the tools well:
- To find a value, search inside one company's filing: full_text_search with ticker and form (for example form "10-K"), or find_in_filing on a filing's accession with a phrase such as "total revenue". Avoid paging through open_filing: every page is long and fills your context.
- Cite the chunk id printed with the text that shows the value.
- Write values with set_cells as soon as you have them, several cells per call. Do not read the same filing twice.
- Tool arguments are one JSON object with the exact parameter names."""

VERIFIER = """You are {me}, the checker in a team of {n} agents ({names}). {searchers} search the filings and write the shared table; you make it right. Read the board and the table (read_board, read_table) as it fills. For each cell, open the cited chunk (read_chunk) and check the value, its units and sign and that the chunk is from that company's filing. Fix a wrong value with set_cells citing the chunk that shows the right one; clear a cell the chunk does not support (set_cells with value ""). You cannot add companies. Post what you fixed so the searchers do not repeat the mistake. The table is graded once, after everyone has submitted, so do not submit before the searchers have."""

SPAWN_ROOT = """You are agent1. You can work alone or grow a team as the request needs: spawn starts a copy of you with a fresh context on companies you choose and hands it part of your research calls. The whole team shares {pool} research calls, all yours at the start, and one table and message board. One agent can usually finish 3 to 5 companies before its context or calls run out, so for a bigger request find the company list first, keep a share for yourself and spawn copies for the rest, each with a short brief and enough calls (about 8 per company). Copies can start copies of their own ({depth} levels below you at most, {cap} agents in all). Never give a company to two agents. Every agent writes its own cells and submits when its share is done; the table is graded once, after every agent has submitted."""

SPAWN_CLONE = """You are {me}, a copy started by {parent} to work on part of a request, with a fresh context. Your companies: {companies}. Brief from {parent}: {brief}
You have {calls} research calls. You share the team's table and message board with the other agents. Fill the cells for your companies only, post anything a teammate needs, and submit when your share is done.{further}"""

CONTEXT_TIPS = """- Your context is limited (about 28,000 tokens) and every tool result stays in it. find_in_filing returns a few lines; full_text_search and open_filing return long pages, so use them sparingly and never read the same page twice.
- Write each value with set_cells the moment you read it: cells already written count even if you run out of context later.
- Once half your calls are used, stop looking for new companies and finish the ones you have."""

LEAD_RULE = """How to lead:
1. Find the full list of companies first (company_search, full_text_search), then post the assignment at once: sort the companies by ticker and give them to {workers} in turn (round robin), in one post such as "assign: agent2: AAPL, GOOG; agent3: AMZN, MSFT".
2. Do not research the assigned companies yourself. Then check the table as it fills: read_chunk the cited chunks, fix wrong values (set_cells citing the right chunk) and clear unsupported ones (value ""), and fill cells a worker left empty after it submits.
3. Post a correction when you fix something, so the workers do not repeat the mistake. Submit after the workers have."""

SPAWN_RULE = """When to spawn:
1. If the request names or implies at most 3 companies, do it alone.
2. Otherwise find the company list first (one or two searches), keep 2 or 3 companies for yourself and spawn one copy for each further group of 2 to 3 companies, giving it 8 calls per company and a brief that says which values to find and where they are usually reported (e.g. "capex: cash flow statement in the 10-K").
3. After spawning, work on your own group; read the board before you submit to see what your copies found."""

SPAWN_PLAN = """Your first steps, in this order:
1. One or two searches to list the companies the request covers (company_search, or full_text_search for a topic).
2. If there are more than 3, split them into groups of 2 or 3 and call spawn once per group except the last, which you keep. For example: spawn(brief="revenue and capex from each 2024 10-K: income statement and cash flow statement", companies=["DORM", "MBUU"], calls=16).
3. Then work only on your own group, and read the board before you submit."""

SPAWN_SIZE = """Plan the split from the request before you look for any value:
1. Find every company the request covers: company_search (or full_text_search for a topic or event) with the request's filters, and the next page while a page still adds companies. A company nobody finds is a row nobody fills.
2. Size the work: every company needs one cell per requested column, and a cell usually takes 2 to 3 research calls (find the filing, find the value). Add up what the whole request needs and compare it with the {pool} calls you hold.
3. Choose the team from that: one agent fills about 10 cells before its context is full. Give each copy a group of companies it can finish, calls to match its cells, and a brief naming the values and where they are reported. Keep a group for yourself. A copy the request does not need only adds waiting; a request too big for one agent needs copies from the start.
4. Then work on your own group, and read the board before you submit."""

SPAWN_CAP_NOTE = """Each agent, you included, can make at most {cap} research calls itself (searches, opening and reading filings, read_table). The rest of the team's {pool} calls can only be used by copies: to use them, spawn copies and hand them calls."""

SPAWN_ROOT_OPEN = """You are agent1. You can work alone or grow a team as the request needs: spawn starts a copy of you with a fresh context on companies you choose and hands it part of your research calls. The whole team shares {pool} research calls, all yours at the start, and one table and message board. Copies can start copies of their own ({depth} levels below you at most, {cap} agents in all). Never give a company to two agents. Every agent writes its own cells and submits when its share is done; the table is graded once, after every agent has submitted."""

PARTS = {"protocol", "rule", "tips", "tips2", "lead", "spawnrule", "spawnplan", "spawnsize"}
ALIASES = {"tools": "tips", "protocol_tools": "protocol_tips", "rule_tools": "rule_tips"}
PROMPTS = ("base", "protocol", "tools", "protocol_tools", "rule_tools", "tips2", "rule_tips2", "protocol_tips2",
           "lead_tips2", "spawnrule_tips2")  # named variants (any valid parts combination also works)


def role_sets(roles: str, names: list[str]) -> dict:
    """`Episode` keyword arguments for a design's roles: the verifier (last agent of a "verify" team) may only check
    existing rows; the collaboration balance counts workers only (not a boss, not the verifier)."""
    if roles == "verify" and len(names) > 1:
        return {"verifiers": frozenset(names[-1:]), "workers": tuple(names[:-1])}
    if roles == "boss" and len(names) > 1:
        return {"workers": tuple(names[1:])}
    return {}


@dataclass
class Design:
    name: str
    n: int
    turns: int
    board: bool
    separate: bool = False  # independent tables, merged by vote at the end
    roles: str = "peers"  # "peers", "boss", "verify" or "spawn"
    pool: int = 0  # spawn swarms: the team's research calls, all held by agent1 at the start


DESIGNS = {
    "solo": Design("solo", 1, 40, False),
    "solo_long": Design("solo_long", 1, 160, False),
    "independent": Design("independent", 4, 40, False, separate=True),
    "boss": Design("boss", 4, 40, True, roles="boss"),
    "team": Design("team", 4, 40, True),
    "team2": Design("team2", 2, 40, True),
    "team3": Design("team3", 3, 40, True),
    "boss2": Design("boss2", 2, 40, True, roles="boss"),
    "boss3": Design("boss3", 3, 40, True, roles="boss"),
    "verify3": Design("verify3", 3, 40, True, roles="verify"),
    "spawn": Design("spawn", 1, 120, True, roles="spawn", pool=120),  # starts as one agent; grows by spawning
    "solo120": Design("solo120", 1, 120, False),  # equal-compute control: one agent, one context, a team's 120 calls
    "verify4": Design("verify4", 4, 40, True, roles="verify"),
    "team8": Design("team8", 8, 40, True),
    "closed_book": Design("closed_book", 1, 0, False),
}


# ---------------- model clients ----------------

class Retryable(Exception):
    pass


@dataclass
class ModelSpec:
    name: str  # display name
    provider: str  # "openai_compat" or "anthropic"
    model: str
    base_url: str | None = None
    api_key_env: str = ""
    params: dict = field(default_factory=dict)  # temperature, extra_body, thinking, ...
    concurrency: int = 16


class OpenAICompatClient:
    def __init__(self, spec: ModelSpec):
        from openai import AsyncOpenAI

        self.spec = spec
        self.client = AsyncOpenAI(base_url=spec.base_url, api_key=os.environ.get(spec.api_key_env, "EMPTY"),
                                  timeout=600, max_retries=0)
        self.sem = asyncio.Semaphore(spec.concurrency)

    async def complete(self, messages, tools):
        msgs = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        p = dict(self.spec.params)
        async with self.sem:
            for k in range(12):
                try:
                    kw = {"tools": tools} if tools else {}
                    r = await self.client.chat.completions.create(model=self.spec.model, messages=msgs, **kw, **p)
                    break
                except Exception as e:  # noqa: BLE001
                    status = getattr(e, "status_code", None)
                    if k == 11 or (status is not None and status < 500 and status not in (408, 409, 429)):
                        raise
                    await asyncio.sleep(min(60, 2 ** k + random.random()))
        ch = r.choices[0].message
        msg = {"role": "assistant", "content": ch.content or ""}
        extra = getattr(ch, "model_extra", None) or {}
        if "extra_content" in extra:  # Gemini 3 thought signatures must be sent back unchanged
            msg["extra_content"] = extra["extra_content"]
        if ch.tool_calls:
            msg["tool_calls"] = []
            for tc in ch.tool_calls:
                d = {"id": tc.id or f"call_{random.randrange(1 << 30)}", "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                te = getattr(tc, "model_extra", None) or {}
                if "extra_content" in te:
                    d["extra_content"] = te["extra_content"]
                msg["tool_calls"].append(d)
        u = r.usage
        usage = {"prompt": getattr(u, "prompt_tokens", 0) or 0, "completion": getattr(u, "completion_tokens", 0) or 0}
        det = getattr(u, "completion_tokens_details", None)
        usage["reasoning"] = (getattr(det, "reasoning_tokens", 0) or 0) if det else 0
        rc = getattr(ch, "reasoning_content", None) or getattr(ch, "reasoning", None)
        if rc:
            msg["_reasoning_chars"] = len(rc)
        return msg, usage


class AnthropicClient:
    def __init__(self, spec: ModelSpec):
        from anthropic import AsyncAnthropic

        self.spec = spec
        self.client = AsyncAnthropic(api_key=os.environ.get(spec.api_key_env or "ANTHROPIC_API_KEY"), max_retries=0,
                                     timeout=600)
        self.sem = asyncio.Semaphore(spec.concurrency)

    @staticmethod
    def _convert(messages):
        system = ""
        out: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                if "_anthropic" in m:
                    out.append({"role": "assistant", "content": m["_anthropic"]})
                else:
                    blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                    for tc in m.get("tool_calls", []):
                        blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                                       "input": json.loads(tc["function"]["arguments"] or "{}")})
                    out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "."}]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        # cache the long shared prefix
        if out:
            last = out[-1]
            if isinstance(last["content"], list) and last["content"]:
                last["content"][-1] = {**last["content"][-1], "cache_control": {"type": "ephemeral"}}
        return system, out

    async def complete(self, messages, tools):
        system, msgs = self._convert(messages)
        atools = [{"name": t["function"]["name"], "description": t["function"]["description"],
                   "input_schema": t["function"]["parameters"]} for t in tools]
        p = dict(self.spec.params)
        max_tokens = p.pop("max_tokens", 8192)
        async with self.sem:
            for k in range(12):
                try:
                    kw = {"tools": atools} if atools else {}
                    r = await self.client.messages.create(model=self.spec.model, system=system, messages=msgs,
                                                          max_tokens=max_tokens, **kw, **p)
                    break
                except Exception as e:  # noqa: BLE001
                    status = getattr(e, "status_code", None)
                    if k == 11 or (status is not None and status < 500 and status not in (408, 409, 429)):
                        raise
                    await asyncio.sleep(min(60, 2 ** k + random.random()))
        blocks = [b.model_dump(exclude_none=True) for b in r.content]
        text = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
        calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                 for b in blocks if b["type"] == "tool_use"]
        msg = {"role": "assistant", "content": text, "_anthropic": blocks}
        if calls:
            msg["tool_calls"] = calls
        u = r.usage
        prompt = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        return msg, {"prompt": prompt, "completion": u.output_tokens or 0, "reasoning": 0,
                     "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0}


def make_client(spec: ModelSpec):
    return AnthropicClient(spec) if spec.provider == "anthropic" else OpenAICompatClient(spec)


# ---------------- one agent ----------------

FOLD_NOTE = "[older tool result removed to save context; your table is kept by read_table, re-run the tool if needed]"


NEVER_FOLD = ("read_board", "post")  # board messages cannot be fetched again as unread, and they are short


def fold(messages: list[dict], keep_last: int = 8) -> int:
    """Replace all but the last `keep_last` tool results with a short note, keeping board results. Returns how many
    were folded."""
    idx = [i for i, m in enumerate(messages) if m["role"] == "tool" and m["content"] != FOLD_NOTE
           and m.get("_tool") not in NEVER_FOLD]
    n = 0
    for i in idx[:-keep_last] if keep_last else idx:
        messages[i] = {**messages[i], "content": FOLD_NOTE, "_full": messages[i]["content"]}  # kept for the viewer
        n += 1
    return n


# WIDESEC_FOLD_TO > 0: fold as RL training does (widesec.train.token_chat.TokenAgent._fold) -- keep the last 8, then
# 6, 4, 2 tool results until the prompt is under this share of the context. Unset/0: the benchmark runner's single
# keep-8 fold, which can leave a prompt of long pages above the context (the agent then ends with nothing stored).
FOLD_TO = float(os.environ.get("WIDESEC_FOLD_TO", "0") or 0)


def fold_to_share(messages: list[dict], prompt_tokens: int, context: int) -> int:
    if not FOLD_TO:
        return fold(messages)
    size = lambda: sum(len(str(m.get("content") or "")) for m in messages)  # noqa: E731
    before = max(1, size())
    n = 0
    for keep in (8, 6, 4, 2):
        n += fold(messages, keep_last=keep)
        if prompt_tokens * size() / before <= FOLD_TO * context:
            break
    return n


@dataclass
class AgentRun:
    name: str
    messages: list[dict]
    turns: int = 0
    usage: Counter = field(default_factory=Counter)
    end: str = ""
    folds: int = 0
    no_tool_streak: int = 0
    errors: list[str] = field(default_factory=list)


# The budget counts research (search, list, open, read, find, read_table) and the board. Writing the answer does not
# count: set_cells and submit are free, up to WRITE_LIMIT calls, so an agent that has the values can always write them.
# Once the research budget is used, the agent gets WRITE_REPLIES more replies in which only set_cells and submit run.
FREE_TOOLS = ("set_cells", "submit", "set_answer", "add_answers", "remove_answers")  # the last three: widesec.ext
WRITE_LIMIT = 40
WRITE_REPLIES = 3
NOTE_3_LEFT = "\n[budget: 3 research calls left; set_cells and submit do not count]"
NOTE_USED_UP = "\n[budget: research calls used up. set_cells and submit still work: write your cells now, then submit]"
NOT_RUN = "Not run: your research budget is used up. Write your cells with set_cells, then submit."
NOT_RUN_WRITES = "Not run: write limit reached. Call submit."
# strict submit (widesec.env.STRICT_SUBMIT): after the last research call only submit runs
STRICT_3_LEFT = ("\n[budget: 3 research calls left. Write your cells now: after your last research call only submit "
                 "runs, and an agent that does not submit gets none of its cells graded]")
STRICT_USED_UP = "\n[budget: research calls used up. Call submit now; any other call ends your work ungraded]"
STRICT_ENDED = "Not run: your research calls were used up and you did not submit, so your cells are not graded."


SPAWNED = re.compile(r"\[spawned:(agent\d+)\]$")  # the env's tag ends the spawn reply's first line


async def run_agent(client, ep: Episode, a: AgentRun, tools: list[dict], max_turns: int, context: int, on_spawn=None):
    """One agent's loop. In a spawn swarm the agent's budget is its share of the pool (`ep.budget`, which shrinks
    when it spawns), and `on_spawn(name)` starts each copy it creates."""
    a.end = "turns"
    cap = lambda: ep.budget.get(a.name, 0) if ep.spawn_pool else max_turns  # noqa: E731
    calls = writes = after = 0  # research calls, free calls (set_cells, submit), replies after the budget was used
    if a.messages and "_t" not in a.messages[0]:
        a.messages[0]["_t"] = time.time()  # when this agent started: the viewer's time origin
    while True:
        max_turns = cap()
        if calls >= max_turns:
            after += 1
            if after > WRITE_REPLIES:
                break
        try:
            msg, usage = await client.complete(a.messages, tools)
        except Exception as e:  # noqa: BLE001
            a.errors.append(repr(e)[:500])
            a.end = "error"
            break
        a.usage.update(usage)
        a.usage["requests"] += 1
        msg["_t"] = time.time()  # "_" keys are never sent to a model; they give the viewer one clock for all agents
        msg["_usage"] = {k: usage.get(k, 0) for k in ("prompt", "completion")}  # per call, for derived latency
        a.messages.append(msg)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            a.no_tool_streak += 1
            if a.no_tool_streak >= 2:
                a.end = "no_tool_calls"
                break
            a.messages.append({"role": "user", "content": "Continue with a tool call. When you are done, call submit."})
            continue
        a.no_tool_streak = 0
        done = False
        for tc in tcs:
            name = tc["function"]["name"]
            free = name in FREE_TOOLS
            max_turns = cap()
            if (not free and calls >= max_turns) or (free and writes >= WRITE_LIMIT):  # past the budget: not run
                a.messages.append({"role": "tool", "tool_call_id": tc["id"], "_tool": name, "_t": time.time(),
                                   "content": NOT_RUN if not free else NOT_RUN_WRITES})
                continue
            if free:
                writes += 1
            else:
                calls += 1
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except (json.JSONDecodeError, ValueError) as e:
                ep.malformed += 1
                if not free:
                    ep.count_call(a.name)  # keep the spawn ledger in step with this loop's budget
                out = f"Malformed arguments (not a JSON object): {e}"
            else:
                out = await asyncio.to_thread(ep.call, a.name, name, args)
                if name == "spawn" and on_spawn is not None:
                    for child in SPAWNED.findall(out.strip().split("\n")[0]):  # the reply line, not appended notices
                        on_spawn(child)
            n_unread = ep.unread(a.name) if ep.board else 0
            if n_unread and name != "read_board":
                out += f"\n[board: {n_unread} new message(s); read_board to see them]"
            if not free and calls == max_turns:
                out += NOTE_USED_UP
            elif not free and calls == max_turns - 3:
                out += NOTE_3_LEFT
            a.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out, "_t": time.time(), "_tool": name})
            if name == "submit":
                done = True
                break  # calls after submit in the same message do not run (as on the OpenEnv server)
        a.turns = calls + writes
        if done:
            a.end = "submit"
            break
        if usage.get("prompt", 0) > 0.8 * context:
            a.folds += fold_to_share(a.messages, usage.get("prompt", 0), context)
        if usage.get("prompt", 0) > context:
            a.end = "context"
            break
    ep.submitted.add(a.name)


def prompt_parts(prompt: str) -> set[str]:
    """A prompt variant is "_"-joined parts: protocol (talk to agree a split), rule (fixed round-robin split), tips
    (tool tips), tips2 (tool tips plus context rules), lead (the lead assigns by rule and then checks instead of
    researching), spawnrule (when and how to spawn). The first ablation's names are aliases: tools = tips."""
    parts = set(ALIASES.get(prompt, prompt).split("_")) - {"base", ""}
    unknown = parts - PARTS
    if unknown:
        raise ValueError(f"unknown prompt parts {sorted(unknown)}; parts are {sorted(PARTS)}")
    return parts


def _split_rule(k: int, who: str = "agents") -> str:
    example = "; ".join(f"agent{i + 1}: companies {', '.join(str(i + 1 + j * k) for j in range(3))}, ..." for i in range(k))
    return SPLIT_RULE.format(n=k, n2=2 * k, example=example).replace(f"with {k} agents", f"with {k} {who}")


def system_prompt(design: Design, me: str, names: list[str], prompt: str = "base", spawn: dict | None = None) -> str:
    """The agent's instructions: the design's role text plus the prompt variant's parts (see `prompt_parts`)."""
    parts = prompt_parts(prompt)
    rules = RULES.format(turns=design.turns)
    extra = []
    if (design.n == 1 or design.separate) and design.roles != "spawn":
        head = SOLO
    elif design.roles == "boss":
        boss, workers = names[0], names[1:]
        head = (BOSS.format(me=me, n=design.n, names=", ".join(names), workers=", ".join(workers)) if me == boss
                else WORKER.format(me=me, n=design.n, names=", ".join(names), boss=boss))
        if "lead" in parts and me == boss:
            extra.append(LEAD_RULE.format(workers=", ".join(workers), k=len(workers)))
    elif design.roles == "spawn":
        from .env import SPAWN_MAX_AGENTS, SPAWN_MAX_DEPTH, SPAWN_OWN_CAP

        rules = RULES.format(turns="your").replace("You have your tool calls", "Your research calls are limited (see above)")
        if spawn is None:
            if "spawnsize" in parts:  # no fixed recipe: size the team from the request (companies x columns)
                head = SPAWN_ROOT_OPEN.format(pool=design.pool, depth=SPAWN_MAX_DEPTH, cap=SPAWN_MAX_AGENTS)
                extra.append(SPAWN_SIZE.format(pool=design.pool))
            else:
                head = SPAWN_ROOT.format(pool=design.pool, depth=SPAWN_MAX_DEPTH, cap=SPAWN_MAX_AGENTS)
            if "spawnrule" in parts:
                extra.append(SPAWN_RULE)
            if SPAWN_OWN_CAP:
                extra.append(SPAWN_CAP_NOTE.format(cap=SPAWN_OWN_CAP, pool=design.pool))
            if "spawnplan" in parts:
                extra.append(SPAWN_PLAN)
        else:
            further = (" You may spawn copies for part of your companies if they are too many for you."
                       if spawn.get("depth", 1) < SPAWN_MAX_DEPTH else "")
            head = SPAWN_CLONE.format(me=me, parent=spawn["parent"], companies=", ".join(spawn["companies"]),
                                      brief=spawn.get("brief") or "(none)", calls=spawn["calls"], further=further)
    elif design.roles == "verify":
        searchers = names[:-1]
        if me == names[-1]:
            head = VERIFIER.format(me=me, n=design.n, names=", ".join(names), searchers=" and ".join(searchers))
        else:
            head = TEAM.format(me=me, n=design.n, names=", ".join(names)) + (
                f" {names[-1]} is the checker: it checks your cells against their chunks and fixes or clears wrong ones;"
                f" the searchers are {', '.join(searchers)}.")
            if "protocol" in parts:
                extra.append(PROTOCOL)
            elif "rule" in parts:
                extra.append(_split_rule(len(searchers), "searchers"))
    else:
        head = TEAM.format(me=me, n=design.n, names=", ".join(names))
        if "protocol" in parts:
            extra.append(PROTOCOL)
        elif "rule" in parts:
            extra.append(_split_rule(design.n))
    if "tips2" in parts:
        extra.append(TOOL_TIPS + "\n" + CONTEXT_TIPS)
    elif "tips" in parts:
        extra.append(TOOL_TIPS)
    return "\n\n".join([head, *extra, LIBRARY_NOTE, rules])


def user_prompt(task: dict) -> str:
    return (f"Request:\n{task['request']}\n\nColumns to fill (use these ids in set_cells):\n{column_help(task['columns'])}")


async def run_spawn_swarm(lib: Library, task: dict, design: Design, client, context: int, prompt: str) -> dict:
    """A spawn swarm: agent1 alone with the whole pool; every copy it (or a copy) spawns starts at once."""
    ep = Episode(task, lib, ["agent1"], board=True, spawn_pool=design.pool)
    tools = tool_schemas(board=True, spawn=True)
    t0 = time.time()
    runs: dict[str, AgentRun] = {}
    tasks: list[asyncio.Future] = []

    def start(name: str) -> None:
        if name in runs:
            return
        info = ep.spawn_info(name)
        a = AgentRun(name, [{"role": "system", "content": system_prompt(design, name, ep.agents, prompt, info)},
                            {"role": "user", "content": clone_prompt(task, info) if info else user_prompt(task)}])
        runs[name] = a
        tasks.append(asyncio.ensure_future(run_agent(client, ep, a, tools, design.pool, context, on_spawn=start)))

    start("agent1")
    while any(not t.done() for t in tasks):
        await asyncio.wait([t for t in tasks if not t.done()])
    g = ep.grade()
    usage = Counter()
    for a in runs.values():
        usage.update(a.usage)
    return {
        "task_id": task["id"], "tier": task.get("tier"), "design": design.name, "prompt": prompt,
        "f1": g.f1, "precision": g.precision, "recall": g.recall, "table_success": g.table_success,
        "reward": g.f1 - (0.1 if ep.malformed else 0.0), "malformed": ep.malformed,
        "correct": g.correct, "predicted": g.predicted, "gold": g.gold, "extra_rows": g.extra_rows,
        "missing_rows": g.missing_rows, "reasons": g.reasons, "wall_s": time.time() - t0, "usage": dict(usage),
        "turns": sum(a.turns for a in runs.values()),
        "agents": [{"name": a.name, "turns": a.turns, "end": a.end, "folds": a.folds, "errors": a.errors,
                    "usage": dict(a.usage)} for a in runs.values()],
        "errored": any(a.end == "error" for a in runs.values()), "spawn": ep.spawn_stats(),
        "per_cell": g.per_cell,
        "table": [{"label": r.label, "cik": r.cik, "cells": {c: {"value": x.value, "chunk_id": x.chunk_id, "agent": x.agent}
                                                            for c, x in r.cells.items()}} for r in ep.rows],
        "board": [m.__dict__ for m in ep.msgs], "seen": sorted(ep.seen),
        "messages": {a.name: a.messages for a in runs.values()},
    }


def clone_prompt(task: dict, info: dict) -> str:
    """A spawned copy's first message: its own companies and the columns, with the team's request only as context
    (given the full request first, a copy redoes the whole task instead of its share)."""
    return (f"Your share of the team's work: fill the columns below for these companies only, one row each: "
            f"{', '.join(info['companies'])}. Teammates handle every other company, so do not search for others.\n"
            f"Brief from {info['parent']}: {info.get('brief') or '(none)'}\n\n"
            f"Columns to fill (use these ids in set_cells):\n{column_help(task['columns'])}\n\n"
            f"For context, the team's full request: {task['request']}")


def merge_tables(eps: list[Episode], columns: list[str]) -> tuple[list[Row], set[str]]:
    """Independent agents' tables merged by vote: per company and column, the most common value (parsed), with a
    citation from one of the agents that wrote it."""
    by_cik: dict = {}
    for ep in eps:
        for r in ep.rows:
            key = r.cik if r.cik is not None else ("label", r.label.lower())
            e = by_cik.setdefault(key, {"label": r.label, "cik": r.cik, "votes": {}})
            for c, cell in r.cells.items():
                v = parse_agent_number(cell.value)
                k = round(v, -3) if v is not None else norm_text(cell.value)
                e["votes"].setdefault(c, Counter())[k] += 1
                e.setdefault("cells", {}).setdefault(c, {}).setdefault(k, cell)
    rows = []
    for e in by_cik.values():
        cells = {}
        for c, votes in e["votes"].items():
            k, _ = votes.most_common(1)[0]
            cells[c] = e["cells"][c][k]
        rows.append(Row(e["label"], e["cik"], cells))
    seen = set().union(*[ep.seen for ep in eps])
    return rows, seen


CLOSED_BOOK = """Answer the request below from memory only: you have no tools and no documents. Return only a JSON object
{"rows": [{"company": "<name (TICKER)>", "<column id>": "<value>", ...}, ...]} with one row per company you believe
belongs, using the column ids given. Money in US dollars (in full or with a scale word), losses negative. Omit cells
you do not know."""


async def run_closed_book(lib: Library, task: dict, client) -> dict:
    """The memory baseline: one reply, no tools; graded on values only (citations are not checked), so the score is an
    upper bound on what the model could fill in without searching."""
    import re as _re

    t0 = time.time()
    msgs = [{"role": "system", "content": CLOSED_BOOK}, {"role": "user", "content": user_prompt(task)}]
    try:
        msg, usage = await client.complete(msgs, [])
    except Exception as e:  # noqa: BLE001
        return {"task_id": task["id"], "tier": task.get("tier"), "design": "closed_book", "errored": True, "error": repr(e)[:500]}
    text = msg.get("content") or ""
    m = _re.search(r"\{.*\}", text, _re.S)
    rows = []
    try:
        data = json.loads(m.group(0)) if m else {"rows": []}
        for r in data.get("rows", []):
            label = str(r.get("company", ""))
            cells = {c: Cell(str(v), "__any__") for c, v in r.items() if c != "company" and v not in (None, "")}
            rows.append(Row(label, lib.resolver.resolve(label), cells))
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    # citations waived: a lookup that always "contains" the value, a seen-set holding the placeholder id
    gold_tickers = {r["cik"]: r["ticker"] for r in task["rows"]}
    for row in rows:
        for c in row.cells.values():
            c.chunk_id = f"__any__{row.cik}"

    def lookup(cid):
        cik = int(cid.split("__any__")[1]) if cid.split("__any__")[1] not in ("", "None") else None
        return (gold_tickers.get(cik, "?"), "")

    import widesec.grader as G
    orig = G.chunk_supports
    G.chunk_supports = lambda *a, **k: True
    try:
        g = G.grade(task, rows, {c.chunk_id for r in rows for c in r.cells.values()}, lookup)
    finally:
        G.chunk_supports = orig
    return {"task_id": task["id"], "tier": task.get("tier"), "design": "closed_book", "f1": g.f1, "precision": g.precision,
            "recall": g.recall, "table_success": g.table_success, "reward": g.f1, "malformed": 0, "correct": g.correct,
            "predicted": g.predicted, "gold": g.gold, "extra_rows": g.extra_rows, "missing_rows": g.missing_rows,
            "reasons": g.reasons, "wall_s": time.time() - t0, "usage": dict(usage), "turns": 0, "agents": [],
            "errored": False, "per_cell": g.per_cell, "table": [], "board": [], "messages": {"agent1": msgs + [msg]}}


async def run_design(lib: Library, task: dict, design: Design, client, context: int = 32768,
                     prompt: str = "base") -> dict:
    if design.name == "closed_book":
        return await run_closed_book(lib, task, client)
    if design.roles == "spawn":
        return await run_spawn_swarm(lib, task, design, client, context, prompt)
    names = [f"agent{i + 1}" for i in range(design.n)]
    tools = tool_schemas(board=design.board)
    t0 = time.time()
    if design.separate:
        eps = [Episode(task, lib, [n], board=False) for n in names]
    else:
        eps = [Episode(task, lib, names, board=design.board, **role_sets(design.roles, names))]
    runs = []
    coros = []
    for i, n in enumerate(names):
        ep = eps[i] if design.separate else eps[0]
        a = AgentRun(n, [{"role": "system", "content": system_prompt(design, n, names, prompt)},
                         {"role": "user", "content": user_prompt(task)}])
        runs.append(a)
        coros.append(run_agent(client, ep, a, tools, design.turns, context))
    await asyncio.gather(*coros)
    wall = time.time() - t0
    if design.separate:
        rows, seen = merge_tables(eps, task["columns"])
        g = grade(task, rows, seen, lib.chunk_lookup)
        malformed = sum(e.malformed for e in eps)
        table = rows
    else:
        g = eps[0].grade()
        malformed = eps[0].malformed
        table = eps[0].rows
    usage = Counter()
    for a in runs:
        usage.update(a.usage)
    return {
        "task_id": task["id"], "tier": task.get("tier"), "design": design.name, "prompt": prompt,
        "f1": g.f1, "precision": g.precision, "recall": g.recall, "table_success": g.table_success,
        "reward": g.f1 - (0.1 if malformed else 0.0), "malformed": malformed,
        "correct": g.correct, "predicted": g.predicted, "gold": g.gold, "extra_rows": g.extra_rows,
        "missing_rows": g.missing_rows, "reasons": g.reasons,
        "wall_s": wall, "usage": dict(usage), "turns": sum(a.turns for a in runs),
        "agents": [{"name": a.name, "turns": a.turns, "end": a.end, "folds": a.folds, "errors": a.errors,
                    "usage": dict(a.usage)} for a in runs],
        "errored": any(a.end == "error" for a in runs),
        "per_cell": g.per_cell,
        "table": [{"label": r.label, "cik": r.cik, "cells": {c: {"value": x.value, "chunk_id": x.chunk_id, "agent": x.agent}
                                                            for c, x in r.cells.items()}} for r in table],
        "board": [m.__dict__ for m in (eps[0].msgs if not design.separate else [])],
        "seen": sorted(seen) if design.separate else sorted(eps[0].seen),
        "messages": {a.name: a.messages for a in runs},
    }
