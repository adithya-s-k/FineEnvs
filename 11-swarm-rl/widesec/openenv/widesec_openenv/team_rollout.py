"""Run one team episode against a Wide SEC OpenEnv server: N agents, each its own MCP session, one shared team.

The policy is any async `chat(agent, messages, tools) -> assistant message` (OpenAI format with `tool_calls`). A
trainer passes a chat function that samples from the policy and keeps token ids and logprobs on the side; evals pass
an API client. Returns every agent's messages and the team result (the same reward for every agent, given once at
submit, after all teammates have submitted).

    result = await run_team("http://host:8000", split="train", task_id="medium-003", n_agents=4, chat=my_chat)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from typing import Any, Awaitable, Callable

from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.mcp_client import MCPToolClient

Chat = Callable[[str, list[dict], list[dict]], Awaitable[dict]]

# How long one call may wait for the server's reply. `submit` blocks until every teammate has submitted (up to the
# server's team timeout), so OpenEnv's 60 s default dropped every team whose agents finished more than 60 s apart.
MESSAGE_TIMEOUT_S = (float(os.getenv("WIDESEC_TEAM_TIMEOUT_S", "3600")) + float(os.getenv("WIDESEC_TOOL_TIMEOUT_S", "120"))
                     + 60.0)


# Under load (a spawn swarm: ~5 agents x 100+ teams on one server) the server's event loop answered websocket pings
# late: 20 s ping timeouts and 10 s opening handshakes dropped ~6% of spawn episodes (2026-12-07). The server is slow,
# not gone, so wait longer before giving up on it.
WS_PING_TIMEOUT_S = float(os.getenv("WIDESEC_WS_PING_TIMEOUT_S", "180"))
WS_CONNECT_TIMEOUT_S = float(os.getenv("WIDESEC_WS_CONNECT_TIMEOUT_S", "120"))


def _client(base_url: str) -> MCPToolClient:
    try:
        return MCPToolClient(base_url=base_url, message_timeout_s=MESSAGE_TIMEOUT_S, connect_timeout_s=WS_CONNECT_TIMEOUT_S,
                             websocket_ping_interval_s=30.0, websocket_ping_timeout_s=WS_PING_TIMEOUT_S)
    except TypeError:  # an older OpenEnv without these knobs
        return MCPToolClient(base_url=base_url, message_timeout_s=MESSAGE_TIMEOUT_S)


def _text(obs) -> str:
    r = getattr(obs, "result", None)
    if r is None:
        return str(getattr(obs, "error", "") or "")
    content = getattr(r, "content", None) if not isinstance(r, dict) else r.get("content")
    if content:
        return "".join((c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "")) for c in content)
    data = getattr(r, "data", None) if not isinstance(r, dict) else r.get("data")
    return str(data if data is not None else r)


def coerce_args(args: dict, schema: dict | None) -> dict:
    """Fit argument types to the tool's schema before the server validates them. Token-level parsing of Qwen's
    XML tool calls turns "20" into 20 and "" into "", which the server rejected as malformed (a -0.1 and a wasted
    call) although the library path accepts them; a harness artifact, not a policy error."""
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


def _openai_tools(tools) -> list[dict]:
    out = []
    for t in tools:
        schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": schema}})
    return out


SPAWNED = re.compile(r"\[spawned:(agent\d+)\]$")  # the env's tag ends the spawn reply's first line


async def run_agent(base_url: str, agent: str, reset_kwargs: dict, chat: Chat, max_turns: int, on_spawn=None) -> dict:
    async with _client(base_url) as client:
        r = await client.reset(agent=agent, **reset_kwargs)
        meta = r.observation.metadata
        tools = _openai_tools(await client.list_tools())
        if meta.get("tools"):  # the tools this agent's setup offers (spawn only in a spawn swarm)
            tools = [t for t in tools if t["function"]["name"] in meta["tools"]]
        messages = [{"role": "system", "content": meta["system_prompt"]}, {"role": "user", "content": meta["prompt"]}]
        reward, team_result, calls, nudged = None, None, 0, False
        try:
            while True:
                msg = await chat(agent, messages, tools)
                msg = {**msg, "_t": time.time()}  # "_" keys: one clock for the viewer, never sent to a model
                messages.append(msg)
                tcs = msg.get("tool_calls") or []
                if not tcs:
                    if nudged:  # two replies without a tool call: hand in what the team has
                        tcs = [{"id": f"auto-{uuid.uuid4().hex[:8]}", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]
                    else:
                        nudged = True
                        messages.append({"role": "user", "content": "Continue with a tool call. When you are done, call submit."})
                        continue
                nudged = False
                done = False
                for tc in tcs:
                    try:
                        args = json.loads(tc["function"]["arguments"] or "{}")
                        if not isinstance(args, dict):
                            raise ValueError
                    except (json.JSONDecodeError, ValueError):
                        args = {"__malformed__": tc["function"]["arguments"]}
                    schema = next((t["function"]["parameters"] for t in tools if t["function"]["name"] == tc["function"]["name"]), None)
                    if "__malformed__" not in args:
                        args = coerce_args(args, schema)
                    step = await client.step(CallToolAction(tool_name=tc["function"]["name"], arguments=args))
                    calls += 1
                    out = _text(step.observation)
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out, "_t": time.time()})
                    if tc["function"]["name"] == "spawn" and on_spawn is not None:
                        for child in SPAWNED.findall(out.strip().split("\n")[0]):  # the reply line, not appended notices
                            on_spawn(child)
                    if step.done:
                        done = True
                        reward = step.reward
                        team_result = (step.observation.metadata or {}).get("team_result")
                        break
                if done:
                    break
        except Exception:
            # this agent failed (policy or transport): hand in its work so teammates are not left waiting at the
            # barrier until the team deadline, then report the failure
            if reward is None:
                try:
                    await client.step(CallToolAction(tool_name="submit", arguments={}))
                except Exception:  # noqa: BLE001
                    pass
            raise
        return {"agent": agent, "messages": messages, "reward": reward, "team_result": team_result, "tool_calls": calls}


async def run_team(base_url: str, *, split: str, task_id: str | None = None, index: int | None = None,
                   n_agents: int = 4, chat: Chat, design: str | None = None, max_turns: int = 40,
                   team_id: str | None = None, prompt: str = "base") -> dict:
    team_id = team_id or uuid.uuid4().hex
    kw: dict[str, Any] = {"split": split, "team_id": team_id, "n_agents": n_agents, "max_tool_calls": max_turns,
                          "prompt": prompt}
    if task_id:
        kw["task_id"] = task_id
    if index is not None:
        kw["index"] = index
    if design:
        kw["design"] = design
    if design:
        from widesec.agents import DESIGNS

        if design in DESIGNS and DESIGNS[design].roles == "spawn":
            n_agents = 1  # a spawn swarm starts as agent1; copies start when spawned
    agents = [f"agent{i + 1}" for i in range(n_agents)]
    tasks: dict[str, asyncio.Task] = {}

    def start(name: str) -> None:  # every agent at once; a spawn swarm's copies as soon as they are spawned
        if name not in tasks:
            tasks[name] = asyncio.ensure_future(run_agent(base_url, name, kw, chat, max_turns, on_spawn=start))

    for a in agents:
        start(a)
    while any(not t.done() for t in tasks.values()):
        await asyncio.wait([t for t in tasks.values() if not t.done()])
    runs = [t.result() for t in tasks.values()]
    rewards = {r["reward"] for r in runs}
    return {"team_id": team_id, "reward": runs[0]["reward"], "consistent": len(rewards) == 1,
            "team_result": runs[0]["team_result"], "agents": runs}
