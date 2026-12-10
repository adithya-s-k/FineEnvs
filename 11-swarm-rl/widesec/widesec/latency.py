"""Derived latency of a team episode, after Avalon-M1 (arXiv 2611.32539, App. C.2): replay the episode's event log
with one clock per agent, so the number does not depend on how loaded the serving GPUs were.

1. A model call advances the agent's clock by new prompt tokens / R_PREFILL + output tokens / R_DECODE. Only prompt
   tokens new to the agent's context are charged; a context rewritten by folding is charged again in full.
2. A tool call advances it by its measured time (our harness runs an agent's calls one after another).
3. Waiting is free.
4. A spawned copy starts at its parent's clock at the spawn call. Reading the board moves the reader's clock up to the
   sender's clock at the time of each post it receives (posts and spawn notices are the team's messages; the shared
   table is not counted, as in the paper only messages carry dependencies).
5. The episode's latency is the largest clock over all agents.

Also returned: the serial time (sum of every agent's own work: what one agent producing the same tokens and calls would
take) and the critical-path output tokens. Old transcripts without per-call `_usage` fall back to ~4 characters per
token.
"""

from __future__ import annotations

import json
import re

R_PREFILL = 15_000.0  # tokens/s, the paper's fixed reference rates
R_DECODE = 50.0
CHARS_PER_TOKEN = 4.0
BOARD_LINE = re.compile(r"^\[(\d+)\] (agent\d+):", re.M)
SPAWNED = re.compile(r"\[spawned:(agent\d+)\]")


def _chars(m: dict) -> int:
    n = len(m.get("content") or "") + len(m.get("reasoning_content") or m.get("reasoning") or "")
    for tc in m.get("tool_calls") or []:
        n += len(tc.get("function", {}).get("name", "")) + len(tc.get("function", {}).get("arguments") or "")
    return n


def _events(name: str, msgs: list[dict]) -> list[dict]:
    """One agent's transcript as timed events: model calls and tool calls, in order."""
    ev, prompt_chars, last_prompt = [], 0, 0
    t_prev = None
    for m in msgs:
        t = m.get("_t")
        if m.get("role") == "assistant":
            u = m.get("_usage") or {}
            if u.get("prompt"):
                p = int(u["prompt"])
                new = p - last_prompt if p >= last_prompt else p  # a smaller prompt means the context was folded
                last_prompt = p
            else:
                new = prompt_chars / CHARS_PER_TOKEN
                prompt_chars = 0
            out = u.get("completion") or _chars(m) / CHARS_PER_TOKEN
            ev.append({"agent": name, "kind": "model", "t": t, "new_in": max(0.0, new), "out": float(out)})
            prompt_chars += _chars(m)
            t_prev = t
        elif m.get("role") == "tool":
            dur = max(0.0, (t - t_prev)) if (t is not None and t_prev is not None) else 0.0
            ev.append({"agent": name, "kind": "tool", "tool": m.get("_tool", ""), "t": t, "dur": dur,
                       "content": m.get("content") or ""})
            prompt_chars += len(m.get("content") or "")
            t_prev = t
        else:
            prompt_chars += len(m.get("content") or "")
    return ev


def derived_latency(messages: dict[str, list[dict]]) -> dict:
    """`messages`: agent name -> transcript (as run_design returns it). Returns latency_s, serial_s, speedup
    (serial / latency), critical-path output tokens and total output tokens."""
    if not messages:
        return {}
    per = {a: _events(a, ms) for a, ms in messages.items()}
    everything = sorted((e for evs in per.values() for e in evs),
                        key=lambda e: (e["t"] if e["t"] is not None else float("inf")))
    clock = {a: 0.0 for a in messages}
    own = {a: 0.0 for a in messages}        # each agent's own work, for the serial time
    crit_out = {a: 0.0 for a in messages}   # output tokens on the chain that sets the agent's clock
    started: set[str] = set()
    board: list[tuple[str, float, float]] = []  # post index -> (sender, sender clock, sender critical tokens)
    out_total = 0.0
    for e in everything:
        a = e["agent"]
        if e["kind"] == "model":
            dt = e["new_in"] / R_PREFILL + e["out"] / R_DECODE
            clock[a] += dt
            own[a] += dt
            crit_out[a] += e["out"]
            out_total += e["out"]
            continue
        clock[a] += e["dur"]
        own[a] += e["dur"]
        tool, content = e["tool"], e["content"]
        if tool == "post" and content.startswith("Posted"):
            board.append((a, clock[a], crit_out[a]))
        elif tool == "spawn":
            for child in SPAWNED.findall(content.split("\n")[0]):
                board.append((a, clock[a], crit_out[a]))  # the env posts a "[started ...]" notice per copy
                if child in clock and child not in started:
                    clock[child], crit_out[child] = clock[a], crit_out[a]
                    started.add(child)
        elif tool == "read_board":
            for i_s, sender in BOARD_LINE.findall(content):
                i = int(i_s)
                if sender != a and i < len(board) and board[i][1] > clock[a]:
                    clock[a], crit_out[a] = board[i][1], board[i][2]
    latency = max(clock.values())
    serial = sum(own.values())
    who = max(clock, key=clock.get)
    return {"latency_s": round(latency, 1), "serial_s": round(serial, 1),
            "speedup": round(serial / latency, 2) if latency > 0 else None,
            "crit_out_tokens": int(crit_out[who]), "out_tokens": int(out_total), "agents": len(messages),
            "exact_tokens": all(m.get("_usage") for ms in messages.values() for m in ms if m.get("role") == "assistant")}


def from_traj_file(path: str) -> dict:
    with open(path) as f:
        return derived_latency(json.load(f).get("messages") or {})
