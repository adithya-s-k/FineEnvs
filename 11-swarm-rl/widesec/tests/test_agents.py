"""The runner loop with a scripted model: budgets, board notices, folding, independent merge, closed book."""

import asyncio
import json

import pytest

from fixture import TASKS, build
from widesec.agents import DESIGNS, FOLD_NOTE, fold, run_design
from widesec.env import Library


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    db, _ = build(tmp_path_factory.mktemp("lib"))
    return Library(str(db))


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{abs(hash((name, json.dumps(args)))) % 10**8}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}]}


class Scripted:
    """agent1 does AAA, the others do BBB; each reads, writes, submits."""

    def __init__(self):
        self.pos = {}

    async def complete(self, messages, tools):
        me = messages[0]["content"].split("You are ")[1].split(",")[0].split(" ")[0] if "You are agent" in messages[0]["content"] else "agent1"
        if not tools:  # closed book
            return {"role": "assistant", "content": json.dumps({"rows": [{"company": "Alpha Medical Corp", "revenue": "120.5 million"}]})}, {"prompt": 10, "completion": 10}
        plan = {
            "agent1": [call("read_chunk", chunk_id="a-1"),
                       call("set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120500000", "chunk_id": "a-1"}]),
                       call("submit")],
        }.get(me, [call("read_chunk", chunk_id="b-1"),
                   call("set_cells", cells=[{"company": "BBB", "column": "revenue", "value": "56.3 million", "chunk_id": "b-1"}]),
                   call("submit")])
        i = self.pos.get(me, 0)
        self.pos[me] = i + 1
        return (plan[i] if i < len(plan) else {"role": "assistant", "content": "done"}), {"prompt": 100, "completion": 20}


def test_solo(lib):
    r = asyncio.run(run_design(lib, TASKS[0], DESIGNS["solo"], Scripted()))
    assert r["correct"] == 1 and r["agents"][0]["end"] == "submit" and r["turns"] == 3


def test_team(lib):
    r = asyncio.run(run_design(lib, TASKS[0], DESIGNS["team2"], Scripted()))
    assert r["correct"] == 2 and r["gold"] == 6 and all(a["end"] == "submit" for a in r["agents"])


def test_independent_merge(lib):
    r = asyncio.run(run_design(lib, TASKS[0], DESIGNS["independent"], Scripted()))
    # independent agents all get the solo prompt, so the script sends every one to AAA; the vote keeps that cell
    assert r["correct"] == 1 and len(r["agents"]) == 4 and r["board"] == []


def test_closed_book(lib):
    r = asyncio.run(run_design(lib, TASKS[0], DESIGNS["closed_book"], Scripted()))
    assert r["correct"] == 1 and r["design"] == "closed_book"


def test_fold_keeps_recent():
    msgs = [{"role": "tool", "content": f"r{i}", "tool_call_id": str(i)} for i in range(12)]
    assert fold(msgs, keep_last=8) == 4
    assert [m["content"] for m in msgs[:4]] == [FOLD_NOTE] * 4 and msgs[4]["content"] == "r4"


class Burst:
    """One reply with 5 reads under a research budget of 3: 3 run, 2 are answered 'Not run'; submit is free."""

    async def complete(self, messages, tools):
        if any(m["role"] == "tool" for m in messages):
            return {"role": "assistant", "content": "", "tool_calls": [call("submit")["tool_calls"][0]]}, {"prompt": 10, "completion": 5}
        tcs = [{"id": f"b{i}", "type": "function", "function": {"name": "read_chunk", "arguments": json.dumps({"chunk_id": "a-1"})}}
               for i in range(5)]
        return {"role": "assistant", "content": "", "tool_calls": tcs}, {"prompt": 10, "completion": 5}


def test_budget_caps_parallel_calls(lib):
    import dataclasses

    d = dataclasses.replace(DESIGNS["solo"], turns=3)
    r = asyncio.run(run_design(lib, TASKS[0], d, Burst()))
    tool_msgs = [m for m in r["messages"] if m["role"] == "tool"] if isinstance(r["messages"], list) else \
        [m for m in r["messages"]["agent1"] if m["role"] == "tool"]
    assert r["turns"] == 4 and sum("Not run" in m["content"] for m in tool_msgs) == 2  # 3 reads + the free submit
    assert r["agents"][0]["end"] == "submit"


class WritesLate:
    """Reads until the budget is gone, then writes and submits: the write still counts."""

    def __init__(self):
        self.n = 0

    async def complete(self, messages, tools):
        self.n += 1
        if self.n <= 3:
            return call("read_chunk", chunk_id="a-1"), {"prompt": 10, "completion": 5}
        if self.n == 4:
            return call("set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120500000",
                                             "chunk_id": "a-1"}]), {"prompt": 10, "completion": 5}
        return call("submit"), {"prompt": 10, "completion": 5}


def test_writes_after_budget_count(lib):
    import dataclasses

    r = asyncio.run(run_design(lib, TASKS[0], dataclasses.replace(DESIGNS["solo"], turns=3), WritesLate()))
    assert r["correct"] == 1 and r["agents"][0]["end"] == "submit"


def test_fold_keeps_board_results():
    msgs = [{"role": "system", "content": "s"}]
    for i in range(12):
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": f"out {i}", "_tool": "read_board" if i == 1 else "read_chunk"})
    n = fold(msgs, keep_last=2)
    assert n == 9 and msgs[2]["content"] == "out 1" and msgs[1]["content"] == FOLD_NOTE


def test_read_board_all(lib):
    from widesec.env import Episode

    ep = Episode(TASKS[0], lib, ["agent1", "agent2"])
    ep.call("agent1", "post", {"message": "I take AAA"})
    ep.call("agent2", "post", {"message": "I take BBB"})
    assert "I take AAA" in ep.call("agent2", "read_board", {}) and "I take BBB" not in ep.call("agent2", "read_board", {})
    assert ep.call("agent2", "read_board", {}) == "No new messages."
    both = ep.call("agent2", "read_board", {"all": True})
    assert "[0] agent1: I take AAA" in both and "[1] agent2: I take BBB" in both


class SpawnScripted:
    """agent1 spawns a copy for BBB, does AAA itself; the copy does BBB."""

    def __init__(self):
        self.pos = {}

    async def complete(self, messages, tools):
        import re as _re

        me = _re.search(r"You are (agent\d+)", messages[0]["content"]).group(1)
        plan = {
            "agent1": [call("spawn", brief="revenue of BBB", companies=["BBB"], calls=10),
                       call("read_chunk", chunk_id="a-1"),
                       call("set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120500000", "chunk_id": "a-1"}]),
                       call("submit")],
            "agent2": [call("read_chunk", chunk_id="b-1"),
                       call("set_cells", cells=[{"company": "BBB", "column": "revenue", "value": "56.3 million", "chunk_id": "b-1"}]),
                       call("submit")],
        }[me]
        i = self.pos.get(me, 0)
        self.pos[me] = i + 1
        assert any(t["function"]["name"] == "spawn" for t in tools)
        return (plan[i] if i < len(plan) else {"role": "assistant", "content": "done"}), {"prompt": 100, "completion": 20}


def test_spawn_swarm(lib):
    r = asyncio.run(run_design(lib, TASKS[0], DESIGNS["spawn"], SpawnScripted()))
    assert r["correct"] == 2 and len(r["agents"]) == 2 and all(a["end"] == "submit" for a in r["agents"])
    sp = r["spawn"]
    assert sp["spawns"] == 1 and sp["agents"] == 2 and sp["tree"][0]["companies"] == ["BBB"]
    assert "Your companies: BBB" in r["messages"]["agent2"][0]["content"]
