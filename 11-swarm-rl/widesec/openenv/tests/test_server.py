"""A real server over WebSockets: two scripted agents run a team episode through team_rollout.run_team."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(HERE.parents[1]))


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    from fixture import build

    db, tdir = build(tmp_path_factory.mktemp("lib"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "WIDESEC_DB": str(db), "WIDESEC_TASKS_DIR": str(tdir), "WIDESEC_TEAM_TIMEOUT_S": "60", "WIDESEC_THREADS": "4",
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(HERE.parents[1])])}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "widesec_openenv.server:app", "--host", "127.0.0.1",
                          "--port", str(port), "--log-level", "warning"], env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(300):
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        p.kill()
        raise RuntimeError("server did not start")
    yield url
    p.terminate()
    p.wait(timeout=20)


SCRIPT = {
    "agent1": [("read_chunk", {"chunk_id": "a-1"}), ("read_chunk", {"chunk_id": "a-0"}),
               ("post", {"message": "I did AAA"}),
               ("set_cells", {"cells": [{"company": "AAA", "column": "revenue", "value": "120500000", "chunk_id": "a-1"},
                                        {"company": "AAA", "column": "rd", "value": "20100000", "chunk_id": "a-1"},
                                        {"company": "AAA", "column": "auditor", "value": "Ernst & Young", "chunk_id": "a-0"}]}),
               ("submit", {})],
    "agent2": [("read_board", {}), ("read_chunk", {"chunk_id": "b-1"}),
               ("set_cells", {"cells": [{"company": "BBB", "column": "revenue", "value": "$56.3 million", "chunk_id": "b-1"},
                                        {"company": "BBB", "column": "rd", "value": "$9.8 million", "chunk_id": "b-1"},
                                        {"company": "BBB", "column": "auditor", "value": "KPMG LLP", "chunk_id": "b-1"}]}),
               ("submit", {})],
}


def test_team_rollout(server):
    import json

    from widesec_openenv.team_rollout import run_team

    pos = {"agent1": 0, "agent2": 0}

    async def chat(agent, messages, tools):
        assert {t["function"]["name"] for t in tools} >= {"set_cells", "post", "submit"}
        name, args = SCRIPT[agent][pos[agent]]
        pos[agent] += 1
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"{agent}-{pos[agent]}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

    res = asyncio.run(run_team(server, split="bench", task_id="fx-medium", n_agents=2, chat=chat))
    assert res["consistent"] and res["reward"] == pytest.approx(1.0)
    assert res["team_result"]["correct"] == 6
    board = [m for m in res["agents"][1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "I did AAA" in board or "No new messages" in board


def test_spawn_swarm_rollout(server):
    """run_team with the spawn design starts agent1 only (even when asked for 8 agents), then the copy it spawns."""
    import json

    from widesec_openenv.team_rollout import run_team

    script = {
        "agent1": [("spawn", {"brief": "BBB revenue and R&D", "companies": ["BBB"], "calls": 10}),
                   ("read_chunk", {"chunk_id": "a-1"}),
                   ("set_cells", {"cells": [{"company": "AAA", "column": "revenue", "value": "120500000", "chunk_id": "a-1"}]}),
                   ("submit", {})],
        "agent2": [("read_chunk", {"chunk_id": "b-1"}),
                   ("set_cells", {"cells": [{"company": "BBB", "column": "revenue", "value": "$56.3 million", "chunk_id": "b-1"}]}),
                   ("submit", {})],
    }
    pos = {}

    async def chat(agent, messages, tools):
        assert "spawn" in {t["function"]["name"] for t in tools}
        i = pos.get(agent, 0)
        pos[agent] = i + 1
        name, args = script[agent][i]
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"{agent}-{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

    res = asyncio.run(run_team(server, split="bench", task_id="fx-medium", n_agents=8, chat=chat, design="spawn"))
    assert [r["agent"] for r in res["agents"]] == ["agent1", "agent2"] and res["consistent"]
    tr = res["team_result"]
    assert tr["correct"] == 2 and tr["spawn"]["spawns"] == 1


def test_barrier_does_not_starve_tool_calls(server):
    """Eight teams whose first agent submits at once while its teammate keeps working, on a 4-thread server: the
    waiting submits must not hold the worker threads (they did, and every team stalled until the deadline)."""
    import json

    from widesec_openenv.team_rollout import run_team

    async def run_one(i):
        pos = {}

        async def chat(agent, messages, tools):
            k = pos.get(agent, 0)
            pos[agent] = k + 1
            if agent == "agent1" or k >= 3:
                name, args = "submit", {}
            else:  # integer industry code and an empty boolean: coerced, not malformed
                name, args = ("company_search", {"industry_code": 38}) if k == 0 else ("read_board", {"all": ""})
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"{agent}-{k}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

        return await run_team(server, split="bench", task_id="fx-medium", n_agents=2, chat=chat)

    async def main():
        return await asyncio.wait_for(asyncio.gather(*(run_one(i) for i in range(8))), timeout=40)

    t0 = time.time()
    res = asyncio.run(main())
    assert time.time() - t0 < 40 and all(r["consistent"] for r in res)
    assert all(r["team_result"]["malformed"] == 0 for r in res)
