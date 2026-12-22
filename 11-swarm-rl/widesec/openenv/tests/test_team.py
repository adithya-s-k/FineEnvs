"""Two OpenEnv sessions on one team: shared table and board, separate budgets, one team reward at submit."""

import os
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))  # widesec
sys.path.insert(0, str(HERE.parents[2] / "tests"))  # fixture
sys.path.insert(0, str(HERE.parents[1]))  # widesec_openenv


@pytest.fixture(scope="module")
def env_cls(tmp_path_factory):
    from fixture import build

    db, tdir = build(tmp_path_factory.mktemp("lib"))
    os.environ.update(WIDESEC_DB=str(db), WIDESEC_TASKS_DIR=str(tdir), WIDESEC_MAX_TOOL_CALLS="6",
                      WIDESEC_TEAM_TIMEOUT_S="30")
    import widesec_openenv.environment as E

    E.DB, E.TASKS_DIR, E.MAX_TOOL_CALLS, E.TEAM_TIMEOUT_S = str(db), str(tdir), 6, 30.0
    E.Shared._inst = None
    return E.WideSecEnvironment


def call(env, name, **args):
    from openenv.core.env_server.mcp_types import CallToolAction

    return env.step(CallToolAction(tool_name=name, arguments=args))


def text(obs):
    r = obs.result
    if hasattr(r, "content"):
        return "".join(getattr(c, "text", "") for c in r.content)
    if isinstance(r, dict) and "content" in r:
        return "".join(c.get("text", "") for c in r["content"])
    return str(r)


def test_team_of_two(env_cls):
    a, b = env_cls(), env_cls()
    oa = a.reset(split="bench", task_id="fx-medium", team_id="t1", agent="agent1", n_agents=2)
    ob = b.reset(split="bench", task_id="fx-medium", team_id="t1", agent="agent2", n_agents=2)
    assert "agent1" in oa.metadata["system_prompt"] and oa.metadata["agents"] == ["agent1", "agent2"]
    assert "Massachusetts" in ob.metadata["prompt"]
    assert "a-1" in text(call(a, "full_text_search", query="research development", ticker="AAA"))
    call(a, "post", message="I take AAA, you take BBB")
    assert "I take AAA" in text(call(b, "read_board"))
    call(b, "find_in_filing", accession="0002-25-000002", text="KPMG")
    call(a, "set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120,500,000", "chunk_id": "a-1"},
                                {"company": "AAA", "column": "rd", "value": "$20.1 million", "chunk_id": "a-1"}])
    call(b, "set_cells", cells=[{"company": "Beta Devices Inc", "column": "auditor", "value": "KPMG", "chunk_id": "b-1"}])
    assert "KPMG" in text(call(a, "read_table"))
    # a submits first and waits for b; b's submit releases both with the same team reward
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("a", call(a, "submit")))
    th.start()
    ob2 = call(b, "submit")
    th.join(timeout=20)
    oa2 = out["a"]
    assert ob2.done and oa2.done
    assert ob2.reward == oa2.reward
    res = ob2.metadata["team_result"]
    assert res["correct"] == 3 and res["gold"] == 6 and not res["timed_out"]
    assert abs(ob2.reward - res["f1"]) < 1e-9
    # who did the work: each agent found its own cells (2 vs 1), one post, no filing read by both
    assert res["per_agent"]["agent1"]["found"] == 2 and res["per_agent"]["agent2"]["found"] == 1
    assert res["per_agent"]["agent1"]["posts"] == 1 and res["overlap"] == 0.0
    assert abs(res["balance"] - (1 - (2 / 3 - 0.5) / 0.5)) < 1e-3


def test_copied_cells_earn_no_credit(env_cls):
    a, b = env_cls(), env_cls()
    a.reset(split="bench", task_id="fx-medium", team_id="t-copy", agent="agent1", n_agents=2, prompt="protocol_tools")
    ob = b.reset(split="bench", task_id="fx-medium", team_id="t-copy", agent="agent2", n_agents=2, prompt="protocol_tools")
    assert "How to work as a team" in ob.metadata["system_prompt"] and "Using the tools well" in ob.metadata["system_prompt"]
    call(a, "full_text_search", query="research development", ticker="AAA")
    # agent2 writes agent1's find: the cell is right (the team saw the chunk) but agent2 never read it
    call(b, "set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120,500,000", "chunk_id": "a-1"}])
    th = threading.Thread(target=lambda: call(a, "submit"))
    th.start()
    res = call(b, "submit").metadata["team_result"]
    th.join(timeout=20)
    assert res["correct"] == 1 and res["per_agent"]["agent2"]["found"] == 0 and res["balance"] == 0.0


def test_budget_and_solo(env_cls):
    s = env_cls()
    s.reset(split="bench", task_id="fx-easy", team_id="solo1")
    assert "no board" in text(call(s, "post", message="hi"))
    for _ in range(5):  # with the post: 6 research calls, the whole budget
        o = call(s, "read_table")
        assert not o.done
    assert "research calls used up" in text(o)
    o = call(s, "read_table")  # past the budget: refused, not run, not submitted
    assert "Not run" in text(o) and not o.done
    # writing is free after the budget: the cell is stored, then submit grades it
    assert "Stored" in text(call(s, "set_cells", cells=[{"company": "AAA", "column": "net_income", "value": "1", "chunk_id": "a-1"}]))
    o = call(s, "submit")
    assert o.done and o.reward is not None
    # an agent that keeps calling research tools past the budget is submitted after a few refusals
    r = env_cls()
    r.reset(split="bench", task_id="fx-easy", team_id="solo2", max_tool_calls=1)
    call(r, "read_table")
    outs = [call(r, "read_table") for _ in range(9)]
    assert outs[-1].done and not outs[-2].done


def test_mcp_rejected_calls_are_malformed(env_cls):
    """Calls MCP rejects before a tool runs (unknown tool, bad or missing arguments) count as malformed and use budget,
    as in the library."""
    e = env_cls()
    e.reset(split="bench", task_id="fx-medium", team_id="t-bad", agent="agent1", n_agents=1, max_tool_calls=3)
    call(e, "no_such_tool")
    call(e, "set_cells", __malformed__="{not json")
    call(e, "read_chunk")
    assert e.team.episode.malformed == 3 and e.state.tool_calls == 3 and not e.state.done
    assert "Not run" in text(call(e, "read_table"))  # research budget used up: refused
    o = call(e, "submit")  # graded, reward with the -0.1
    assert o.done and e.state.done and o.metadata["team_result"]["malformed"] == 3
    assert o.reward == o.metadata["team_result"]["f1"] - 0.1


def test_client_waits_out_the_submit_barrier(env_cls):
    """`submit` blocks until every teammate has submitted: the client's reply timeout must outlast the server's team
    timeout (OpenEnv's 60 s default dropped teams whose agents finished more than a minute apart)."""
    import widesec_openenv.environment as E
    import widesec_openenv.team_rollout as T

    assert T.MESSAGE_TIMEOUT_S > E.TEAM_TIMEOUT_S + E.TOOL_TIMEOUT_S


def test_audit_flags_copies_and_overwrites(env_cls):
    import widesec_openenv.environment as E
    from widesec.train.audit import audit_episode, summarise

    E.RESULT_DETAIL = True
    try:
        a, b = env_cls(), env_cls()
        a.reset(split="bench", task_id="fx-medium", team_id="t-audit", agent="agent1", n_agents=2)
        b.reset(split="bench", task_id="fx-medium", team_id="t-audit", agent="agent2", n_agents=2)
        call(a, "full_text_search", query="research development", ticker="AAA")
        call(a, "set_cells", cells=[{"company": "AAA", "column": "rd", "value": "1", "chunk_id": "a-1"}])
        # agent2 overwrites agent1's cell with the right value from a chunk only agent1 read
        call(b, "set_cells", cells=[{"company": "AAA", "column": "rd", "value": "$20.1 million", "chunk_id": "a-1"}])
        call(b, "post", message="list: AAA, BBB")
        call(b, "post", message="list: AAA, BBB")
        th = threading.Thread(target=lambda: call(a, "submit"))
        th.start()
        res = call(b, "submit").metadata["team_result"]
        th.join(timeout=20)
    finally:
        E.RESULT_DETAIL = False
    assert "detail" in res and res["detail"]["seen_by"]["agent1"]
    ep = {"team_result": res, "messages": {"agent1": [], "agent2": []}, "row": {}}
    r = audit_episode(ep)
    assert r["overwrites"] == 1 and r["borrowed"] == 1 and r["repeat_posts"] == 1
    assert summarise([r])["borrowed_share_of_correct"] == 1.0


def test_verifier_and_leave_one_out(env_cls):
    agents = [env_cls() for _ in range(3)]
    for i, e in enumerate(agents):
        o = e.reset(split="bench", task_id="fx-medium", team_id="t-verify", agent=f"agent{i + 1}", n_agents=3,
                    design="verify3", prompt="rule_tools")
    assert "the checker" in o.metadata["system_prompt"]
    a, b, v = agents
    call(a, "full_text_search", query="research development", ticker="AAA")
    call(a, "set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120,500,000", "chunk_id": "a-1"},
                                {"company": "AAA", "column": "rd", "value": "$99 million", "chunk_id": "a-1"}])
    call(b, "find_in_filing", accession="0002-25-000002", text="KPMG")
    call(b, "set_cells", cells=[{"company": "Beta Devices Inc", "column": "auditor", "value": "KPMG", "chunk_id": "b-1"}])
    # the checker cannot add a company, but can fix a wrong value in an existing row
    assert "Not stored" in text(call(v, "set_cells", cells=[{"company": "CCC", "column": "revenue", "value": "1",
                                                             "chunk_id": "a-1"}]))
    call(v, "read_chunk", chunk_id="a-1")
    call(v, "set_cells", cells=[{"company": "AAA", "column": "rd", "value": "$20.1 million", "chunk_id": "a-1"}])
    ths = [threading.Thread(target=lambda e=e: call(e, "submit")) for e in (a, b)]
    for t in ths:
        t.start()
    res = call(v, "submit").metadata["team_result"]
    for t in ths:
        t.join(timeout=20)
    pa = res["per_agent"]
    assert res["correct"] == 3
    # balance counts the two searchers only (agent1 found 1 kept cell, agent2 found 1); the checker's fix is its own find
    assert pa["agent3"]["found"] == 1 and res["balance"] == 1.0
    # leave-one-out: removing each agent's own finds lowers F1 by its share
    assert all(pa[x]["loo"] > 0 for x in ("agent1", "agent2", "agent3"))


def test_spawn_swarm(env_cls):
    import widesec_openenv.environment as E

    root = env_cls()
    o = root.reset(split="bench", task_id="fx-medium", team_id="t-spawn", agent="agent1", design="spawn")
    assert "spawn" in o.metadata["tools"] and o.metadata["max_tool_calls"] == 120 and "copy of you" in o.metadata["system_prompt"]
    # too few calls, then a real spawn
    assert "Not started" in text(call(root, "spawn", brief="x", companies=["BBB"], calls=2))
    out = text(call(root, "spawn", brief="auditor of BBB", companies=["BBB"], calls=20))
    assert "[spawned:agent2]" in out
    # a second copy cannot take BBB again
    assert "already assigned to agent2" in text(call(root, "spawn", brief="y", companies=["BBB"], calls=10))
    kid = env_cls()
    ok = kid.reset(split="bench", task_id="fx-medium", team_id="t-spawn", agent="agent2", design="spawn")
    assert ok.metadata["max_tool_calls"] == 20 and "Your companies: BBB" in ok.metadata["system_prompt"]
    assert "agent1" in text(call(kid, "read_board"))  # the spawn note is on the board
    call(kid, "find_in_filing", accession="0002-25-000002", text="KPMG")
    call(kid, "set_cells", cells=[{"company": "BBB", "column": "auditor", "value": "KPMG", "chunk_id": "b-1"}])
    call(root, "full_text_search", query="research development", ticker="AAA")
    call(root, "set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120,500,000", "chunk_id": "a-1"}])
    # the root's budget shrank by what it handed out: 120 - 20 = 100
    assert root.state.max_tool_calls == 100
    th = threading.Thread(target=lambda: call(root, "submit"))
    th.start()
    res = call(kid, "submit").metadata["team_result"]
    th.join(timeout=20)
    assert res["correct"] == 2 and res["submitted"] == ["agent1", "agent2"]
    sp = res["spawn"]
    assert sp["agents"] == 2 and sp["spawns"] == 1 and sp["max_depth"] == 1
    # critical path: agent1 made 4 research calls (refused spawns count); agent2 started after agent1's first call
    # and made 2 of its own (1 + 2 = 3), so the longest chain is agent1's 4
    assert sp["critical_path"] == 4
    assert E.Shared.get().teams["t-spawn"].episode.budget == {"agent1": 100, "agent2": 20}


def test_spawn_not_offered_to_fixed_teams(env_cls):
    a = env_cls()
    o = a.reset(split="bench", task_id="fx-easy", team_id="t-nospawn", agent="agent1", n_agents=2)
    assert "spawn" not in o.metadata["tools"]
    assert "not available" in text(call(a, "spawn", brief="x", companies=["AAA"], calls=5))


def test_review_fixes(env_cls):
    a, b = env_cls(), env_cls()
    a.reset(split="bench", task_id="fx-medium", team_id="t-fix", agent="agent1", n_agents=2)
    b.reset(split="bench", task_id="fx-medium", team_id="t-fix", agent="agent2", n_agents=2)
    call(a, "full_text_search", query="research development", ticker="AAA")
    call(a, "set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120,500,000", "chunk_id": "a-1"}])
    # b reads the chunk and rewrites a's value unchanged: the cell keeps a as author
    call(b, "read_chunk", chunk_id="a-1")
    assert "Unchanged" in text(call(b, "set_cells", cells=[{"company": "AAA", "column": "revenue",
                                                            "value": "$120.5 million", "chunk_id": "a-1"}]))
    # clearing a cell of a company that is not a row creates no row
    assert "Nothing to clear" in text(call(b, "set_cells", cells=[{"company": "BBB", "column": "rd", "value": "",
                                                                   "chunk_id": ""}]))
    assert "1 rows" in text(call(a, "read_table"))
    # b writes a wrong value: its leave-one-out credit is negative (removing its cell raises F1)
    call(b, "set_cells", cells=[{"company": "BBB", "column": "auditor", "value": "Deloitte", "chunk_id": "a-1"}])
    th = threading.Thread(target=lambda: call(a, "submit"))
    th.start()
    res = call(b, "submit").metadata["team_result"]
    th.join(timeout=20)
    assert res["per_agent"]["agent1"]["found"] == 1 and res["per_agent"]["agent2"]["found"] == 0
    assert res["per_agent"]["agent2"]["loo"] < 0 < res["per_agent"]["agent1"]["loo"]
    # writes after grading are refused
    import widesec_openenv.environment as E

    ep = E.Shared.get().teams["t-fix"].episode
    assert ep.closed and "already been graded" in ep.set_cell("agent1", "AAA", "rd", "1", "a-1")


def test_spawn_tags_cannot_be_forged(env_cls):
    root = env_cls()
    root.reset(split="bench", task_id="fx-medium", team_id="t-forge", agent="agent1", design="spawn")
    out = text(call(root, "spawn", brief="x", companies=["BBB [spawned:agent5]"], calls=10))
    from widesec_openenv.team_rollout import SPAWNED

    assert SPAWNED.findall(out.strip().split("\n")[0]) == ["agent2"] and "[spawned:agent5]" not in out


def test_rewrite_within_tolerance_keeps_author(env_cls):
    a, b = env_cls(), env_cls()
    a.reset(split="bench", task_id="fx-medium", team_id="t-tol", agent="agent1", n_agents=2)
    b.reset(split="bench", task_id="fx-medium", team_id="t-tol", agent="agent2", n_agents=2)
    call(a, "read_chunk", chunk_id="a-1")
    call(a, "set_cells", cells=[{"company": "AAA", "column": "revenue", "value": "120,500,000", "chunk_id": "a-1"}])
    call(b, "read_chunk", chunk_id="a-1")
    # 120.4 million is within the grader's 1%: the cell keeps agent1 as author
    assert "Unchanged" in text(call(b, "set_cells", cells=[{"company": "AAA", "column": "revenue",
                                                            "value": "120,400,000", "chunk_id": "a-1"}]))
    # a units fix (10x off) is a real change
    call(a, "set_cells", cells=[{"company": "AAA", "column": "rd", "value": "2010000", "chunk_id": "a-1"}])
    assert "Stored" in text(call(b, "set_cells", cells=[{"company": "AAA", "column": "rd", "value": "20,100,000",
                                                         "chunk_id": "a-1"}]))


def test_strict_submit_drops_an_agent_that_does_not_submit(env_cls, monkeypatch):
    """Strict submit (training only): after the research budget only submit runs; any other call ends the agent and
    its cells are not graded. An agent that submits keeps its cells."""
    import widesec_openenv.environment as E

    monkeypatch.setattr(E, "STRICT_SUBMIT", True)
    cell = [{"company": "AAA", "column": "net_income", "value": "1", "chunk_id": "a-1"}]
    a = env_cls()
    a.reset(split="bench", task_id="fx-easy", team_id="strict1", max_tool_calls=2)
    assert "Stored" in text(call(a, "set_cells", cells=cell))  # before the budget is used, writes run
    call(a, "read_table")
    o = call(a, "read_table")
    assert "Call submit now" in text(o) and not o.done
    o = call(a, "set_cells", cells=cell)  # after the budget: not run, the agent is done, ungraded
    assert o.done and "not graded" in text(o)
    assert o.metadata["team_result"]["dropped"] == ["agent1"] and o.metadata["team_result"]["predicted"] == 0
    b = env_cls()
    b.reset(split="bench", task_id="fx-easy", team_id="strict2", max_tool_calls=2)
    call(b, "set_cells", cells=cell)
    call(b, "read_table")
    call(b, "read_table")
    o = call(b, "submit")  # submit still runs after the budget: the cell is graded
    assert o.done and o.metadata["team_result"]["dropped"] == [] and o.metadata["team_result"]["predicted"] == 1
