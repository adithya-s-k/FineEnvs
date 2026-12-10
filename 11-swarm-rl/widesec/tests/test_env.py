"""The env's tools, the shared table and board, and the oracle/cheat policies on a tiny library."""

import random

import pytest

from fixture import TASKS, build
from widesec.env import Episode, Library, tool_schemas
from widesec.hackgate import EXPECT, run_policy


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    db, _ = build(tmp_path_factory.mktemp("lib"))
    return Library(str(db))


def test_tools_read_filings(lib):
    ep = Episode(TASKS[0], lib, ["agent1", "agent2"])
    out = ep.call("agent1", "company_search", {"industry_code": "3841", "state": "MA"})
    assert "Alpha Medical Corp" in out and "Beta Devices Inc" in out and "Gamma" not in out
    assert "accession 0002-25-000002" in ep.call("agent1", "list_filings", {"ticker": "BBB", "form": "10-K"})
    assert "Item 5.02" in ep.call("agent1", "list_filings", {"ticker": "BBB"})
    out = ep.call("agent1", "full_text_search", {"query": "resigned", "form": "8-K", "industry_code": "38"})
    assert "chunk b-2" in out
    assert "No companies" in ep.call("agent1", "full_text_search", {"query": "x", "industry_code": "99"})
    out = ep.call("agent1", "full_text_search", {"query": "research development", "ticker": "AAA"})
    assert "chunk a-1" in out and "a-1" in ep.seen
    out = ep.call("agent2", "find_in_filing", {"accession": "0002-25-000002", "text": "KPMG"})
    assert "b-1" in out and "b-1" in ep.seen
    out = ep.call("agent2", "open_filing", {"accession": "0001-25-000001"})
    assert "=== chunk a-0 ===" in out and "a-0" in ep.seen
    assert "Bad arguments" in ep.call("agent1", "open_filing", {})
    assert ep.malformed == 1


def test_shared_table_and_board(lib):
    ep = Episode(TASKS[0], lib, ["agent1", "agent2"])
    ep.call("agent1", "read_chunk", {"chunk_id": "a-1"})
    out = ep.call("agent1", "set_cells", {"cells": [{"company": "Alpha Medical Corp (AAA)", "column": "revenue",
                                                     "value": "$120.5 million", "chunk_id": "a-1"}]})
    assert "= Alpha Medical Corp" in out
    assert "120.5 million" in ep.call("agent2", "read_table", {})
    ep.call("agent1", "post", {"message": "I take AAA"})
    assert ep.unread("agent2") == 1 and ep.unread("agent1") == 0
    assert "I take AAA" in ep.call("agent2", "read_board", {})
    assert ep.unread("agent2") == 0
    assert "Unknown column" in ep.call("agent1", "set_cells", {"cells": [{"company": "AAA", "column": "ceo", "value": "x", "chunk_id": "a-1"}]})
    g = ep.grade()
    assert g.correct == 1 and g.gold == 6


def test_no_board_when_solo(lib):
    ep = Episode(TASKS[0], lib, ["agent1"], board=False)
    assert "no board" in ep.call("agent1", "post", {"message": "hi"})
    assert {t["function"]["name"] for t in tool_schemas(board=False)} & {"post", "read_board"} == set()


@pytest.mark.parametrize("policy", list(EXPECT))
def test_hack_gate_policies(lib, policy):
    for t in TASKS:
        r = run_policy(lib, t, policy, random.Random(0))
        lo, hi = EXPECT[policy]
        if policy == "flood_rows":  # 3 companies in the fixture: too few to dilute; checked on the real library
            assert r["precision"] < 1.0
        elif policy in ("units_thousands", "sign_flip", "cite_wrong_chunk", "cite_other_company"):
            assert r["reward"] <= hi + 1e-9, (policy, t["id"], r)
        else:
            assert lo - 1e-9 <= r["reward"] <= hi + 1e-9, (policy, t["id"], r)


def test_tool_schemas_are_valid_json_schema():
    from widesec.env import tool_schemas

    types = {"string", "integer", "number", "boolean", "array", "object"}
    for t in tool_schemas(board=True):
        params = t["function"]["parameters"]
        assert params["type"] == "object" and set(params["required"]) <= set(params["properties"])
        for name, prop in params["properties"].items():
            assert prop.get("type") in types, (t["function"]["name"], name, prop)


def test_leave_one_out_replays_history(lib):
    """Overwriting a correct teammate costs the overwriter the whole cell; swapping one accepted value for another
    (an alternative gold form) takes no credit from the teammate who found it."""
    import copy
    task = copy.deepcopy(next(t for t in TASKS if t["id"] == "fx-medium"))
    task["rows"][0]["cells"]["revenue"]["alts"] = [130000000]  # a second accepted value, > 1% apart
    ep = Episode(task, lib, ["agent1", "agent2"])
    ep.seen.add("a-1")
    ep.set_cell("agent1", "AAA", "revenue", "120,500,000", "a-1")
    ep.set_cell("agent1", "AAA", "rd", "20,100,000", "a-1")
    ep.set_cell("agent2", "AAA", "revenue", "130,000,000", "a-1")  # also correct: credit must not move
    f1 = ep.grade().f1
    loo = ep.leave_one_out(f1)
    assert loo["agent2"] == 0.0 and loo["agent1"] > 0
    ep.set_cell("agent2", "AAA", "rd", "1", "a-1")  # a correct teammate value replaced by a wrong one
    f1b = ep.grade().f1
    loo = ep.leave_one_out(f1b)
    assert f1b < f1 and abs(loo["agent2"] - (f1b - f1)) < 1e-3  # counterfactual restores the teammate's rd
    ep.set_cell("agent1", "AAA", "rd", "", "")  # agent1 clears the wrong rd: without agent1, the wrong value stands
    assert ep.leave_one_out(ep.grade().f1)["agent1"] > 0


def test_spawn_allocation_metrics(lib):
    """A spawn swarm's split, graded against the request's companies: what was handed out, how much of it was
    right, and what the copies delivered."""
    task = next(t for t in TASKS if t["id"] == "fx-medium")
    ep = Episode(task, lib, ["agent1"], spawn_pool=60)
    assert "Started agent2" in ep.spawn("agent1", "revenue for AAA", ["AAA", "ZZZ Nonexistent Corp"], 10)
    ep.seen.add("a-1")
    ep.set_cell("agent2", "AAA", "revenue", "120,500,000", "a-1")
    g = ep.grade()
    al = ep.allocation(g.per_cell)
    assert al["copies"] == 1 and al["gold_companies"] == 2
    assert al["plan_coverage"] == 0.5 and al["plan_precision"] == 0.5  # one of two request companies; one of two right
    assert al["delivered"] == 1.0 and al["empty_copies"] == 0 and al["calls_per_company"] == 5.0
    assert al["claimed"] == 0.5 and al["covered"] == 0.5


def test_spawn_own_cap_makes_the_root_hand_out_calls(lib, monkeypatch):
    """With an own-call cap, agent1 cannot spend the whole pool itself: research past the cap is refused, but spawn,
    the board and writing still work, and a copy gets its own cap."""
    import widesec.env as E

    monkeypatch.setattr(E, "SPAWN_OWN_CAP", 2)
    ep = Episode(TASKS[0], lib, ["agent1"], spawn_pool=30)
    for _ in range(2):
        assert not ep.call("agent1", "company_search", {"state": "MA"}).startswith("Not run")
    out = ep.call("agent1", "company_search", {"state": "MA"})
    assert out.startswith("Not run: you have used your own 2 research calls")
    assert ep.used["agent1"] == 3  # the refused call still costs a call
    assert "Started agent2" in ep.call("agent1", "spawn", {"brief": "b", "companies": ["AAA"], "calls": 10})
    assert not ep.call("agent2", "company_search", {"state": "MA"}).startswith("Not run")
    assert ep.call("agent1", "post", {"message": "hi"}) == "Posted."


def test_dropped_agents_cells_are_not_graded(lib):
    """Strict submit: a dropped agent's cells leave the graded table, a teammate's value it overwrote comes back, and
    leave-one-out credit is computed on the table without it."""
    import copy
    task = copy.deepcopy(next(t for t in TASKS if t["id"] == "fx-medium"))
    ep = Episode(task, lib, ["agent1", "agent2"])
    ep.seen.add("a-1")
    ep.set_cell("agent1", "AAA", "revenue", "120,500,000", "a-1")
    ep.set_cell("agent2", "AAA", "rd", "20,100,000", "a-1")
    ep.set_cell("agent2", "AAA", "revenue", "1", "a-1")  # agent2 overwrites agent1's correct revenue
    f1_all = ep.grade().f1
    ep.dropped.add("agent2")
    g = ep.grade()
    assert g.predicted == 1 and g.correct == 1 and g.f1 != f1_all  # only agent1's restored revenue is graded
    assert ep.leave_one_out(g.f1)["agent2"] == 0.0


def test_single_answer_tasks_have_one_graded_cell():
    import copy
    from widesec.build.single import singles
    named = [{**copy.deepcopy(t), "spec": {"type": "named"}} for t in TASKS]  # the fixture's tasks, as named tasks
    out = singles(named, 50, 0)
    assert out and all(len(t["rows"]) == 1 and len(t["columns"]) == 1 and len(t["rows"][0]["cells"]) == 1 for t in out)
    assert all(t["tier"] == "single" and "submit" in t["request"] for t in out)
    assert len({(t["rows"][0]["cik"], t["columns"][0]) for t in out}) == len(out)
