"""Spawn discovery stat: finding the request's company list counts, padding the list with wrong companies does not."""

from widesec.env import Episode


def alloc(handed, cells):
    ep = Episode.__new__(Episode)
    ep.task = {"rows": [{"cik": c} for c in range(1, 9)]}
    ep.spawns = [{"child": "agent2", "keys": handed, "calls": 10, "parent_used": 3}] if handed else []
    ep.agents, ep.used = ["agent1", "agent2"], {"agent1": 5}
    return ep.allocation(cells)


def test_discovery_rewards_the_right_list_and_punishes_padding():
    ok = lambda c: {"row": f"r{c}", "cik": c, "ok": True, "agent": "agent1"}  # noqa: E731
    bad = lambda r: {"row": r, "ok": False, "agent": "agent1", "reason": "not_a_gold_row"}  # noqa: E731
    assert alloc([1, 2, 3, 4], [ok(5), ok(6)])["discovery_f"] == 0.8571
    assert alloc(list(range(1, 9)), [])["discovery_f"] == 1.0
    assert alloc(list(range(1, 9)) + list(range(100, 124)), [])["discovery_f"] == 0.4  # padding costs precision
    assert alloc([1, 2], [bad("X"), bad("Y")])["discovery_precision"] == 0.5
    assert alloc([], [])["discovery_f"] == 0.0
