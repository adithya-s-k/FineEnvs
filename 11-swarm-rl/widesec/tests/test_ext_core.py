"""widesec.ext: the generic episode, the designs on an answer benchmark (BrowseComp-Plus with an in-memory BM25) and
the official BrowseComp-Plus helpers (decryption, judge parsing, calibration)."""

import asyncio
import base64
import hashlib
import json

from widesec.agents import DESIGNS
from widesec.ext.browsecomp_plus import CANARY, BrowseCompPlus, ListSearcher, calibration_error, decrypt, parse_judge
from widesec.ext.core import ExtEpisode, tool_schemas
from widesec.ext.prompts import BEST_PROMPT, setup, system_prompt
from widesec.ext.runner import run_ext_design

DOCS = {"d1": "The lighthouse keeper Anna Berg wrote the novel Salt Tides in 1994.",
        "d2": "Salt Tides won a regional prize. Its author was born in Bergen, a coastal city.",
        "d3": "An unrelated page about mountain trains."}
TASK = {"id": "bcp-1", "question": "Which novel was written in 1994 by a lighthouse keeper born in a coastal city?",
        "answer": "Salt Tides", "evidence": ["d1", "d2"], "gold": ["d1"]}


class FakeJudge:
    async def __call__(self, prompt):
        ok = "Salt Tides" in prompt.split("[response]:")[1].split("[correct_answer]")[0]
        return f"extracted_final_answer: x\ncorrect: {'yes' if ok else 'no'}\nconfidence: 80"


class Scripted:
    """A client that plays a fixed list of tool calls per agent (by the agent name in the system prompt)."""

    def __init__(self, plans):
        self.plans = plans
        self.pos = {}

    async def complete(self, messages, tools):
        sys = messages[0]["content"]
        me = next((n for n in sorted(self.plans, key=len, reverse=True) if f"You are {n}" in sys), "agent1")
        i = self.pos.get(me, 0)
        self.pos[me] = i + 1
        plan = self.plans[me]
        name, args = plan[min(i, len(plan) - 1)]
        return ({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{me}{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}]}, {"prompt": 100, "completion": 10})


def bench():
    b = BrowseCompPlus(searcher=ListSearcher(DOCS), tasks=[TASK])
    b._judge = FakeJudge()
    return b


def test_decrypt_roundtrip():
    key = hashlib.sha256(CANARY.encode()).digest()
    plain = "Salt Tides".encode()
    enc = base64.b64encode(bytes(a ^ b for a, b in zip(plain, key * 2))).decode()
    assert decrypt(enc) == "Salt Tides"


def test_parse_judge_and_calibration():
    assert parse_judge("**correct:** yes\n**confidence:** 85") == (True, 85)
    assert parse_judge("correct: no") == (False, None)
    assert calibration_error([90] * 50, [True] * 50) == 0.0  # fewer than 100: reported as 0
    assert abs(calibration_error([100] * 100, [False] * 100) - 1.0) < 1e-9


def test_solo_answers_and_is_judged():
    c = Scripted({"agent1": [("search", {"query": "lighthouse keeper novel 1994"}),
                             ("set_answer", {"answer": "Salt Tides", "explanation": "[d1]", "confidence": "80%"}),
                             ("submit", {})]})
    d, p = setup("solo")
    r = asyncio.run(run_ext_design(bench(), TASK, DESIGNS[d], c, prompt=p))
    assert r["score"] == 1.0 and r["m_recall"] == 0.5 and r["m_searches"] == 1 and r["turns"] == 3
    assert r["answer"]["answer"] == "Salt Tides" and not r["errored"]


def test_wrong_or_missing_answer_scores_zero():
    c = Scripted({"agent1": [("search", {"query": "train"}), ("submit", {})]})
    r = asyncio.run(run_ext_design(bench(), TASK, DESIGNS["solo"], c, prompt="tips2"))
    assert r["score"] == 0.0 and r["m_answered"] == 0.0


def test_talk3_board_and_shared_answer():
    plans = {"agent1": [("read_board", {}), ("post", {"message": "plan: agent1 clue 1"}), ("search", {"query": "Bergen"}),
                        ("set_answer", {"answer": "Salt Tides"}), ("submit", {})],
             "agent2": [("read_board", {}), ("search", {"query": "lighthouse"}), ("read_answer", {}), ("submit", {})],
             "agent3": [("submit", {})]}
    d, p = setup("talk3")
    assert (d, p) == ("team3", "protocol_tips2")
    r = asyncio.run(run_ext_design(bench(), TASK, DESIGNS[d], Scripted(plans), prompt=p))
    assert r["score"] == 1.0 and len(r["agents"]) == 3 and r["board"][0]["sender"] == "agent1"
    assert set(r["seen"]) >= {"d1", "d2"}


def test_spawn_hands_out_leads_and_calls():
    plans = {"agent1": [("spawn", {"brief": "check clue 2", "leads": ["clue 2: coastal city"], "calls": 10}),
                        ("search", {"query": "novel 1994"}), ("set_answer", {"answer": "Salt Tides"}), ("submit", {})],
             "agent2": [("search", {"query": "coastal city author"}), ("post", {"message": "Bergen fits"}), ("submit", {})]}
    d, p = setup("spawn")
    r = asyncio.run(run_ext_design(bench(), TASK, DESIGNS[d], Scripted(plans), prompt=p))
    assert r["spawn"]["agents"] == 2 and r["spawn"]["tree"][0]["calls"] == 10 and r["score"] == 1.0
    names = [a["name"] for a in r["agents"]]
    assert names == ["agent1", "agent2"]


def test_spawn_rejects_duplicate_and_overdraw():
    ep = ExtEpisode(TASK, bench().backend(), ["agent1"], spawn_pool=20)
    assert "[spawned:agent2]" in ep.spawn("agent1", "b", ["lead A"], 8)
    assert "already assigned" in ep.spawn("agent1", "b", ["Lead  a"], 5)
    assert "Not started: give between" in ep.spawn("agent1", "b", ["lead B"], 50)


def test_table_kind_cells_and_schemas():
    ep = ExtEpisode({"id": "t"}, bench().backend(), ["agent1", "agent2"], kind="table", columns=["name", "year"], unit="rows")
    out = ep.call("agent1", "set_cells", {"cells": [{"row": "Alpha", "column": "year", "value": "1999", "source": "u"}]})
    assert "Stored" in out and ep.table() == [{"_label": "Alpha", "year": "1999"}]
    assert "Unknown column" in ep.call("agent2", "set_cells", {"cells": [{"row": "Alpha", "column": "x", "value": "1"}]})
    assert ep.malformed == 1 and ep.used["agent1"] == 0  # writes are free
    names = [t["function"]["name"] for t in tool_schemas(ep.backend, "table", board=True, spawn=True, unit="rows")]
    assert names == ["search", "set_cells", "read_table", "post", "read_board", "spawn", "submit"]


def test_prompts_keep_design_parts():
    b = bench()
    sp = system_prompt(b, DESIGNS["team3"], "agent2", ["agent1", "agent2", "agent3"], BEST_PROMPT["talk3"])
    assert "How to work as a team" in sp and "clues" in sp and "set_answer" in sp and "28,000 tokens" in sp
    sp = system_prompt(b, DESIGNS["spawn"], "agent1", ["agent1"], BEST_PROMPT["spawn"])
    assert "When to spawn" in sp and "Your first steps" in sp and "120 research calls" in sp
    assert system_prompt(b, DESIGNS["solo120"], "agent1", ["agent1"], "tips2").startswith("You are a research agent")


def test_publish_encrypts_bcp_and_strips_text(tmp_path, monkeypatch):
    import widesec.ext.jobs.run as R
    from widesec.ext.browsecomp_plus import open_bundle

    monkeypatch.setattr(R, "PRIVATE", tmp_path / "private")
    run = tmp_path / "private" / "bcp-x"
    (run / "traj").mkdir(parents=True)
    row = {"task_id": "bcp-1", "model": "m", "setup": "solo", "seed": 0, "score": 1.0, "m_recall": 0.5,
           "answer": {"answer": "Salt Tides"}, "spawn": {"agents": 2, "tree": [{"brief": "secret"}]},
           "agents": [{"name": "agent1", "turns": 3, "end": "submit", "errors": []}], "usage": {"prompt": 1}}
    (run / "results.jsonl").write_text(json.dumps(row) + "\n")
    (run / "traj" / "t.json").write_text(json.dumps({"question": TASK["question"]}))
    out = tmp_path / "out"
    R.publish({"name": "bcp-x", "bench": "browsecomp_plus"}, out, final=True)
    pub = (out / "bcp-x" / "scores.jsonl").read_text()
    assert "Salt Tides" not in pub and "secret" not in pub and '"m_recall": 0.5' in pub
    enc = (out / "bcp-x" / "run.tar.gz.enc").read_bytes()
    assert b"lighthouse" not in enc
    open_bundle(str(out / "bcp-x" / "run.tar.gz.enc"), str(tmp_path / "back"))
    assert "lighthouse" in (tmp_path / "back" / "bcp-x" / "traj" / "t.json").read_text()


def test_plain_text_final_answer_is_scored():
    class TextEnd(Scripted):
        async def complete(self, messages, tools):
            if any(m["role"] == "tool" for m in messages):
                return ({"role": "assistant", "content": "Explanation: [d1]\nExact Answer: Salt Tides\nConfidence: 70%"},
                        {"prompt": 10, "completion": 5})
            return await super().complete(messages, tools)

    c = TextEnd({"agent1": [("search", {"query": "lighthouse keeper novel 1994"})]})
    r = asyncio.run(run_ext_design(bench(), TASK, DESIGNS["solo"], c, prompt="tips2"))
    assert r["score"] == 1.0 and r["m_answered"] == 1.0 and r["m_set_answer"] == 0.0


def test_all_trained_setups_have_prompts():
    from widesec.ext.prompts import BEST_PROMPT
    from widesec.ext.qampari import Qampari

    b, q = bench(), Qampari(tasks=[])
    for s in BEST_PROMPT:
        d, p = setup(s)
        names = [f"agent{i + 1}" for i in range(DESIGNS[d].n)]
        for bb in (b, q):
            for me in names:
                assert system_prompt(bb, DESIGNS[d], me, names, p)
    lead = system_prompt(b, DESIGNS["boss3"], "agent1", ["agent1", "agent2", "agent3"], "lead_tips2")
    assert "How to lead" in lead and "agent2, agent3" in lead
    assert "lead and will post" in system_prompt(q, DESIGNS["boss3"], "agent2", ["agent1", "agent2", "agent3"], "lead_tips2")
    assert setup("spawnsize") == ("spawn", "spawnsize_tips2") and setup("team2") == ("team2", "rule_tips2")
    plans = {"agent1": [("post", {"message": "assign: agent2: clues 1; agent3: clues 2"}), ("set_answer", {"answer": "Salt Tides"}), ("submit", {})],
             "agent2": [("read_board", {}), ("search", {"query": "lighthouse"}), ("submit", {})], "agent3": [("submit", {})]}
    r = asyncio.run(run_ext_design(b, TASK, DESIGNS["boss3"], Scripted(plans), prompt="lead_tips2"))
    assert r["score"] == 1.0 and len(r["agents"]) == 3
