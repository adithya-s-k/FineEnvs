"""Token-level agents (Qwen3.5 chat template, scripted sampler) on a real server: contexts only grow, masks mark
exactly the sampled tokens, and both agents get the team reward."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "s3"))  # the s3 harness (Chat)
from test_server import server  # noqa: E402,F401

transformers = pytest.importorskip("transformers")

SCRIPT = {
    "agent1": ['<tool_call>\n<function=read_chunk>\n<parameter=chunk_id>\na-1\n</parameter>\n</function>\n</tool_call>',
               '<tool_call>\n<function=read_chunk>\n<parameter=chunk_id>\na-0\n</parameter>\n</function>\n</tool_call>',
               '<tool_call>\n<function=set_cells>\n<parameter=cells>\n' + json.dumps([
                   {"company": "AAA", "column": "revenue", "value": "120500000", "chunk_id": "a-1"},
                   {"company": "AAA", "column": "rd", "value": "20100000", "chunk_id": "a-1"},
                   {"company": "AAA", "column": "auditor", "value": "Ernst & Young LLP", "chunk_id": "a-0"}]) +
               '\n</parameter>\n</function>\n</tool_call>',
               '<tool_call>\n<function=submit>\n</function>\n</tool_call>'],
    "agent2": ['I will check the board first.\n<tool_call>\n<function=read_board>\n</function>\n</tool_call>',
               '<tool_call>\n<function=read_chunk>\n<parameter=chunk_id>\nb-1\n</parameter>\n</function>\n</tool_call>',
               '<tool_call>\n<function=set_cells>\n<parameter=cells>\n' + json.dumps([
                   {"company": "BBB", "column": "revenue", "value": "$56.3 million", "chunk_id": "b-1"},
                   {"company": "BBB", "column": "rd", "value": "$9.8 million", "chunk_id": "b-1"},
                   {"company": "BBB", "column": "auditor", "value": "KPMG LLP", "chunk_id": "b-1"}]) +
               '\n</parameter>\n</function>\n</tool_call>',
               '<tool_call>\n<function=submit>\n</function>\n</tool_call>'],
}


class ScriptSampler:
    def __init__(self, tok, agent):
        self.tok, self.agent, self.i = tok, agent, 0

    async def generate(self, prompt_ids, max_tokens):
        text = SCRIPT[self.agent][self.i] + "<|im_end|>"
        self.i += 1
        ids = self.tok.encode(text, add_special_tokens=False)
        return ids, [-0.5] * len(ids), "stop"


def test_token_team(server):
    from harness import Chat

    from widesec.env import tool_schemas
    from widesec.train.token_chat import TokenAgent
    from widesec_openenv.team_rollout import run_team

    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    chat = Chat(tok, tools=tool_schemas(board=True), enable_thinking=False)
    agents = {a: TokenAgent(chat, ScriptSampler(tok, a)) for a in ("agent1", "agent2")}

    async def policy(agent, messages, tools):
        return await agents[agent](agent, messages, tools)

    res = asyncio.run(run_team(server, split="bench", task_id="fx-medium", n_agents=2, chat=policy))
    assert res["consistent"] and res["reward"] == pytest.approx(1.0)
    for a, ag in agents.items():
        assert len(ag.tokens) == len(ag.mask) == len(ag.logprobs)
        sampled = [t for t, m in zip(ag.tokens, ag.mask) if m]
        want = sum((tok.encode(s + "<|im_end|>", add_special_tokens=False) for s in SCRIPT[a]), [])
        assert sampled == want  # exactly the sampled tokens are trainable
        text = tok.decode(ag.tokens)
        assert text.count("<tool_response>") >= 3  # tool results were appended as template text
