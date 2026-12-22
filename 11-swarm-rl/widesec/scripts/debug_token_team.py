"""Play one team episode with token-level agents against a running vLLM (/v1/completions on token ids) and a running
Wide SEC OpenEnv server; print what each agent did. For debugging the training path."""

import asyncio
import json
import sys

from transformers import AutoTokenizer

from harness import Chat
from harness.team import VLLMSampler
from widesec.env import tool_schemas
from widesec.train.token_chat import TokenAgent
from widesec_openenv.team_rollout import run_team

env_url, vllm_url, model, split, task_id, n = sys.argv[1:7]
n = int(n)


async def main():
    tok = AutoTokenizer.from_pretrained(model)
    chat = Chat(tok, tools=tool_schemas(board=n > 1), enable_thinking=False)
    sampler = VLLMSampler(vllm_url, model, temperature=1.0)
    agents = {f"agent{i + 1}": TokenAgent(chat, sampler, 2048, 24576) for i in range(n)}

    async def policy(agent, messages, tools):
        return await agents[agent](agent, messages, tools)

    res = await run_team(env_url, split=split, task_id=task_id, n_agents=n, chat=policy, max_turns=30)
    print("TEAM", json.dumps(res["team_result"]))
    for a in res["agents"]:
        print("=====", a["agent"], "calls", a["tool_calls"])
        for m in a["messages"][-10:]:
            if m["role"] == "assistant":
                print("  A:", (m.get("content") or "")[:200].replace("\n", " "), "| CALLS:",
                      [(c["function"]["name"], c["function"]["arguments"][:160]) for c in m.get("tool_calls") or []])
            elif m["role"] == "tool":
                print("  T:", m["content"][:160].replace("\n", " "))
            else:
                print("  U:", m["content"][:120])
    ag = agents["agent1"]
    print("RAW agent1 sampled text, first 2 turns:")
    i, shown = 0, 0
    while i < len(ag.mask) and shown < 2:
        if ag.mask[i]:
            j = i
            while j < len(ag.mask) and ag.mask[j]:
                j += 1
            print(repr(tok.decode(ag.tokens[i:j]))[:700])
            shown += 1
            i = j
        else:
            i += 1


asyncio.run(main())
