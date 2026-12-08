# Wide SEC tables on OpenEnv

An OpenEnv MCP server for single agents and teams. One WebSocket session is one agent; sessions that reset with the
same `team_id` share one table, one board and one seen-chunk set. Each agent has its own tool-call budget. `submit`
waits until every teammate has submitted (or the team deadline passes), then every agent's final observation carries
`done=True` and the same team reward, once. No tool shows a score before that.

```bash
WIDESEC_DB=/path/index/widesec.sqlite WIDESEC_TASKS_DIR=/path/tasks \
  uvicorn widesec_openenv.server:app --port 8000
```

`reset` arguments: `split` (a `<split>.jsonl` in the tasks dir: `bench`, `train`), `task_id` or `index`, `team_id`,
`agent` (`agent1`..`agentN`), `n_agents`, optional `design` (`team`, `boss`) and `max_tool_calls`. The observation
metadata holds the system prompt and the request.

Tools: `company_search`, `list_filings`, `full_text_search`, `open_filing`, `read_chunk`, `find_in_filing`,
`set_cells`, `read_table`, `post`, `read_board`, `submit`.

## Running a team

`widesec_openenv.team_rollout.run_team(url, split=..., task_id=..., n_agents=4, chat=policy)` plays one team episode;
`policy(agent, messages, tools)` returns an OpenAI-style assistant message. For training,
`widesec.train.token_chat.TokenAgent` is that policy at the token level (exact sampled ids and logprobs, contexts that
only grow), and `widesec.train.train` plugs it into the s3 TRL trainer (`team`, `individual`, `sft` modes).

## Tests

`tests/test_team.py` (two in-process sessions), `tests/test_server.py` (a real server over WebSockets),
`tests/test_token_team.py` (token-level agents with the Qwen3.5 chat template).
