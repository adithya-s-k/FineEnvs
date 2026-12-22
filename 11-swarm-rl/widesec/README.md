# Wide SEC tables

A wide-search environment: fill a table about many companies (rows) by searching 2025 SEC filings with EDGAR-like
tools, cite the chunk each value was read from, and get one grade at the end: cell F1 against the SEC's own XBRL data.
It runs one agent or a team (shared table, message board, one team reward), as a Python library and as an OpenEnv
MCP server.

Design notes: [setup](https://claude.ai/artifact/KK8oE3ijoqA7Tvx1StfZcC) and [stage 1 workflow](https://claude.ai/artifact/GGrcWfZfMAGKKozdZzyMBZ).

## Pipeline

| Step | Code | What it does |
|---|---|---|
| 1 | `widesec/build/corpus.py` | Harness-1 SEC corpus (2.1M chunks, every 2025 filing of 1,446 tickers) to `chunks.parquet` and `filings.parquet` |
| 1 | `widesec/build/sec.py`, `fsn.py` | SEC structured data: ticker map, company records, XBRL company facts, Financial Statement and Notes text facts. Set `SEC_USER_AGENT="<name> <email>"`, the contact the SEC asks automated clients for |
| 2-3 | `widesec/build/cells.py` | Universe (companies with a 10-K in the corpus) and candidate cells from XBRL, for exactly the corpus filing |
| 4 | `widesec/build/ground.py` | Grounding gate: keep a cell only if its value is printed next to its label in that filing |
| - | `widesec/build/index.py` | SQLite FTS5 search index and company directory the tools read |
| 5 | `widesec/build/tasks.py` | Task specs in three tiers (named rows / filter / 8-K event filter), gold tables from grounded cells |
| 6 | `widesec/build/wording.py` | LLM rewording, kept only if a second LLM rebuilds the same spec from it |
| 7, 9 | `widesec/hackgate.py` | Oracle through the real tools (must score 1.0) and 13 scripted cheats (must score ~0) |
| 8 | `widesec/build/pick.py` | 10 easy, 10 medium, 10 hard from tasks passing every gate; manifest with hash |
| 10-11 | `widesec/evaluate.py` | Models x designs x tasks x seeds, resumable, full trajectories |

Env and grade: `widesec/env.py` (library tools, shared table, board), `widesec/grader.py` (cell F1, citation checks,
row resolution), `widesec/numbers.py` (how filings print numbers). Runner: `widesec/agents.py` (designs: solo,
solo_long, independent, boss, team, closed_book). OpenEnv: `openenv/widesec_openenv` (server, team rollout client).

## Grade

A cell counts when the value is right (money within 1% with the right sign, percent within 0.5 points, text equal after
normalisation) and it cites a chunk the team was shown, from that company's own filing, that contains the value.
Reward = cell F1 - 0.1 if any tool call was malformed. Computed once, when every agent has submitted.

Budget (since 2026-12-04, library and server alike): each agent has 40 research calls (search, list, open, read, find,
read_table, post, read_board). set_cells and submit are free (up to 40 calls), so an agent that has found the values can
always write them; past the budget it gets 3 more replies in which only writes and submit run. Board results are never
folded out of an agent's context, and `read_board(all=true)` re-reads the whole board. v1 results predate this (several
calls in one reply could run past the cap there, and folded board reads were lost); `runs/swarm-v1` uses the new rules.

## Tests

```bash
uv run --no-project --python 3.12 --with pytest --with pyarrow --with openai --with anthropic python -m pytest -q tests
uv run --no-project --python 3.12 --with pytest --with pyarrow --with httpx --with uvicorn --with "openenv>=0.7" --with "fastmcp>=3,<4" python -m pytest -q openenv/tests
```

## Benchmark v1 (frozen 2026-12-03)

`bench/v1/tasks.jsonl`: 30 tasks (10 easy, 10 medium, 10 hard), sha256 `2c0b35f664d3...`, every gold cell grounded in its
filing's text, oracle 1.0 and all 14 hack-gate checks passing. `bench/v1/results_v1.json`: 990 episodes, 8 models.
Results page: [Wide SEC benchmark v1](https://claude.ai/artifact/1UyuRK3pQv6uhKDP5MCzh3).

| Cell F1 | Easy solo / team | Medium solo / team | Hard solo / team | Memory |
|---|---|---|---|---|
| Gemini 3.1 Pro | 0.87 / 0.89 | 0.20 / 0.61 | 0.07 / 0.49 | 0.01 |
| Kimi-K3 | 0.79 / 0.92 | 0.07 / 0.42 | 0.06 / 0.30 | 0.02 |
| Gemini 3.8 Flash | 0.44 / 0.84 | 0.14 / 0.35 | 0.03 / 0.08 | 0.03 |
| Qwen3.5-4B | 0.62 / 0.82 | 0.06 / 0.09 | 0.00 / 0.01 | 0.00 |

Training tasks: 1,284 (500 easy, 500 medium, 284 hard) from the same generator, excluding benchmark specs and with at
most 10% of cells shared with the benchmark (`build/tasks.py --exclude`, gate: `build/keep_passing.py`).

## OpenEnv parity

`openenv/smoke.py` (`slurm/openenv_smoke.sbatch`): `replay` rebuilds every recorded benchmark episode's end state (chunks
read, cells written by the agent that wrote them, malformed calls) on an in-process `Episode` and over the OpenEnv
server (one session per agent), and checks both rewards equal the recorded one: 660/660 exact on 2026-12-03 (solo,
solo_long, boss, team; 110k tool calls over the server). `live` plays API-model teams through the server. Calls MCP
rejects before a tool runs (unknown tool, arguments that are not JSON or miss a field) count as malformed and use budget,
as in the library.

## Rollout viewer

`python -m widesec.viz.build --db ... --tasks bench.jsonl --traj runs/v1/*/traj --out runs/v1/viz`, gzip the JSON files,
copy them to `widesec/viz/app/data/` and serve `widesec/viz/app` (`python -m http.server`). Per episode: the request and
gold table (with the filing text that prints each gold value), the graded table cell by cell (why each cell passed or
failed, the cited text with the value highlighted, the step that wrote it), a timeline lane per agent with board posts
joined to the reads that delivered them, the board, and every agent's transcript. Tool outputs folded out of context are
recomputed for pure lookups; runs recorded since 2026-12-03 keep every output and a wall clock (`_t`, `_full` message
keys, never sent to a model).

## Cluster (HF Science, `ssh science-login-2`)

Workspace `/fsx/$USER/projects/FineEnvs-workspace/widesec` (`code/` via `scripts/sync.sh`). The login node
caps a user at 2 CPUs: run builds and evals as Slurm jobs (`slurm/build.sbatch`, `bench.sbatch`, `eval.sbatch`,
`train_tasks.sbatch`, `serve.sbatch` for Qwen3.5-4B/2B in vLLM, `train_smoke.sbatch`). Training venv:
`scripts/install_train.sh` (s3's TRL commit, vLLM 0.25.1, Triton 3.7.1, fla 0.6.0).
