# External benchmarks through the Wide SEC swarm designs

Three public benchmarks run through the same designs, prompts, budgets and agent loop as Wide SEC
(`widesec.agents.run_agent`), so a swarm trained on SEC tables can be compared on standard tasks.

| Benchmark | Tasks used | Tools | Answer | Official score |
|---|---|---|---|---|
| BrowseComp-Plus (2508.06600) | 830 questions (slices sampled with a fixed seed) | `search`: Pyserini BM25 on the official index, k=5, 512-token snippets | one shared answer (`set_answer`) | gpt-4.1 judge (paper template); evidence recall; search calls; calibration |
| WideSearch (2508.07999) | 200 tasks, 100 en + 100 zh | `search`, `open_page`, `find_in_page` (Serper/Tavily + page reader, cached) | one shared table (`set_cells`) rendered as the requested Markdown table | official pipeline (vendored, MIT): item F1, row F1, success; gpt-4.1 judge |
| FinSearchComp (2509.13160) | T2 + T3: 391 questions (T1 left out: its "latest price" gold is a 2025-08 snapshot) | same web tools | one shared answer | each record's official judge prompt, gpt-4.1 |

Setups (`prompts.BEST_PROMPT`): `solo` (40 calls), `solo120`, `team3` (fixed split), `talk3` (fixed split + talk
protocol), `spawn` (120-call pool). The unit a team splits is rows for tables and leads (clues, candidate answers) for
single-answer questions; everything else in the prompts is the Wide SEC text.

```bash
# local: API models, web benchmarks (SERPER_API_KEY or TAVILY_API_KEY in the workspace .env)
python -m widesec.ext.evaluate --bench widesearch --bench-args '{"lang": "en"}' --limit 20 --sample \
    --models gemini-3.8-flash --setups solo talk3 spawn --out runs/ext/ws --dotenv ../../.env
# HF Jobs: BrowseComp-Plus (needs the 2 GB index) and served checkpoints; plans in plans/
python -m widesec.ext.jobs.launch --name bcp-repro --plan widesec/ext/plans/bcp-repro.json --submit
# the matrix with cost
python -m widesec.ext.report --runs runs/ext ... --out matrix.json
```

Outputs of jobs go to the public runs bucket `AdithyaSK/swarm-rl-runs/widesec-ext/<job>/`: Wide SEC v1 and long-horizon
as scores only (transcripts with the private gold stay in the Job), BrowseComp-Plus as scores plus `run.tar.gz.enc`
(the benchmark's canary XOR; `python -m widesec.ext.browsecomp_plus open run.tar.gz.enc DIR`), WideSearch and
FinSearchComp in full.

Tests: `tests/test_ext_core.py`, `tests/test_ext_bench.py`.
