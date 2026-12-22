# Reproduction notes: external benchmarks

Each port is checked against a published number with a small open model before the eval matrix runs. Runs are HF Jobs
under AdithyaSK; scores are in `AdithyaSK/swarm-rl-runs/widesec-ext/<job>/` (BrowseComp-Plus runs encrypted, see
README).

## BrowseComp-Plus: reproduced

| Run (100 queries, fixed sample seed 0, gpt-4.1 judge) | Accuracy | Evidence recall | Searches |
|---|---|---|---|
| Published, gpt-oss-20b high, BM25 (leaderboard, gpt-4.1 judge) | 21.08 | 31.98 | 26.87 |
| **Official agent loop on our port** (`bcp_official.py`, vLLM 0.25.1 on one H200) | **23.0 ± 8.2** | 31.3 | 25.8 |
| Our harness, solo, 100 calls, no folding (same served model) | 25.0 ± 8.5 | 37.9 | 41.5 |

The corpus, the BM25 index (official Pyserini index, k1 0.9 b 0.4), the search tool (top 5, 512 Qwen3-0.6B-token
snippets) and the judge (paper template, gpt-4.1) reproduce the published numbers within noise. Our harness lands in the same range (25.0, inside both
intervals) while searching more (41.5 per query, recall 37.9): it has a system prompt with tool tips, nudges a reply without a tool
call once, and states the call budget. The official loop ends at the first reply without a tool call.

Lessons from the first attempts:
- The official gpt-oss client applies max_output_tokens 10,000 per response, not per conversation; a per-conversation
  cap cut 86 of 99 runs short (10.1%).
- Run with our harness and the HF router, gpt-oss-120b high reached 52% on 25 queries (published 28.7%) with 50
  searches per query (published 19.5): the harness effect above, at larger scale.

## QAMPARI: reproduced on precision and behaviour; recall higher

| Qwen3-8B, thinking on, temperature 1.0, 16 turns, all 1,000 test questions | F1 | Precision | Recall |
|---|---|---|---|
| Published, SPADER Table 1 (ReAct baseline) | 0.218 | 0.419 | 0.173 |
| Ours (one H200 for vLLM, one for the reranker) | **0.278 ± 0.02** | **0.427** | 0.245 |

Same retrieval stack as SPADER (their prebuilt Wikipedia-2021 Pyserini index, BM25 top 50 -> bge-reranker-v2-m3 top 5,
10,000-character cap, several queries per call) and their metric code. Precision matches; the agent behaves as their
case study describes (about one search round of 3 queries, then about 5 answers). Recall is 7 points higher. Known
differences that can explain it: SPADER does not say which test questions it scored; their ReAct baseline parses text
tool calls and a final `<answer>` list (ours: native tool calls and a shared answer list; 0% of our runs fell back to a
text answer); they evaluated with sglang, we serve with vLLM 0.25.1.

Infrastructure note: with the reranker on the same GPU as vLLM, vLLM froze twice (all requests stalled, zero
throughput); the reranker now gets its own GPU.

## TRQA (Total Recall QA): reproduced

| Qwen2.5-7B-Instruct, one agent, 20 steps, E5 top 3, temperature 0.7 (all test questions) | Wiki1 EM / SM10 | Wiki2 EM / SM10 | Ecommerce EM / SM10 |
|---|---|---|---|
| Published ReAct, partial corpus (Table 8; Ecommerce: Table 5) | 7.1 / 13.6 | 4.5 / 15.6 | 0.9 / 2.4 |
| Published Search-o1, partial corpus | 11.2 / 19.5 | 5.5 / 16.8 | 1.6 / 3.8 |
| **Ours** | **9.5 / 17.2** | **6.2 / 18.0** | **1.3 / 3.1** |

Same corpus (5.9M-passage partial Wikipedia; e-commerce corpus), same retriever (E5-base-v2 over their prebuilt flat FAISS
index, top 3, their passage format) and their scorer (first number, 3 decimals, EM and soft match). Our numbers sit
between their ReAct and Search-o1 baselines on every split. Audit of the 1,258 Wiki2 transcripts: no correct answer
without a search; many correct answers are small counts or self-answering questions (63 of 78 exact hits never
retrieved a gold passage), the same guessing floor the paper's closed-book baselines show (Qwen2.5-7B closed book: 2.5
EM on Wiki2). E5 top-3 rarely surfaces the gold passages, which is what makes the benchmark hard.

## FinanceBench: judge validated; no small-model agent number exists

The paper graded by hand and released 16 configurations x 150 human-labelled answers. Our binary gpt-4.1 judge agrees with
the human label on 92.7% of 300 sampled answers (human correct 102, judge correct 104). No paper reports an agent over the
full 361-document corpus with a model still served; the only small-model figure (Qwen3.5-4B, 60%, financerag-bench) is a
document-scoped dense-retrieval RAG pipeline, not comparable.

## Offline judge: Qwen3-32B replaces gpt-4.1

All BrowseComp-Plus and FinanceBench grid episodes (7,247) were re-graded by a self-hosted Qwen3-32B (thinking off, the
BrowseComp-Plus paper's Qwen grader template, our FinanceBench binary prompt) inside the Job (`plans/regrade.json`,
`regrade.py`). Verdict agreement with gpt-4.1: BrowseComp-Plus 96.9% (mean 0.172 -> 0.197), FinanceBench 95.0%
(0.728 -> 0.719). Against FinanceBench's 300 human labels Qwen3-32B agrees on 92.7%, the same as gpt-4.1. Grid scores now
use the offline judge, so no evaluation in the matrix calls an external API.

## Grid on TRQA (Qwen3.5-4B, base in all 8 setups, every checkpoint in its own setup)

200 sampled questions per split, 12,800 episodes, no errors. Wiki2 exact match: base 0.075-0.105 across setups, all within
the +-0.04 interval; teams retrieve more gold documents (recall 0.21 vs 0.12 for one agent) without a reliable gain in
exact match. Trained checkpoints land within the same interval as the base model in their setup (0.060-0.130), while
cutting research calls by up to half (solo120: 59 -> 28 calls at 140 updates). E-commerce sits at 0.005-0.045 for every
model and setup, at the paper's floor, and does not separate them.

## Dropped: WideSearch, FinSearchComp

Both need a live web-search API, which this project does not use. Adapters remain in the package
(`widesearch.py` with the official scorer vendored, `finsearchcomp.py` T2+T3) but are not in the matrix.
