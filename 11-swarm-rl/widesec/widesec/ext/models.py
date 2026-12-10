"""Model variants used only for reproducing external benchmarks' published numbers (registered into
widesec.models.MODELS on import, so the shared registry is not edited)."""

from __future__ import annotations

from ..agents import ModelSpec
from ..models import HF, MODELS

EXTRA = {
    # BrowseComp-Plus reports gpt-oss at each reasoning effort (BM25: high 28.67, medium 23.73, low 9.52, gpt-4.1 judge)
    "gpt-oss-120b-high": ModelSpec("gpt-oss-120b-high", "openai_compat", "openai/gpt-oss-120b", HF, "HF_TOKEN",
                                   {"max_tokens": 10000, "reasoning_effort": "high"}, 24),
    "gpt-oss-20b-high": ModelSpec("gpt-oss-20b-high", "openai_compat", "openai/gpt-oss-20b", HF, "HF_TOKEN",
                                  {"max_tokens": 10000, "reasoning_effort": "high"}, 32),  # BCP BM25: 21.08 (26.87 searches)
    # gpt-oss-20b served by our own vLLM (BrowseComp-Plus's setting: vLLM, effort high, 10k tokens per response)
    "gpt-oss-20b-vllm": ModelSpec("gpt-oss-20b-vllm", "openai_compat", "openai/gpt-oss-20b", "http://localhost:8000/v1", "",
                                  {"max_tokens": 10000, "reasoning_effort": "high"}, 64),
    "gpt-oss-120b-medium": ModelSpec("gpt-oss-120b-medium", "openai_compat", "openai/gpt-oss-120b", HF, "HF_TOKEN",
                                     {"max_tokens": 10000, "reasoning_effort": "medium"}, 24),
    # BrowseComp-Plus BM25 14.58 (gpt-4.1 judge); a non-reasoning OpenAI model still served
    "gpt-4.1": ModelSpec("gpt-4.1", "openai_compat", "gpt-4.1-2025-04-14", None, "OPENAI_API_KEY",
                         {"max_tokens": 10000}, 16),
    # WideSearch reports DeepSeek-R1 single agent: item F1 Avg@4 41.3 (all 200), 48.58 (English)
    "deepseek-r1": ModelSpec("deepseek-r1", "openai_compat", "deepseek-ai/DeepSeek-R1-0528", HF, "HF_TOKEN",
                             {"max_tokens": 16000, "temperature": 0.6}, 24),
    # FinSearchComp T2+T3: Kimi-K3 68.8 (Navalia, arXiv 2610.26887, ReAct, 200 turns); thinking on as served by default
    "kimi-k3-think": ModelSpec("kimi-k3-think", "openai_compat", "moonshotai/Kimi-K3", HF, "HF_TOKEN",
                               {"max_tokens": 16000, "temperature": 1.0}, 24),
    # FinanceBench anchor: AgenticRAG (arXiv 2605.05538) GPT-5-mini agent 92.0% on the 84 question documents
    "gpt-5-mini": ModelSpec("gpt-5-mini", "openai_compat", "gpt-5-mini-2025-08-07", None, "OPENAI_API_KEY",
                            {"max_completion_tokens": 16000}, 24),
    # TRQA (arXiv 2603.18516) ReAct baseline: Qwen2.5-7B-Instruct, temperature 0.7, 1,024 new tokens per step
    "qwen2.5-7b-react": ModelSpec("qwen2.5-7b-react", "openai_compat", "Qwen/Qwen2.5-7B-Instruct", "http://localhost:8000/v1",
                                  "", {"temperature": 0.7, "max_tokens": 1024}, 64),
    # the offline judge (BrowseComp-Plus leaderboard judge), served in the Job; only its model name is used here
    "qwen3-32b-judge": ModelSpec("qwen3-32b-judge", "openai_compat", "Qwen/Qwen3-32B", "http://localhost:8000/v1", "",
                                 {"temperature": 0.7}, 64),
    # QAMPARI (SPADER, arXiv 2606.00593): Qwen3-8B ReAct F1 0.218; served in a Job, thinking on, temperature 1.0
    "qwen3-8b-think": ModelSpec("qwen3-8b-think", "openai_compat", "Qwen/Qwen3-8B", "http://localhost:8000/v1", "",
                                {"temperature": 1.0, "max_tokens": 5096}, 64),
}
for k, v in EXTRA.items():
    MODELS.setdefault(k, v)
