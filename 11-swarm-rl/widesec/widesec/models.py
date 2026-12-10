"""Model registry for evals. Thinking is off wherever the provider allows it (see the per-provider switches); models
that cannot turn it off run at their lowest effort and are labelled so."""

from __future__ import annotations

from .agents import ModelSpec

HF = "https://router.huggingface.co/v1"
NO_THINK = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}}


def hf(name: str, model: str, temp: float = 0.7, think_off: bool = True, conc: int = 24) -> ModelSpec:
    p = {"temperature": temp, "max_tokens": 4096}
    if think_off:
        p.update(NO_THINK)
    return ModelSpec(name, "openai_compat", model, HF, "HF_TOKEN", p, conc)


MODELS: dict[str, ModelSpec] = {
    # closed
    "gemini-3.8-flash": ModelSpec("gemini-3.8-flash", "openai_compat", "gemini-3.8-flash",
                                  "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
                                  {"max_tokens": 8192, "reasoning_effort": "none"}, 24),
    "gemini-3.1-pro": ModelSpec("gemini-3.1-pro", "openai_compat", "gemini-3.1-pro-preview",
                                "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
                                {"max_tokens": 16000, "reasoning_effort": "low"}, 16),
    # smallest Anthropic / OpenAI models, thinking off (keys valid again from 2026-12-03)
    "claude-haiku-5.5": ModelSpec("claude-haiku-5.5", "anthropic", "claude-haiku-5-5", api_key_env="ANTHROPIC_API_KEY",
                                  params={"thinking": {"type": "disabled"}, "max_tokens": 8192}, concurrency=6),  # 700k input tok/min cap
    "claude-sonnet-5.5": ModelSpec("claude-sonnet-5.5", "anthropic", "claude-sonnet-5-5", api_key_env="ANTHROPIC_API_KEY",
                                   params={"thinking": {"type": "between_tools"}, "max_tokens": 8192}, concurrency=24),
    "claude-opus-5.5-low": ModelSpec("claude-opus-5.5-low", "anthropic", "claude-opus-5-5", api_key_env="ANTHROPIC_API_KEY",
                                     params={"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                                             "max_tokens": 16000}, concurrency=16),
    "gpt-6-luna": ModelSpec("gpt-6-luna", "openai_compat", "gpt-6-luna", None, "OPENAI_API_KEY",
                            {"reasoning_effort": "none", "max_completion_tokens": 8192}, 24),
    # large open, HF Inference Providers
    "qwen3.5-397b": hf("qwen3.5-397b", "Qwen/Qwen3.5-397B-A17B"),
    "qwen3.5-27b": hf("qwen3.5-27b", "Qwen/Qwen3.5-27B"),
    "qwen3.5-9b": hf("qwen3.5-9b", "Qwen/Qwen3.5-9B"),
    "qwen3.5-35b-a3b": hf("qwen3.5-35b-a3b", "Qwen/Qwen3.5-35B-A3B"),
    "kimi-k3": hf("kimi-k3", "moonshotai/Kimi-K3"),
    "deepseek-v4-pro": hf("deepseek-v4-pro", "deepseek-ai/DeepSeek-V4-Pro"),
    "glm-5.3": hf("glm-5.3", "zai-org/GLM-5.3"),
    "gpt-oss-120b": hf("gpt-oss-120b", "openai/gpt-oss-120b", think_off=False),
    # cluster vLLM (base_url filled in at run time with --base-url)
    "qwen3.5-4b": ModelSpec("qwen3.5-4b", "openai_compat", "Qwen/Qwen3.5-4B", "http://localhost:8000/v1", "",
                            {"temperature": 0.7, "top_p": 0.8, "max_tokens": 4096,
                             "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}}, 64),
    "qwen3.5-2b": ModelSpec("qwen3.5-2b", "openai_compat", "Qwen/Qwen3.5-2B", "http://localhost:8001/v1", "",
                            {"temperature": 0.7, "top_p": 0.8, "max_tokens": 4096,
                             "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}}, 64),
}
