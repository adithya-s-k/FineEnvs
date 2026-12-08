"""LLM judges for the external benchmarks' official scorers, over an OpenAI-compatible endpoint (OpenAI for gpt-4.1,
the HF router for open judges). Temperature and other settings follow each benchmark's scorer."""

from __future__ import annotations

import asyncio
import os
import random

JUDGES = {  # name -> (model, base_url or None for OpenAI, api key env, extra params)
    "gpt-4.1": ("gpt-4.1-2025-04-14", None, "OPENAI_API_KEY", {}),
    "qwen3-32b": ("Qwen/Qwen3-32B", "https://router.huggingface.co/v1", "HF_TOKEN",
                  {"temperature": 0.7, "top_p": 0.8,
                   "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}}),
}


class Judge:
    def __init__(self, name: str = "gpt-4.1", concurrency: int = 16, max_tokens: int = 4096):
        from openai import AsyncOpenAI

        self.name = name
        self.model, base, key, self.params = JUDGES[name]
        if os.environ.get("JUDGE_URL"):  # a self-hosted judge (vLLM in the Job): no API key leaves the machine
            base, key = os.environ["JUDGE_URL"], ""
        self.client = AsyncOpenAI(base_url=base, api_key=os.environ.get(key, "EMPTY") if key else "EMPTY", timeout=600,
                                  max_retries=0)
        self.sem = asyncio.Semaphore(concurrency)
        self.max_tokens = max_tokens
        self.usage = {"prompt": 0, "completion": 0, "calls": 0}

    async def __call__(self, prompt: str, system: str = "") -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        async with self.sem:
            for k in range(8):
                try:
                    r = await self.client.chat.completions.create(
                        model=self.model, messages=msgs, max_tokens=self.max_tokens,
                        **self.params)
                    break
                except Exception as e:  # noqa: BLE001
                    status = getattr(e, "status_code", None)
                    if k == 7 or (status is not None and status < 500 and status not in (408, 409, 429)):
                        raise
                    await asyncio.sleep(min(60, 2 ** k + random.random()))
        u = r.usage
        self.usage["prompt"] += getattr(u, "prompt_tokens", 0) or 0
        self.usage["completion"] += getattr(u, "completion_tokens", 0) or 0
        self.usage["calls"] += 1
        return r.choices[0].message.content or ""
