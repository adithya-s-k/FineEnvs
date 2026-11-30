"""Async front for the in-process vLLM engine of TRL's colocate mode, for multi-turn episodes.

`run_episode` awaits one engine call per turn while many episodes play at once. `LLM.generate` is a blocking
batch call, so each turn would wait for the slowest episode of its batch. Here one thread owns the engine: it adds
each turn as soon as an episode asks for it and steps the engine, so turns from different episodes batch together
as they arrive (continuous batching), while the event loop keeps talking to the environment.

Images are passed as PIL images with a stable id per image (`multi_modal_uuids`): vLLM then skips re-hashing and
re-processing a screenshot it has already seen in an earlier turn of the episode, and with prefix caching on, a turn
prefills only what is new since the previous one (the session-style reuse that full-context episodes need).
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import queue
import threading

import torch

from rl.common.episode import GenOut
from rl.common.qwen_chat import ImageItem

logger = logging.getLogger(__name__)

_STOP = object()


def compact_images(tokens: list[int], image_token_id: int | None) -> list[int]:
    """One image token per image: vLLM expands each image's placeholder itself (to the same grid-based length the
    trainer's processor gives). Sending the already-expanded run would get every run expanded a second time."""
    if image_token_id is None:
        return list(tokens)
    out, prev = [], False
    for t in tokens:
        if t == image_token_id:
            if prev:
                continue
            prev = True
        else:
            prev = False
        out.append(t)
    return out


def image_uuid(item: ImageItem) -> str:
    uid = getattr(item, "_dw_uuid", None)
    if uid is None:
        uid = hashlib.blake2b(item.b64.encode(), digest_size=16).hexdigest()
        object.__setattr__(item, "_dw_uuid", uid)
    return uid


class VLLMEngine:
    """`await engine.generate(tokens, images, max_new_tokens)` -> GenOut, over an in-process `vllm.LLM`.

    start(loop) before the episodes, stop() after them (the engine is then idle and can sleep or take new weights).
    """

    def __init__(self, llm, device: torch.device | int | None = None, temperature: float = 1.0, top_p: float = 1.0,
                 stop_token_ids: list[int] | None = None, image_token_id: int | None = None):
        self.llm = llm
        self.engine = llm.llm_engine
        self.device = device
        self.temperature, self.top_p = temperature, top_p
        self.stop_token_ids = stop_token_ids or []
        self.image_token_id = image_token_id
        self._ids = itertools.count()
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._futs: dict[str, asyncio.Future] = {}
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.stats = {"calls": 0, "prompt_tokens": 0, "gen_tokens": 0}

    # ------------------------------------------------------------------------------------------------ lifecycle
    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop or asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._run, name="vllm-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._q.put(_STOP)
        self._thread.join()
        self._thread = None
        if self.engine.has_unfinished_requests():  # (only after an error: abort what is left)
            logger.warning("vllm engine stopped with unfinished requests; aborting them")
            self.engine.abort_request(list(self._futs))
            while self.engine.has_unfinished_requests():
                self.engine.step()
        for rid in list(self._futs):
            self._fail(rid, RuntimeError("engine stopped"))

    # ------------------------------------------------------------------------------------------------ requests
    async def generate(self, tokens: list[int], images: list[ImageItem], max_new_tokens: int) -> GenOut:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(temperature=self.temperature, top_p=self.top_p, max_tokens=max_new_tokens, logprobs=0,
                                stop_token_ids=self.stop_token_ids, detokenize=False,
                                output_kind=RequestOutputKind.FINAL_ONLY)
        prompt: dict = {"prompt_token_ids": compact_images(tokens, self.image_token_id) if images else list(tokens)}
        if images:
            prompt["multi_modal_data"] = {"image": [im.pil for im in images]}
            prompt["multi_modal_uuids"] = {"image": [image_uuid(im) for im in images]}
        rid = f"dw-{next(self._ids)}"
        fut = self._loop.create_future()
        self._futs[rid] = fut
        self._q.put((rid, prompt, params))
        out = await fut
        o = out.outputs[0]
        toks = list(o.token_ids)
        lps = [float(step[t].logprob) if step and t in step else 0.0 for step, t in zip(o.logprobs or [], toks)]
        if len(lps) < len(toks):
            lps += [0.0] * (len(toks) - len(lps))
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += len(tokens)
        self.stats["gen_tokens"] += len(toks)
        return GenOut(toks, lps, o.finish_reason or "abort")

    # ------------------------------------------------------------------------------------------------ thread
    def _resolve(self, rid: str, value) -> None:
        fut = self._futs.pop(rid, None)
        if fut is not None:
            self._loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(value))

    def _fail(self, rid: str, exc: BaseException) -> None:
        fut = self._futs.pop(rid, None)
        if fut is not None:
            self._loop.call_soon_threadsafe(lambda: fut.done() or fut.set_exception(exc))

    def _run(self) -> None:
        if self.device is not None:
            torch.cuda.set_device(self.device)
        while True:
            idle = not self.engine.has_unfinished_requests()
            try:
                item = self._q.get(timeout=0.01) if idle else self._q.get_nowait()
            except queue.Empty:
                item = None
            while item is not None:
                if item is _STOP:
                    return
                rid, prompt, params = item
                try:
                    self.engine.add_request(rid, prompt, params)
                except Exception as e:  # (a bad request fails its episode, not the engine)
                    logger.warning("vllm add_request failed: %s", e)
                    self._fail(rid, e)
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    item = None
            if not self.engine.has_unfinished_requests():
                continue
            try:
                outs = self.engine.step()
            except Exception as e:
                logger.exception("vllm engine step failed")
                for rid in list(self._futs):
                    self._fail(rid, e)
                return
            for out in outs:
                if out.finished:
                    self._resolve(out.request_id, out)
