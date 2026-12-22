"""A token-level agent for `team_rollout.run_team`: the context grows, and (with `fold_at`) old tool results are folded
the way the benchmark runner folds them (`widesec.agents.fold`), so training sees the context the eval sees.

Folding re-renders the whole (folded) conversation as a new token base: the tokens so far become a finished segment,
and the next sampled turn's prompt is no longer an extension of them, so TRL starts a new training row for it (its
`_chain_to_sequences` fork). Every sampled token keeps its own prompt and its training signal.

The first call renders the system prompt, the request and the tools with the chat template. Every later call appends
the template's rendering of the new messages (tool results, nudges) after the previous assistant turn, samples with
the trainer's sampler (ids + logprobs kept), and returns the assistant message with parsed tool calls. `mask` marks
sampled tokens (1) and template/tool tokens (0), which is what the trainer trains on.

Tool calls are parsed in both formats Qwen models emit: JSON (`<tool_call>{"name":..,"arguments":..}</tool_call>`)
and Qwen3.5's XML (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`).
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Returns (text without tool calls, OpenAI-style tool_calls). A body that parses neither way becomes a call
    with arguments `{"__malformed__": body}` so the env counts it as malformed."""
    calls = []
    for body in TOOL_CALL.findall(text):
        name, args = None, None
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "name" in obj:
                name, args = obj["name"], obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
        except json.JSONDecodeError:
            m = FUNC.search(body)
            if m:
                name, args = m.group(1), {}
                for k, v in PARAM.findall(m.group(2)):
                    try:
                        args[k] = json.loads(v)
                    except json.JSONDecodeError:
                        args[k] = v
        if name is None or not isinstance(args, dict):
            name, args = "__malformed__", {"__malformed__": body[:500]}
        calls.append({"id": f"call_{uuid.uuid4().hex[:10]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}})
    visible = TOOL_CALL.sub("", text).strip()
    return visible, calls


def _args(a):
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a or "{}")
        return v if isinstance(v, dict) else {"value": v}
    except json.JSONDecodeError:
        return {"__malformed__": a}


@dataclass
class TokenAgent:
    chat: object  # s3 harness.Chat built with the env's tool schemas
    sampler: object  # async generate(prompt_ids, max_tokens) -> (ids, logprobs, finish)
    max_new_tokens: int = 2048
    context: int = 32768
    tokens: list[int] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    prompt_len: int = 0
    head: list[int] = field(default_factory=list)  # system + request, no generation prompt: every row starts with it
    n_seen: int = 0
    sampled: int = 0
    finish: str = ""
    warn_at: float = 0.75  # share of the context after which the agent is told to write its cells
    warned: bool = False
    fold_at: float = 0.0  # > 0: fold old tool results once the context passes this share (the benchmark runner: 0.8)
    keep_last: int = 8  # tool results never folded (the latest ones), as in the benchmark runner
    segments: list[tuple[list[int], list[int], list[float]]] = field(default_factory=list)  # bases before each fold
    folded: set[int] = field(default_factory=set)  # indices of the messages folded so far
    folds: int = 0

    def all_segments(self):
        """Finished segments and the current one: (tokens, mask, logprobs) each."""
        return [*self.segments, (self.tokens, self.mask, self.logprobs)]

    fold_to: float = 0.5  # a fold keeps fewer recent results (8, 6, 4, 2) until the context is under this share

    def _fold(self, messages: list[dict]) -> bool:
        """Fold old tool results (board reads kept) and re-render the conversation. Folding only down to the last 8
        results left long contexts above `fold_at`, so the next turn folded again and every turn became a new
        training row (single agent, 120 calls: 3.3 folds per episode, 138-220 rows per update dropped; 2026-12-06).
        So a fold goes down to `fold_to` of the context, keeping fewer recent results if it must."""
        from widesec.agents import FOLD_NOTE, fold

        def clean(view):
            out = []
            for m in view:
                c = {k: v for k, v in m.items() if k in ("role", "content", "tool_call_id", "tool_calls")}
                if c.get("tool_calls"):  # templates iterate arguments as a mapping
                    c["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": _args(tc["function"]["arguments"])}}
                                       for tc in c["tool_calls"]]
                out.append(c)
            return out

        ids, view = None, None
        for keep in sorted({self.keep_last, 6, 4, 2}, reverse=True):
            if keep > self.keep_last:
                continue
            v = [{**m, "content": FOLD_NOTE} if i in self.folded else dict(m) for i, m in enumerate(messages)]
            if not fold(v, keep_last=keep) and view is None:
                continue
            view, ids = v, self.chat.prompt(clean(v))
            if len(ids) <= self.fold_to * self.context:
                break
        if view is None:
            return False
        self.folded |= {i for i, m in enumerate(view) if m.get("role") == "tool" and m.get("content") == FOLD_NOTE}
        self.segments.append((self.tokens, self.mask, self.logprobs))
        self.tokens, self.mask, self.logprobs = [], [], []
        self._append(ids, 0)
        self.folds += 1
        self.warned = False
        return True

    def _append(self, ids, m, lps=None):
        self.tokens += ids
        self.mask += [m] * len(ids)
        self.logprobs += lps if lps is not None else [0.0] * len(ids)

    async def __call__(self, agent: str, messages: list[dict], tools: list[dict]) -> dict:
        if not self.tokens:
            self._append(self.chat.prompt(messages), 0)
            self.prompt_len = len(self.tokens)
            # rows are matched to agents by their opening tokens; a row that starts after a fold continues with the
            # first assistant turn, not the generation prompt, so match on the system + request render alone
            ch = self.chat
            if hasattr(ch, "_render") and hasattr(ch, "tok"):
                self.head = ch.tok.encode(ch._render(messages, False), add_special_tokens=False)
            else:
                self.head = list(self.tokens[: self.prompt_len])
        else:
            new = [{k: v for k, v in m.items() if k in ("role", "content", "tool_call_id")}
                   for m in messages[self.n_seen + 1 :] if m["role"] != "assistant"]
            if not self.fold_at and not self.warned and len(self.tokens) > self.warn_at * self.context:
                # a token context only grows: say so before it is full, like the budget notices (same render as
                # the new tool results, so the turn still ends on the generation prompt)
                self.warned = True
                left = self.context - len(self.tokens)
                new.append({"role": "user", "content": f"[context: about {left} tokens left. Write the cells you "
                                                       "have with set_cells now, then submit.]"})
            self._append(self.chat.then(new), 0)
            if self.fold_at and len(self.tokens) > self.fold_at * self.context:
                # like the benchmark runner after a long prompt: fold, and continue from the folded re-render
                self._fold(messages)
        self.n_seen = len(messages)
        room = self.context - len(self.tokens)
        if room < 256:  # context full: hand in the team's table
            self.finish = "context"
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{uuid.uuid4().hex[:10]}", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]}
        ids, lps, self.finish = await self.sampler.generate(self.tokens, min(self.max_new_tokens, room))
        self._append(list(ids), 1, list(lps))
        self.sampled += len(ids)
        text = self.chat.decode(ids)
        text = text.rsplit("</think>", 1)[-1]
        for stop in ("<|im_end|>", "<|endoftext|>"):
            text = text.replace(stop, "")
        visible, calls = parse_tool_calls(text)
        msg = {"role": "assistant", "content": visible}
        if calls:
            msg["tool_calls"] = calls
        return msg
