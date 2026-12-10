import json

from widesec.train.token_chat import parse_tool_calls


def test_json_call():
    v, calls = parse_tool_calls('ok <tool_call>{"name": "read_table", "arguments": {}}</tool_call>')
    assert v == "ok" and calls[0]["function"]["name"] == "read_table"


def test_xml_call_with_list_argument():
    body = ('<tool_call>\n<function=set_cells>\n<parameter=cells>\n[{"company": "AAA", "column": "revenue", '
            '"value": "1", "chunk_id": "a-1"}]\n</parameter>\n</function>\n</tool_call>')
    _, calls = parse_tool_calls(body)
    args = json.loads(calls[0]["function"]["arguments"])
    assert calls[0]["function"]["name"] == "set_cells" and args["cells"][0]["company"] == "AAA"


def test_xml_string_params_and_two_calls():
    body = ("<tool_call><function=full_text_search><parameter=query>research and development</parameter>"
            "<parameter=ticker>AAA</parameter></function></tool_call>"
            "<tool_call><function=read_board></function></tool_call>")
    _, calls = parse_tool_calls(body)
    assert [c["function"]["name"] for c in calls] == ["full_text_search", "read_board"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "research and development", "ticker": "AAA"}


def test_malformed():
    _, calls = parse_tool_calls("<tool_call>not a call</tool_call>")
    assert calls[0]["function"]["name"] == "__malformed__"


class FakeChat:
    """One token per character of content, 9 = generation prompt, 7 = close of the assistant turn."""

    def _msgs(self, msgs):
        out = []
        for m in msgs:
            out += [1] * max(1, len(m.get("content") or "")) + [2] * len(m.get("tool_calls") or [])
        return out

    def prompt(self, msgs):
        return self._msgs(msgs) + [9]

    def then(self, msgs):
        return [7] + self._msgs(msgs) + [9]

    def decode(self, ids):
        return '<tool_call>{"name": "read_chunk", "arguments": {"chunk_id": "a"}}</tool_call>'


class FakeSampler:
    async def generate(self, prompt_ids, max_tokens):
        return [5] * 20, [-0.1] * 20, "stop"


def _play(fold_at):
    import asyncio

    from widesec.train.token_chat import TokenAgent

    ag = TokenAgent(FakeChat(), FakeSampler(), 2048, 5000, fold_at=fold_at)
    msgs = [{"role": "system", "content": "s" * 50}, {"role": "user", "content": "u" * 50}]
    for k in range(14):
        m = asyncio.run(ag("agent1", msgs, []))
        if not m.get("tool_calls"):
            break
        msgs.append(m)
        msgs.append({"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "y" * 450, "_tool": "read_chunk"})
    return ag


def test_fold_starts_new_segments_and_keeps_every_sampled_token():
    ag = _play(0.8)
    assert ag.folds >= 1 and len(ag.segments) == ag.folds
    assert ag.finish != "context"  # folding kept it going where the grow-only context would have filled
    trained = sum(sum(m) for _, m, _ in ag.all_segments())
    assert trained == ag.sampled
    for tokens, mask, lps in ag.all_segments():
        assert len(tokens) == len(mask) == len(lps) and len(tokens) <= 5000
    # each new segment opens with the same system + request render (the trainer finds the agent by that prefix)
    first = ag.segments[0][0][:100]
    assert all(seg[0][:100] == first for seg in ag.all_segments())


def test_no_fold_fills_the_context():
    ag = _play(0.0)
    assert ag.folds == 0 and ag.segments == []
    assert ag.finish == "context"


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]


class RenderChat(FakeChat):
    """A chat whose renders are real strings, so the head (no generation prompt) is a prefix of every render."""
    tok = FakeTok()

    def _render(self, msgs, gen):
        out = "".join(f"<{m['role']}>{m.get('content') or ''}{'#' * len(m.get('tool_calls') or [])}</{m['role']}>" for m in msgs)
        return out + ("<assistant>" if gen else "")

    def prompt(self, msgs):
        return self.tok.encode(self._render(msgs, True))

    def then(self, msgs):
        return self.tok.encode("</assistant>" + self._render(msgs, True))


def test_every_folded_row_starts_with_its_agents_head():
    import asyncio

    from widesec.train.token_chat import TokenAgent

    heads = []
    for name in ("agent1", "agent2"):
        ag = TokenAgent(RenderChat(), FakeSampler(), 2048, 6000, fold_at=0.8)
        msgs = [{"role": "system", "content": f"you are {name} " + "s" * 40}, {"role": "user", "content": "u" * 50}]
        for _ in range(14):
            m = asyncio.run(ag(name, msgs, []))
            if not m.get("tool_calls"):
                break
            msgs += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "y" * 500, "_tool": "read_chunk"}]
        assert ag.folds >= 1
        heads.append(ag.head)
        for tokens, mask, _ in ag.all_segments():
            if any(mask):
                assert tokens[: len(ag.head)] == ag.head  # loo_advantages finds the agent for every row
    assert heads[0] != heads[1]


def test_a_fold_goes_deep_enough_not_to_refold_every_turn():
    import asyncio

    from widesec.train.token_chat import TokenAgent

    ag = TokenAgent(FakeChat(), FakeSampler(), 2048, 6000, fold_at=0.8)
    msgs = [{"role": "system", "content": "s" * 50}, {"role": "user", "content": "u" * 50}]
    for _ in range(40):
        m = asyncio.run(ag("agent1", msgs, []))
        if not m.get("tool_calls"):
            break
        msgs.append(m)
        msgs.append({"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "y" * 450, "_tool": "read_chunk"})
    # ~40 results of ~450 tokens through a 6k context. Folding only down to the last 8 results refolded on almost
    # every turn after the first (~30 folds, a training row each); folding to half the context leaves room for
    # several turns between folds. (The fake template counts each character of the fold note as a token, so the
    # folded base grows faster here than with a real tokenizer.)
    assert 3 <= ag.folds <= 15, ag.folds
    assert all(len(seg[0]) <= 6000 for seg in ag.all_segments())


def test_eval_harness_folds_like_training_when_asked(monkeypatch):
    import widesec.agents as ag
    msgs = [{"role": "system", "content": "s"}] + [{"role": "tool", "content": "x" * 4000, "_tool": "open_filing"} for _ in range(12)]
    monkeypatch.setattr(ag, "FOLD_TO", 0.0)
    m1 = [dict(m) for m in msgs]
    assert ag.fold_to_share(m1, 30000, 32768) == 4  # benchmark runner: keep 8
    monkeypatch.setattr(ag, "FOLD_TO", 0.5)
    m2 = [dict(m) for m in msgs]
    n = ag.fold_to_share(m2, 30000, 32768)
    kept = sum(m["role"] == "tool" and m["content"] != ag.FOLD_NOTE for m in m2)
    assert n == 6 and kept == 6  # training-style: keep 6, not 8, as that already brings it under half the context
