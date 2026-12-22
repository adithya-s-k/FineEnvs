from widesec.latency import R_DECODE, R_PREFILL, derived_latency


def call(t, prompt, out, tools=()):
    return {"role": "assistant", "_t": t, "_usage": {"prompt": prompt, "completion": out},
            "tool_calls": [{"function": {"name": n, "arguments": "{}"}} for n in tools]}


def tool(t, name, content="ok"):
    return {"role": "tool", "_t": t, "_tool": name, "content": content}


def test_solo_clock_counts_new_prompt_output_and_tool_time():
    msgs = [{"role": "system", "content": "s", "_t": 0.0},
            call(10.0, 3000, 100, ["full_text_search"]), tool(12.0, "full_text_search"),
            call(30.0, 4000, 50, ["submit"]), tool(30.5, "submit")]
    d = derived_latency({"agent1": msgs})
    want = 3000 / R_PREFILL + 100 / R_DECODE + 2.0 + 1000 / R_PREFILL + 50 / R_DECODE + 0.5
    assert abs(d["latency_s"] - round(want, 1)) < 0.11
    assert d["speedup"] == 1.0 and d["exact_tokens"]


def test_waiting_is_free_and_parallel_agents_take_the_max():
    a1 = [call(1.0, 1000, 500, ["submit"]), tool(1.1, "submit")]          # 10 s of decode
    a2 = [call(500.0, 1000, 100, ["submit"]), tool(500.1, "submit")]      # 2 s, though it ran much later in real time
    d = derived_latency({"agent1": a1, "agent2": a2})
    assert 10 < d["latency_s"] < 11
    assert d["speedup"] > 1.1


def test_reading_a_post_moves_the_reader_to_the_senders_clock():
    a1 = [call(1.0, 1000, 1000, ["post"]), tool(2.0, "post", "Posted.")]   # posts at ~21 s
    a2 = [call(1.5, 1000, 10, ["read_board"]), tool(3.0, "read_board", "[0] agent1: plan"),
          call(4.0, 1100, 10, ["submit"]), tool(4.1, "submit")]
    d = derived_latency({"agent1": a1, "agent2": a2})
    assert d["latency_s"] > 21  # agent2 cannot finish before the plan it read was written


def test_spawned_copy_starts_at_its_parents_clock():
    root = [call(1.0, 1000, 2000, ["spawn"]), tool(2.0, "spawn", "Started agent2 [spawned:agent2]")]  # ~40 s
    child = [{"role": "system", "content": "s", "_t": 2.1}, call(3.0, 1000, 100, ["submit"]), tool(3.1, "submit")]
    d = derived_latency({"agent1": root, "agent2": child})
    assert d["latency_s"] > 40 + 2  # the copy's own 2 s of decode come after the root's 40 s
    assert d["crit_out_tokens"] == 2100


def test_old_transcripts_fall_back_to_character_counts():
    msgs = [{"role": "system", "content": "x" * 4000, "_t": 0.0},
            {"role": "assistant", "_t": 1.0, "content": "y" * 400}]
    d = derived_latency({"agent1": msgs})
    assert not d["exact_tokens"]
    assert abs(d["latency_s"] - round(1000 / R_PREFILL + 100 / R_DECODE, 1)) < 0.11
