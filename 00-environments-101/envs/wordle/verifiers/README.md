# Wordle — Verifiers

A multi-turn Wordle environment, packaged using **[Verifiers](https://github.com/PrimeIntellect-ai/verifiers)** (PrimeIntellect's in-process Python framework). Pure Python, no external sandbox.

In-process — no server. The `WordleToolkit` class exposes 2 tool methods that the rollout discovers via `inspect`.

## What this environment exposes

`WordleToolkit` (in `env.py`) wraps the shared `WordleGame` from `00-environments-101/envs/wordle/game.py` and exposes two methods as tools:

| Method | Description |
|---|---|
| `guess(word: str)` | Submit a 5-letter word. Returns colored feedback (`🟩🟨⬛`). |
| `get_history()` | View all previous guesses with their feedback. |

Plus a `reward` property (set by `WordleGame` based on win / partial-credit). `reset(answer=...)` fixes the target word for deterministic rollouts, and TRL's `environment_factory` passes a dataset `answer` column there automatically. There is deliberately no public `set_answer`: TRL exposes every public method except `reset` as a tool, so the model could set the word and then guess it.

## How to consume it

```python
from env import WordleToolkit

tk = WordleToolkit()
tk.reset()
print(tk.guess("crane"))   # '⬛⬛🟨🟨⬛ — 5 guesses remaining.'
print(tk.guess("slate"))
print(tk.get_history())
print(tk.reward)
```

## Run the rollout

`rollout.py` uses `inspect` to auto-build OpenAI tool schemas from `WordleToolkit`'s public methods, then drives a multi-turn loop with **Qwen3-Coder-480B** via HF Inference Providers.

### Setup

Repo-root `.env`:

```bash
HF_TOKEN=hf_...        # for HF Inference Providers (Qwen)
OPENAI_API_KEY=sk-...  # only if you swap to an OpenAI model
```

(No E2B key needed — Wordle is pure Python.)

### Run

```bash
cd 00-environments-101/envs/wordle/verifiers
uv sync
uv run python rollout.py
```

### Sample output

```
Verifiers env: in-process WordleToolkit (pure Python, no E2B)
Provider:      hf-router    Model: Qwen/Qwen3-Coder-480B-A35B-Instruct:together
Tools:         ['get_history', 'guess']

──── turn 1 ────────────────────────────────────────
[tool-call] guess({'word': 'crane'})
[tool-result] ⬛⬛⬛⬛⬛ — 5 guesses remaining.
...
[tool-result] ⬛🟩⬛⬛🟩 — Game over! The word was 'vivid'.

[done] game ended (reward=0.2).
```

### Configuration knobs

| Variable | Default | Purpose |
|---|---|---|
| `ROLLOUT_MODEL` | `Qwen/Qwen3-Coder-480B-A35B-Instruct:together` | Provider auto-detect by `:` suffix. |
| `MAX_TURNS` | `6` | Hard cap matching Wordle's 6-guess limit. |

## SFT data

`data/` has a solver that plays this environment and saves its wins as SFT examples, plus the
train / val / test word splits it uses. It only makes the data; there is no training script here.

```bash
uv run python data/build_dataset.py                                  # train / val / test words
uv run --with transformers python data/generate_sft_data.py          # 1,000 solver games, a few seconds
```

The solver plays `WordleToolkit` and writes each win as a tool-calling chat. Before every guess it
pairs each letter with its symbol, sums up all the feedback so far, and checks the chosen word against it:

```
B⬛ R🟩 I⬛ D⬛ E🟨
Pattern: _ R _ _ _. In the word, position unknown: E (not 2nd/5th). Not in the word: A, B, D, I, L, S, T.
Words that fit: ERROR, CREEP, WRECK.
PRONE? No, E cannot be 5th.
Check W-R-E-C-K: R is 2nd ✓; E is 3rd, not 2nd/5th ✓; no A B D I L S T ✓.
WRECK fits every clue, so I'll guess it.
```

Val and test words never appear in the SFT training games, not even in the reasoning, so a win on them
is not a memorized word. The reasoning is in `reasoning_content`, so use a chat template that keeps it. The games
are written to `data/sft/`, which git ignores.

## What's in this folder

| Path | What it is |
|---|---|
| `rollout.py` | Self-contained consumer demo using `inspect` to discover tools. |
| `env.py` | `WordleToolkit` class wrapping the shared `WordleGame`. |
| `data/build_dataset.py` | Splits the game's words into `train.jsonl`, `val.jsonl` and `test.jsonl`. |
| `data/generate_sft_data.py` | The solver. Its vocabulary is `sft_words.txt`. |
| `pyproject.toml` | `verifiers` + rollout-side `openai`, `python-dotenv`. |

The `WordleGame` itself lives at `00-environments-101/envs/wordle/game.py` (sibling), shared across all six framework folders.

## In-process means: no server to run

There's nothing to deploy. The toolkit creates a `WordleGame` instance the first time `guess()` is called.

## References

- [Verifiers GitHub](https://github.com/PrimeIntellect-ai/verifiers)
