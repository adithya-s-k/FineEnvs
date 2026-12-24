"""Write solved Wordle games as SFT data.

A solver plays our own WordleToolkit and every game is saved as a tool-calling chat: short reasoning
and one guess() call per turn, then the feedback. The tools and feedback come from env.py, so the
games match what a model sees when it plays this environment. Regenerate after changing env.py.

The reasoning uses fixed sentences filled with facts worked out from the game. Each turn:
  1. pairs every letter of the last guess with its symbol;
  2. lists what all the feedback so far says;
  3. names a few words that fit, and sometimes one that does not and why;
  4. checks the chosen word against every clue.

Val and test words are held out: they are never an answer, a guess or a word named in
the reasoning of sft/train.jsonl. sft/val.jsonl plays the val words (test words stay out of it too).
sft_words.txt is the solver's vocabulary: common English words (wordfreq) also found in the system
dictionary, without names and slurs, plus the words in core.game.WORD_LIST.

Run (no GPU, no server):
    cd 00-environments-101/envs/wordle/verifiers
    uv run --with transformers python data/generate_sft_data.py --games 1000
"""

import argparse
import inspect
import json
import random
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from env import WordleGame, WordleToolkit  # noqa: E402

# In front of every prompt. Send the same one when you run a model trained on these games.
SYSTEM = "You are playing Wordle. Use `guess(word)` to submit a 5-letter word."

GREEN, YELLOW, GRAY = "🟩", "🟨", "⬛"
ORDINALS = ["1st", "2nd", "3rd", "4th", "5th"]
OPENERS = ["crane", "slate", "raise", "trace", "stare", "crate", "arise", "least", "alert", "roast", "later", "trade"]


@lru_cache(maxsize=None)
def feedback(guess: str, answer: str) -> str:
    """The game's own scoring, so the solver and the environment cannot disagree."""
    return WordleGame(answer=answer)._compute_feedback(guess)


class Clues:
    """Everything the feedback so far says about the word."""

    def __init__(self, history: list[tuple[str, str]]):
        self.green: dict[int, str] = {}  # position -> letter
        self.at_least: dict[str, int] = {}  # letter -> copies known to be in the word
        self.exactly: dict[str, int] = {}  # letter -> copies, once a gray copy has fixed the number
        self.not_at: dict[str, set[int]] = {}  # letter in the word -> positions it is not in
        for word, marks in history:
            for c in dict.fromkeys(word):
                spots = [i for i in range(5) if word[i] == c]
                found = sum(marks[i] != GRAY for i in spots)
                self.at_least[c] = max(self.at_least.get(c, 0), found)
                if any(marks[i] == GRAY for i in spots):
                    self.exactly[c] = found
                for i in spots:
                    if marks[i] == GREEN:
                        self.green[i] = c
                    elif found:
                        self.not_at.setdefault(c, set()).add(i)
        self.absent = sorted(c for c, n in self.exactly.items() if n == 0)
        placed = Counter(self.green.values())
        # In the word, with at least one copy whose position is still unknown.
        self.unplaced = sorted(c for c, n in self.at_least.items() if n > placed[c])

    def problems(self, word: str) -> list[str]:
        """Every clue the word breaks, in words. Empty means it fits all the feedback."""
        out = [f"{c.upper()} must be {ORDINALS[i]}" for i, c in sorted(self.green.items()) if word[i] != c]
        for c in self.absent:
            if c in word:
                out.append(f"{c.upper()} is not in the word")
        for c, n in sorted(self.at_least.items()):
            if n and word.count(c) < n:
                out.append(f"it needs {n} {c.upper()}s" if n > 1 else f"it needs {c.upper()}")
            if n and c in self.exactly and word.count(c) > self.exactly[c]:
                out.append(f"it can only have {copies(self.exactly[c], c)}")
            for i in sorted(self.not_at.get(c, ())):
                if word[i] == c:
                    out.append(f"{c.upper()} cannot be {ORDINALS[i]}")
        return out

    def summary(self) -> str:
        parts = []
        if self.green:
            parts.append("Pattern: " + " ".join(self.green.get(i, "_").upper() for i in range(5)) + ".")
        if self.unplaced:
            parts.append("In the word, position unknown: " + ", ".join(self._where(c) for c in self.unplaced) + ".")
        exact = [copies(self.exactly[c], c) for c in sorted(self.exactly) if self.exactly[c]]
        if exact:
            parts.append(f"The word has exactly {' and '.join(exact)}.")
        if self.absent:
            parts.append("Not in the word: " + ", ".join(c.upper() for c in self.absent) + ".")
        return " ".join(parts)

    def _where(self, c: str) -> str:
        spots = "/".join(ORDINALS[i] for i in sorted(self.not_at.get(c, ())))
        return f"{c.upper()} (not {spots})" if spots else c.upper()

    def check(self, word: str) -> str:
        """The chosen word, spelled out and compared with each clue."""
        assert not self.problems(word)
        parts = [f"{c.upper()} is {ORDINALS[i]} ✓" for i, c in sorted(self.green.items())]
        for c in self.unplaced:
            free = [ORDINALS[i] for i in range(5) if word[i] == c and self.green.get(i) != c]
            spots = "/".join(ORDINALS[i] for i in sorted(self.not_at.get(c, ())))
            parts.append(f"{c.upper()} is {' and '.join(free)}" + (f", not {spots}" if spots else "") + " ✓")
        parts += [f"{copies(self.exactly[c], c)} ✓" for c in sorted(self.exactly) if self.exactly[c]]
        if self.absent:
            parts.append(f"no {' '.join(c.upper() for c in self.absent)} ✓")
        return f"Check {'-'.join(word.upper())}: " + "; ".join(parts) + "."


def copies(n: int, letter: str) -> str:
    return f"{['zero', 'one', 'two', 'three', 'four', 'five'][n]} {letter.upper()}{'s' if n > 1 else ''}"


def pick(candidates: list[str], rng: random.Random) -> str:
    """A word that fits and, on a sample of the words left, splits them into the smallest groups."""
    answers = rng.sample(candidates, min(len(candidates), 100))
    guesses = rng.sample(candidates, min(len(candidates), 40))
    return min(guesses, key=lambda g: sum(n * n for n in Counter(feedback(g, a) for a in answers).values()))


def reasoning(history, clues, choice, candidates, vocabulary, rng) -> str:
    if not history:
        letters = ", ".join(choice.upper())
        return rng.choice([
            f"No feedback yet, so I want common letters. {choice.upper()} tests {letters}.",
            f"First guess: {choice.upper()} has five different, frequent letters ({letters}).",
            f"Nothing to go on yet. I'll open with {choice.upper()} to test {letters}.",
        ])
    word, marks = history[-1]
    lines = [" ".join(f"{c.upper()}{m}" for c, m in zip(word, marks)), clues.summary()]
    others = [w for w in candidates if w != choice]
    if others:
        named = [choice] + rng.sample(others, min(len(others), rng.randint(1, 3)))
        rng.shuffle(named)
        lines.append("Words that fit: " + ", ".join(w.upper() for w in named) + ".")
    else:
        lines.append(rng.choice(["I can think of only one word that fits.", "Only one word I know fits all of this."]))
    if rng.random() < 0.5:
        # A near miss, to show a clue ruling a word out.
        guessed = {w for w, _ in history}
        for w in rng.sample(vocabulary, 300):
            broken = clues.problems(w)
            if len(broken) == 1 and w not in guessed:
                lines.append(f"{w.upper()}? No, {broken[0]}.")
                break
    lines.append(clues.check(choice))
    lines.append(rng.choice([f"I'll guess {choice.upper()}.", f"{choice.upper()} fits every clue, so I'll guess it."]))
    return "\n".join(lines)


def load_rows(split: str) -> list[dict]:
    """Rows from <split>.jsonl (build_dataset.py), with the system message in front of the prompt."""
    rows = [json.loads(line) for line in (HERE / f"{split}.jsonl").read_text().splitlines()]
    return [{**r, "prompt": [{"role": "system", "content": SYSTEM}] + r["prompt"]} for r in rows]


def play(row: dict, vocabulary: list[str], rng: random.Random) -> dict | None:
    """One game as a chat, or None if the solver ran out of guesses."""
    env = WordleToolkit()
    env.reset(**row)
    messages, history, candidates = list(row["prompt"]), [], vocabulary
    while not (env._game and env._game.done):
        clues = Clues(history)
        choice = pick(candidates, rng) if history else rng.choice([w for w in OPENERS if w in set(vocabulary)])
        messages.append({
            "role": "assistant",
            "reasoning_content": reasoning(history, clues, choice, candidates, vocabulary, rng),
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "guess", "arguments": {"word": choice}}}],
        })
        messages.append({"role": "tool", "name": "guess", "content": env.guess(choice)})
        history.append((choice, env._game.feedbacks[-1]))
        candidates = [w for w in candidates if feedback(choice, w) == history[-1][1] and w != choice]
    if not env._game.won:
        return None
    # The last turn has no tool call: the game is over, so the model stops.
    messages.append({
        "role": "assistant",
        "reasoning_content": f"{choice.upper()} was correct, so the game is over and I should stop.",
        "content": f"Solved: the word is {choice.upper()}.",
    })
    return {"messages": messages, "answer": row["answer"], "guesses": len(history)}


def tool_schemas() -> list[dict]:
    """The tools as TRL builds them from the toolkit. cleanup() is a no-op, not a game move."""
    from transformers.utils import get_json_schema

    return [
        get_json_schema(fn)
        for name, fn in inspect.getmembers(WordleToolkit(), predicate=inspect.ismethod)
        if name not in ("reset", "cleanup") and not name.startswith("_")
    ]


def words_by_split() -> tuple[list[str], dict[str, set[str]]]:
    vocabulary = (HERE / "sft_words.txt").read_text().split()
    return vocabulary, {s: {r["answer"] for r in load_rows(s)} for s in ("train", "val", "test")}


def build(games: int, val_games_per_word: int, seed: int) -> dict[str, list[dict]]:
    vocabulary, splits = words_by_split()
    prompt = load_rows("train")[0]["prompt"]  # the same for every row
    rng = random.Random(seed)

    known = [w for w in vocabulary if w not in splits["val"] | splits["test"]]
    extra = [w for w in known if w not in splits["train"]]
    rng.shuffle(extra)
    answers = sorted(splits["train"]) + extra  # the train split's words first, then other words
    out = {"train": [], "val": []}
    i = 0
    while len(out["train"]) < games:
        game = play({"prompt": prompt, "answer": answers[i % len(answers)]}, known, rng)
        out["train"] += [game] if game else []
        i += 1

    known_val = [w for w in vocabulary if w not in splits["test"]]
    for word in sorted(splits["val"]) * val_games_per_word:
        game = play({"prompt": prompt, "answer": word}, known_val, rng)
        out["val"] += [game] if game else []
    rng.shuffle(out["train"])
    print(f"train: solver won {games} of {i} games; val: {len(out['val'])} of {len(splits['val']) * val_games_per_word}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Write solved Wordle games as SFT data.")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--val-games-per-word", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=HERE / "sft")
    args = p.parse_args()

    tools = json.dumps(tool_schemas(), ensure_ascii=False)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in build(args.games, args.val_games_per_word, args.seed).items():
        path = args.out / f"{split}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps({**r, "tools": tools}, ensure_ascii=False) + "\n")
        counts = dict(sorted(Counter(r["guesses"] for r in rows).items()))
        print(f"{split:<5} {len(rows):>4} games, guesses per game {counts} -> {path}")


if __name__ == "__main__":
    main()
