"""Build train / val / test splits of the words in core.game.WORD_LIST.

Each row is one game: a chat prompt plus the hidden word. WordleToolkit.reset(**row) takes the row
as it is: the `answer` column pins the word, and the other columns are labels that reset() ignores.

Words are split, not games: no word appears in more than one split, so val and test measure
words the model never trained on. The split is stratified by type so each split has the same
mix of common, repeated-letter and rare-letter words, and seeded so it is the same every run.

Run:
    cd 00-environments-101/envs/wordle/verifiers
    uv run python data/build_dataset.py
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # the wordle folder, for core.game
from core.game import TASKS, WORD_LIST  # noqa: E402

SEED = 0
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
RARE_LETTERS = set("jqxzvk")
PROMPT = TASKS[0]["task"]  # the prompt every task uses: "Play Wordle! ... You have 6 attempts."


def word_type(word: str) -> str:
    """repeated wins over rare: a repeated letter is what the model gets wrong most often."""
    if len(set(word)) < 5:
        return "repeated"
    if set(word) & RARE_LETTERS:
        return "rare"
    return "common"


def row(word: str) -> dict:
    return {
        "prompt": [{"role": "user", "content": PROMPT}],
        "answer": word,
        "type": word_type(word),
        "repeated_letter": len(set(word)) < 5,
        "rare_letter": bool(set(word) & RARE_LETTERS),
    }


def split_words(words: list[str]) -> dict[str, list[str]]:
    """Split each type separately by the SPLITS fractions, so every split keeps the same mix."""
    rng = random.Random(SEED)
    out: dict[str, list[str]] = {name: [] for name in SPLITS}
    for t in ("common", "repeated", "rare"):
        group = sorted(w for w in words if word_type(w) == t)
        rng.shuffle(group)
        n_val = round(len(group) * SPLITS["val"])
        n_test = round(len(group) * SPLITS["test"])
        out["val"] += group[:n_val]
        out["test"] += group[n_val : n_val + n_test]
        out["train"] += group[n_val + n_test :]
    return out


def main() -> None:
    words = sorted(set(WORD_LIST))
    splits = split_words(words)

    seen: set[str] = set()
    for name, ws in splits.items():
        assert not seen & set(ws), f"{name} shares words with another split"
        seen |= set(ws)
    assert seen == set(words), "every word must land in exactly one split"

    for name, ws in splits.items():
        path = HERE / f"{name}.jsonl"
        with open(path, "w") as f:
            for w in sorted(ws):
                f.write(json.dumps(row(w)) + "\n")
        counts = Counter(word_type(w) for w in ws)
        print(f"{name:<5} {len(ws):>3} words  {dict(sorted(counts.items()))}  -> {path.name}")


if __name__ == "__main__":
    main()
