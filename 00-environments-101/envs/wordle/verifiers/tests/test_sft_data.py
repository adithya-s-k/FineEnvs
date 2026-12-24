"""The SFT games are true, all share one prompt, and never show the model a held-out word."""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import generate_sft_data as g  # noqa: E402

GAMES = g.build(games=150, val_games_per_word=1, seed=1)


def _text(row):
    return " ".join(m.get("reasoning_content", "") + " " + m["content"] for m in row["messages"] if m["role"] != "system")


def test_clues_agree_with_the_game():
    """A word breaks no clue exactly when the game would have given the same feedback for it."""
    vocabulary, _ = g.words_by_split()
    rng = random.Random(0)
    odd = ["eerie", "geese", "mamma", "level", "sassy", "allay"]  # many repeated letters
    for _ in range(300):
        answer = rng.choice(vocabulary + odd * 20)
        history = [(w, g.feedback(w, answer)) for w in rng.sample(vocabulary + odd * 20, rng.randint(1, 4))]
        clues = g.Clues(history)
        assert not clues.problems(answer)
        for w in rng.sample(vocabulary, 100) + odd:
            assert (not clues.problems(w)) == all(g.feedback(x, w) == f for x, f in history), (answer, history, w)


def test_every_guess_fits_all_earlier_feedback_and_the_game_is_won():
    for row in GAMES["train"] + GAMES["val"]:
        guesses = [m["tool_calls"][0]["function"]["arguments"]["word"] for m in row["messages"] if m.get("tool_calls")]
        assert guesses[-1] == row["answer"] and len(guesses) <= 6
        for i, w in enumerate(guesses):
            assert not g.Clues([(x, g.feedback(x, row["answer"])) for x in guesses[:i]]).problems(w)
        assert "tool_calls" not in row["messages"][-1]


def test_held_out_words_never_appear():
    _, splits = g.words_by_split()
    for split, hidden in (("train", splits["val"] | splits["test"]), ("val", splits["test"])):
        for row in GAMES[split]:
            # Skip the task prompt; read the words the solver and the game wrote.
            text = _text({"messages": row["messages"][2:]}).lower()
            assert not hidden & set(re.findall(r"[a-z]{5}", re.sub(r"\b(\w)-(\w)-(\w)-(\w)-(\w)\b", r"\1\2\3\4\5", text)))


def test_every_game_starts_with_the_dataset_prompt():
    prompt = g.load_rows("train")[0]["prompt"]
    assert all(r["prompt"] == prompt for s in ("train", "val") for r in g.load_rows(s))
    assert all(row["messages"][:2] == prompt for rows in GAMES.values() for row in rows)
