"""CPU tests: the task, the board, a scripted team episode, and the controls' advantages."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import DP_RANK, Board, Problem, parse_answer, team_reward  # noqa: E402
from harness.task import INDIVIDUAL_REWARD, SHARED_REWARD, number_words, opening  # noqa: E402


def test_problem_is_deterministic_and_shared_across_team_sizes():
    a, b = Problem.make(7, seed=1, n=4), Problem.make(7, seed=2, n=8)
    assert a.numbers == b.numbers[:4]
    assert a.target == sorted(a.numbers)


def test_reward_eq1():
    assert team_reward(False, 0, 4, 9216) == 0.0
    assert team_reward(True, 0, 4, 9216) == 1.0
    assert team_reward(True, 4 * 9216, 4, 9216) == 0.75
    assert team_reward(True, 10**9, 4, 9216) == 0.75


def test_parse_answer_takes_last_valid_array():
    assert parse_answer("#### [1, 2]\n#### [3, 4, 5]") == [3, 4, 5]
    assert parse_answer("#### [1, true]") is None
    assert number_words(42) == "forty-two" and number_words(13) == "thirteen"


def test_individual_prompt_swaps_the_reward_text():
    shared = opening("agent_1", ["agent_2"], 2, 5)[0]["content"]
    own = opening("agent_1", ["agent_2"], 2, 5, individual=True)[0]["content"]
    assert SHARED_REWARD in shared and INDIVIDUAL_REWARD not in shared
    assert INDIVIDUAL_REWARD in own and SHARED_REWARD not in own


def test_board_wakes_idle_agents_and_ends_when_all_idle():
    async def scenario():
        board = Board(["a", "b"])
        idle_b = asyncio.create_task(board.idle("b", set()))
        await asyncio.sleep(0)
        board.post("a", "all", "hi")
        assert await idle_b is False  # woken by the message
        board.finish("a")
        assert await board.idle("b", {m.id for m in board.unread("b")}) is True  # nobody left to post

    asyncio.run(scenario())


def test_dp_rank_context_is_per_task():
    async def team(rank):
        DP_RANK.set(rank)
        await asyncio.sleep(0)
        return DP_RANK.get()

    async def both():
        return await asyncio.gather(team(0), team(2))

    assert asyncio.run(both()) == [0, 2]
    assert DP_RANK.get() is None
