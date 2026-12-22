"""The training loop's advantages for the three learners (needs TRL; runs in the HF Job's install step)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
train = pytest.importorskip("train", reason="TRL is not installed")


def _group(infos, rewards, rows_per_team):
    seqs, ids = [], []
    for k, info in enumerate(infos):
        rid = f"r{k}"
        rows = []
        for agent in range(rows_per_team):
            prompt = info["prompts"][agent]
            rows.append(SimpleNamespace(rollout_id=rid, input_ids=prompt + [9, 9, 9]))
        seqs.append(rows)
        ids.append([1] * (10 * (k + 1)))
    return SimpleNamespace(completions_sequences=seqs, completions_ids=ids, rewards=np.array(rewards, dtype=float))


def _infos(team_rewards, agent_rewards, successes):
    return [
        {"reward": r, "success": s, "agent_rewards": ar, "prompts": [[100 + k, a] for a in range(len(ar))]}
        for k, (r, ar, s) in enumerate(zip(team_rewards, agent_rewards, successes))
    ]


def _loop(mode, infos):
    loop = SimpleNamespace(config=SimpleNamespace(team_mode=mode), _info={f"r{k}": i for k, i in enumerate(infos)})
    loop._rollout_ids = lambda g: train.TeamRolloutLoop._rollout_ids(loop, g)
    return loop


def test_team_advantage_standardized_then_per_token():
    infos = _infos([1.0, 0.0], [[1, 1], [0, 0]], [1.0, 0.0])
    group = _group(infos, [1.0000003, 0.0000001], 2)
    adv = train.TeamRolloutLoop.compute_advantages(_loop("team", infos), group)
    assert adv[0] == pytest.approx(1.0 / 10, rel=1e-6) and adv[1] == pytest.approx(-1.0 / 20, rel=1e-6)


def test_uniform_group_gets_zero_advantage_despite_jitter():
    infos = _infos([0.0, 0.0], [[0, 0], [0, 0]], [0.0, 0.0])
    group = _group(infos, [3e-7, 8e-7], 2)
    adv = train.TeamRolloutLoop.compute_advantages(_loop("team", infos), group)
    assert np.all(adv == 0)


def test_sft_weight_is_success_over_tokens():
    infos = _infos([0.9, 0.0], [[1, 1], [0, 0]], [1.0, 0.0])
    group = _group(infos, [0.9, 0.0], 2)
    adv = train.TeamRolloutLoop.compute_advantages(_loop("sft", infos), group)
    assert list(adv) == [pytest.approx(0.1), 0.0]


def test_individual_advantages_follow_each_rows_agent():
    infos = _infos([0.9, 0.0], [[0.9, 0.0], [0.0, 0.0]], [1.0, 0.0])
    group = _group(infos, [0.9, 0.0], 2)
    rids = ["r0", "r1"]
    out = train.individual_advantages(rids, group.completions_sequences, [10, 20], {f"r{k}": i for k, i in enumerate(infos)})
    pool = np.array([0.9, 0.0, 0.0, 0.0])
    z = (pool - pool.mean()) / (pool.std() + 1e-8)
    assert out == pytest.approx([z[0] / 10, z[1] / 10, z[2] / 20, z[3] / 20])


def test_individual_row_without_agent_raises():
    infos = _infos([0.9], [[0.9, 0.0]], [1.0])
    bad = [[SimpleNamespace(rollout_id="r0", input_ids=[1, 2, 3])]]
    with pytest.raises(RuntimeError):
        train.individual_advantages(["r0"], bad, [10], {"r0": infos[0]})
