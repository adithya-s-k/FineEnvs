"""TeamBatcher: exactly the requested teams per update, in exactly the trainer's micro-batch count (needs TRL)."""

import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
train = pytest.importorskip("train", reason="TRL is not installed")


class Source:
    """Stands in for TRL's RolloutQueueDataset: groups arrive whole, one after another."""

    def __init__(self, rows_per_group, lengths):
        self.rows_per_group, self.lengths = rows_per_group, lengths
        self.max_staleness, self.lookahead_tokens = 4, 0

    def __iter__(self):
        rng = np.random.default_rng(0)
        for group in itertools.count():
            for row in range(self.rows_per_group):
                n = int(rng.choice(self.lengths))
                ids = np.concatenate([[group, row], rng.integers(10, 1000, n - 2)]).astype(np.int64)
                yield {"input_ids": ids, "completion_mask": np.ones(n, dtype=np.int64), "group_id": group}


def _updates(batcher, n_updates):
    stream = iter(batcher)
    return [[next(stream) for _ in range(batcher.micro_batches)] for _ in range(n_updates)]


@pytest.mark.parametrize("lengths", [[300, 900], [2000, 6000]])
def test_every_update_has_exact_groups_and_microbatches(lengths):
    metrics = defaultdict(list)
    batcher = train.TeamBatcher(Source(36, lengths), 1, 40960, metrics, groups=4, group_size=8, micro_batches=40)
    seen = []
    for update in _updates(batcher, 3):
        assert len(update) == 40
        samples = [s for rows in update for row in rows for s in row.samples]
        assert all(row.samples for rows in update for row in rows)
        assert all(len(row.tokens) <= 40960 for rows in update for row in rows)
        groups = {s["group_id"] for s in samples}
        assert len(groups) == 4 and len(samples) == 4 * 36
        seen.append(sorted(groups))
    assert seen == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]  # the held sample opens the next update
    assert metrics["team/update_teams"][:2] == [32.0, 32.0]
    assert sum(metrics["team/overflow_samples"]) == 0
    assert batcher.dataset.lookahead_tokens > 0


def test_overflow_is_dropped_and_counted():
    metrics = defaultdict(list)
    batcher = train.TeamBatcher(Source(8, [30000]), 1, 40960, metrics, groups=2, group_size=8, micro_batches=10)
    update = _updates(batcher, 1)[0]
    assert len(update) == 10
    assert metrics["team/overflow_samples"][0] == 6  # 16 samples of 30k tokens, one per micro-batch
