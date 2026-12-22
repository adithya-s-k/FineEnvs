"""SingletonBatcher (needs TRL and the s3 trainer): every row holds one sample; exact micro-batch count."""

import sys
from collections import defaultdict
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("trl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "s3"))
train = pytest.importorskip("widesec.train.train")


class Source:
    def __init__(self, rows_per_group, n):
        self.rows_per_group, self.n = rows_per_group, n
        self.max_staleness, self.lookahead_tokens = 4, 0

    def __iter__(self):
        rng = np.random.default_rng(0)
        g = 0
        while True:
            for r in range(self.rows_per_group):
                k = int(rng.integers(200, 900))
                yield {"input_ids": np.arange(k) + g * 10000 + r * 1000, "completion_mask": np.ones(k, dtype=np.int64),
                       "group_id": g, "advantage": 1.0}
            g += 1


@pytest.mark.parametrize("rows_per_group,micro", [(16, 32), (14, 32), (17, 32)])
def test_one_sample_per_row(rows_per_group, micro):
    m = defaultdict(list)
    b = train.SingletonBatcher(Source(rows_per_group, 0), 1, 40960, m, groups=2, group_size=8, micro_batches=micro)
    it = iter(b)
    update = [next(it) for _ in range(micro)]
    assert all(len(rows) == 1 and len(rows[0].samples) == 1 for rows in update)
    real = [rows[0].samples[0] for rows in update if rows[0].samples[0]["advantage"] != 0.0]
    assert len(real) == min(2 * rows_per_group, micro)
    assert {s["group_id"] for s in real} == {0, 1}
