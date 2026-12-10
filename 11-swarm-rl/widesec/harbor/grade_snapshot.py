# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The Wide SEC verifier: grade the team's world snapshot against the gold table, once.

Runs inside the task sandbox (`tests/test.sh`), with the `widesec` grading code copied into `tests/`. It
rebuilds the team's `Episode` from `/logs/agent/team/world-widesec.json` over an offline library (the cited
chunks and resolved names the world recorded) and computes exactly what `WideSecEnvironment`'s
`Team.finish()` computed: reward = cell F1 - 0.1 if any call was malformed, per-agent leave-one-out credit,
and the collaboration and spawn statistics, flattened into `/logs/verifier/reward.json`.

    python3 grade_snapshot.py --snapshot world-widesec.json --task task.json --out reward.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from widesec.env import BoardMsg, Episode
from widesec.grader import Cell, Row


class _Resolver:
    def __init__(self, resolve: dict[str, Any]) -> None:
        self.map = resolve
        self.names: dict = {}

    def resolve(self, name: str) -> Any:
        return self.map.get(name)


class OfflineLibrary:
    """The two library calls grading makes, answered from what the world recorded."""

    def __init__(self, chunks: dict[str, Any], resolve: dict[str, Any]) -> None:
        self.chunks = chunks
        self.resolver = _Resolver(resolve)

    def chunk_lookup(self, chunk_id: str, window: int = 1):
        hit = self.chunks.get(chunk_id)
        return tuple(hit) if hit else None


def _cell(d: dict | None) -> Cell | None:
    return None if d is None else Cell(d["value"], d.get("chunk_id"), d.get("agent", ""))


def rebuild(snap: dict[str, Any], task: dict[str, Any]) -> Episode:
    lib = OfflineLibrary(snap["chunks"], snap.get("resolve", {}))
    ep = Episode(task, lib, snap["agents"], board=snap["board"], verifiers=frozenset(snap["verifiers"]),
                 workers=tuple(snap["workers"]), spawn_pool=snap["spawn_pool"])
    ep.rows = [Row(r["label"], r["cik"], {c: _cell(x) for c, x in r["cells"].items()}) for r in snap["rows"]]
    ep.history = {id(row): {c: [(who, _cell(x)) for who, x in entries] for c, entries in h.items()}
                  for row, h in zip(ep.rows, snap["history"])}
    ep.seen = set(snap["seen"])
    ep.seen_full = set(snap["seen_full"])
    ep.seen_by = {a: set(v) for a, v in snap["seen_by"].items()}
    ep.msgs = [BoardMsg(m["i"], m["sender"], m["text"]) for m in snap["msgs"]]
    ep.submitted = set(snap["submitted"])
    ep.log = snap["log"]
    ep.malformed = snap["malformed"]
    ep.budget, ep.used, ep.depth, ep.start_at = snap["budget"], snap["used"], snap["depth"], snap["start_at"]
    ep.assigned = {a: {int(k) if t == "int" else k for t, k in ks} for a, ks in snap["assigned"].items()}
    ep.spawns = snap["spawns"]
    ep.closed = True
    return ep


def team_result(ep: Episode) -> dict[str, Any]:
    """`WideSecEnvironment`'s `Team.finish()`, minus the timeout flag (the runtime reports that)."""
    g = ep.grade()
    per_agent = {a: {"correct": 0, "predicted": 0} for a in ep.agents}
    for pc in g.per_cell:
        if pc.get("agent") in per_agent:
            per_agent[pc["agent"]]["predicted"] += 1
            per_agent[pc["agent"]]["correct"] += int(pc["ok"])
    contrib = ep.contributions(g.per_cell)
    loo = ep.leave_one_out(g.f1)
    for a, pa in per_agent.items():
        pa.update(found=contrib["found"].get(a, 0), posts=contrib["posts"].get(a, 0),
                  filings=contrib["filings"].get(a, 0), loo=loo.get(a, 0.0))
    result = {"reward": g.f1 - (0.1 if ep.malformed else 0.0), "f1": g.f1, "precision": g.precision,
              "recall": g.recall, "table_success": g.table_success, "malformed": ep.malformed,
              "correct": g.correct, "predicted": g.predicted, "gold": g.gold, "submitted": sorted(ep.submitted),
              "per_agent": per_agent, "balance": contrib["balance"], "overlap": contrib["overlap"],
              "adherence": contrib["adherence"]}
    if ep.spawn_pool:
        result["spawn"] = {**ep.spawn_stats(), "alloc": ep.allocation(g.per_cell)}
    return result


def flat_rewards(result: dict[str, Any]) -> dict[str, float]:
    """Harbor's reward dict: finite numbers only. `credit/<agent>` is the leave-one-out credit."""
    out: dict[str, float] = {}
    for k in ("reward", "f1", "precision", "recall", "table_success", "malformed", "correct", "predicted", "gold",
              "balance", "overlap", "adherence"):
        out[k] = float(result[k])
    for a, pa in result["per_agent"].items():
        out[f"credit/{a}"] = float(pa["loo"])
        out[f"found/{a}"] = float(pa["found"])
    for k, v in (result.get("spawn") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"spawn/{k}"] = float(v)
    for k, v in ((result.get("spawn") or {}).get("alloc") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"alloc/{k}"] = float(v)
    return {k: v for k, v in out.items() if math.isfinite(v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="/logs/agent/team/world-widesec.json")
    ap.add_argument("--task", default=str(Path(__file__).with_name("task.json")))
    ap.add_argument("--out", default="/logs/verifier/reward.json")
    ap.add_argument("--detail", default="/logs/verifier/team_result.json")
    a = ap.parse_args()
    snap = json.loads(Path(a.snapshot).read_text())
    task = json.loads(Path(a.task).read_text())
    if snap["task_id"] != task["id"]:
        raise SystemExit(f"snapshot is for {snap['task_id']}, task is {task['id']}")
    result = team_result(rebuild(snap, task))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(flat_rewards(result)))
    Path(a.detail).write_text(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
