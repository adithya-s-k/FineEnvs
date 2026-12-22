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

"""Replay parity: the Harbor swarm path must reward recorded Wide SEC episodes exactly like the OpenEnv-only path.

Each recorded team episode (trainer or eval trajectories: every agent's assistant replies with their tool
calls) is played call by call, in one deterministic order, through both paths:

- old: `widesec_openenv.environment.WideSecEnvironment`, one in-process session per agent on one team_id,
  every call through `step()` (MCP validation included), arguments coerced as `team_rollout` did, all
  submits at the end, the result from its barrier (`Team.finish`);
- new: a swarm `Team` with `WideSecWorld`, every call through the world host (JSON parsing, unknown tools,
  spawn), submits at the end, then `snapshot()` graded by `grade_snapshot.team_result` (the verifier's code).

Order: round-robin over the agents' replies; a spawned copy joins the rotation after the reply that started
it (the path's own spawn output names it, so a divergence there is itself a parity failure).

Both must give the same reward, F1, malformed count, per-agent leave-one-out credit and collaboration numbers.
The recorded reward is reported beside them; it matches when the recorded interleaving did not matter.

    WIDESEC_DB=/data/index/widesec.sqlite WIDESEC_TASKS_DIR=/data/tasks \\
        python parity.py --traj '/runs/widesec/*/rollout-step0/traj-dev/**/*.json' --out parity.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Awaitable, Callable

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "openenv"), str(HERE)]  # widesec, widesec_openenv, this folder

KEYS = ("reward", "f1", "precision", "recall", "malformed", "correct", "predicted", "gold", "balance", "overlap",
        "adherence")
SPAWNED = re.compile(r"\[spawned:(agent\d+)\]")


def replies_of(messages: list[dict]) -> list[list[tuple[str, object]]]:
    """An agent's replies as lists of (tool, raw arguments); submits are dropped (every agent submits at the end)."""
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            out.append([((tc.get("function") or {}).get("name", ""), (tc.get("function") or {}).get("arguments") or "{}")
                        for tc in m.get("tool_calls") or [] if (tc.get("function") or {}).get("name") != "submit"])
    return out


async def drive(traj: dict, first: list[str], play: Callable[[str, str, object], Awaitable[str]]) -> list[str]:
    """Play every recorded call in round-robin order; returns the agents in the order they joined."""
    replies = {a: replies_of(msgs) for a, msgs in traj["messages"].items()}
    started = list(first)
    pos = {a: 0 for a in replies}
    while True:
        moved = False
        for a in list(started):
            if pos.get(a, 0) >= len(replies.get(a, [])):
                continue
            for name, raw in replies[a][pos[a]]:
                out = await play(a, name, raw)
                if name == "spawn":
                    for child in SPAWNED.findall(out.split("\n")[0]):
                        if child not in started:
                            started.append(child)
            pos[a] += 1
            moved = True
        if not moved:
            return started


def load_tasks(split: str) -> dict[str, dict]:
    path = Path(os.environ.get("WIDESEC_TASKS_DIR", "/data/tasks")) / f"{split}.jsonl"
    return {t["id"]: t for t in map(json.loads, open(path))}


# -- old path: the OpenEnv-only environment ------------------------------------------------------------

def play_old(traj: dict) -> dict:
    from openenv.core.env_server.mcp_types import CallToolAction
    from widesec.agents import DESIGNS
    from widesec.env import tool_schemas
    from widesec_openenv.environment import WideSecEnvironment
    from widesec_openenv.team_rollout import _text, coerce_args

    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in tool_schemas(board=True, spawn=True)}
    design = traj["design"]
    d = DESIGNS[design]
    n = 1 if d.roles == "spawn" else d.n
    team_id = uuid.uuid4().hex
    envs: dict[str, WideSecEnvironment] = {}

    def join(agent: str) -> None:
        env = WideSecEnvironment()
        env.reset(split=traj["split"], task_id=traj["task_id"], team_id=team_id, agent=agent, n_agents=n,
                  design=design, max_tool_calls=40, prompt=traj.get("prompt") or "base")
        envs[agent] = env

    for i in range(n):
        join(f"agent{i + 1}")

    async def play(agent: str, name: str, raw: object) -> str:
        if agent not in envs:
            join(agent)
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(args, dict):
                raise ValueError
            args = coerce_args(args, schemas.get(name))
        except (json.JSONDecodeError, ValueError, TypeError):
            args = {"__malformed__": raw}  # what team_rollout sent for arguments that are not a JSON object
        obs = await asyncio.to_thread(envs[agent].step, CallToolAction(tool_name=name, arguments=args))
        return _text(obs)

    asyncio.run(drive(traj, [f"agent{i + 1}" for i in range(n)], play))
    open_envs = [e for e in envs.values() if not e.state.done]
    threads = [threading.Thread(target=lambda e=e: e.step(CallToolAction(tool_name="submit", arguments={})))
               for e in open_envs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return next(iter(envs.values())).team.finish()


# -- new path: swarm team + world + verifier -----------------------------------------------------------

class _Idle:
    """A member runtime that does nothing: the replay makes every call itself."""

    resumable = True

    async def run(self, member, prompt):
        from openenv.harbor.swarm import RunResult

        return RunResult(stop="no_tool")

    async def close(self):
        return None


async def play_new_async(traj: dict, task: dict) -> dict:
    from grade_snapshot import rebuild, team_result
    from teams import widesec_team

    from openenv.harbor.swarm import Team, load_team

    public = {k: task[k] for k in ("id", "request", "columns")} | {"tier": task.get("tier") or ""}
    cfg = widesec_team(traj["design"], prompt=traj.get("prompt") or "base", max_tool_calls=40)
    cfg = load_team(cfg, overrides={"worlds.widesec.kwargs.task": public})
    team = Team(cfg, "replay", runtime_factory=lambda m: _Idle())
    first = [m.name for m in await team.initial()]

    async def play(agent: str, name: str, raw: object) -> str:
        member = team.members.get(agent)
        if member is None:
            return f"[parity] {agent} was never started on this path"
        return (await team.call_tool(member, name, raw)).text

    await drive(traj, first, play)
    for m in list(team.members.values()):
        await team.call_tool(m, "submit", "{}")
    await team.cancel_all()
    snap = json.loads(json.dumps(team.hosts.snapshots()["widesec"], default=str))  # what the sandbox would read
    return team_result(rebuild(snap, task))


def compare(old: dict, new: dict) -> list[str]:
    diffs = [f"{k}: old {old.get(k)} new {new.get(k)}" for k in KEYS if abs(float(old.get(k, 0)) - float(new.get(k, 0))) > 1e-9]
    for a in sorted(set(old.get("per_agent", {})) | set(new.get("per_agent", {}))):
        o, n = old["per_agent"].get(a, {}), new["per_agent"].get(a, {})
        for k in ("loo", "found", "correct", "predicted", "posts", "filings"):
            if o.get(k) != n.get(k):
                diffs.append(f"{a}.{k}: old {o.get(k)} new {n.get(k)}")
    for k in ("spawns", "max_depth", "critical_path", "calls_used", "agents", "pool"):
        o, n = (old.get("spawn") or {}).get(k), (new.get("spawn") or {}).get(k)
        if o != n:
            diffs.append(f"spawn.{k}: old {o} new {n}")
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", nargs="+", required=True, help="trajectory JSON files or globs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/N: this process plays every N-th file starting at i")
    a = ap.parse_args()
    files = sorted({f for pat in a.traj for f in glob.glob(pat, recursive=True)})
    if a.limit:
        files = files[: a.limit]
    i0, n = map(int, a.shard.split("/"))
    files = files[i0::n]
    tasks: dict[str, dict[str, dict]] = {}
    n_ok = n_rec = 0
    with open(a.out, "w") as out:
        for i, f in enumerate(files):
            traj = json.load(open(f))
            split = traj.get("split") or "train"
            tasks.setdefault(split, load_tasks(split))
            task = tasks[split].get(traj["task_id"])
            row = {"file": f, "task_id": traj["task_id"], "design": traj["design"], "prompt": traj.get("prompt")}
            t0 = time.time()
            try:
                old = play_old(traj)
                new = asyncio.run(play_new_async(traj, task))
                diffs = compare(old, new)
                rec = (traj.get("team_result") or {}).get("reward")
                row.update(ok=not diffs, diffs=diffs, old={k: old[k] for k in KEYS}, new={k: new[k] for k in KEYS},
                           recorded_reward=rec, matches_recorded=rec is not None and abs(rec - new["reward"]) < 1e-9)
                n_ok += not diffs
                n_rec += bool(row["matches_recorded"])
            except Exception as exc:  # noqa: BLE001  a crash is a failed parity row, not a stopped run
                import traceback

                row.update(ok=False, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-2000:])
            row["wall_s"] = round(time.time() - t0, 2)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"[{i + 1}/{len(files)}] {row['task_id']} {row['design']}: "
                  f"{'OK' if row.get('ok') else 'DIFF'} {row.get('diffs') or row.get('error') or ''}", flush=True)
    print(f"parity {n_ok}/{len(files)} identical; {n_rec}/{len(files)} also equal the recorded reward")


if __name__ == "__main__":
    main()
