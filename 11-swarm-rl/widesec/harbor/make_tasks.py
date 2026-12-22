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

"""Wide SEC task specs (`tasks.jsonl`) -> Harbor task directories.

Each task is a normal Harbor task:

    <id>/task.toml          [metadata.widesec]: the public spec the world reads (id, tier, request, columns)
    <id>/instruction.md     the request as the agents see it
    <id>/tests/test.sh      runs grade_snapshot.py on the team's world snapshot
    <id>/tests/task.json    the full spec with the gold table (copied into the sandbox only to grade)
    <id>/tests/widesec/     the grading code, copied from --widesec-src so it is the library's own

The sandbox is a stock `python:3.12-slim` image: nothing is built, and the 10 GB index stays with the world.

    python make_tasks.py --tasks ../bench/v1/tasks.jsonl --out tasks/bench-v1
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRADING_FILES = ("__init__.py", "env.py", "grader.py", "numbers.py", "columns.py")


def toml_str(s: str) -> str:
    return json.dumps(s)  # a TOML basic string accepts JSON's escapes


def write_task(task: dict, out: Path, src: Path, image: str) -> Path:
    sys.path.insert(0, str(src.parent))
    from widesec.agents import user_prompt

    d = out / task["id"]
    (d / "tests" / "widesec").mkdir(parents=True, exist_ok=True)
    public = {"id": task["id"], "tier": task.get("tier") or "", "request": task["request"], "columns": task["columns"]}
    lines = ['schema_version = "1.4"', "", "[metadata.widesec]"]
    for k, v in public.items():
        lines.append(f"{k} = {json.dumps(v) if isinstance(v, list) else toml_str(str(v))}")
    lines += ["", "[agent]", "timeout_sec = 3600.0", "", "[verifier]", "timeout_sec = 120.0", "",
              "[environment]", f"docker_image = {toml_str(image)}", "cpus = 1", "memory_mb = 1024", ""]
    (d / "task.toml").write_text("\n".join(lines))
    (d / "instruction.md").write_text(user_prompt(task) + "\n")
    (d / "tests" / "task.json").write_text(json.dumps(task))
    (d / "tests" / "test.sh").write_text("#!/bin/bash\nset -e\ncd /tests && python3 grade_snapshot.py\n")
    (d / "tests" / "test.sh").chmod(0o755)
    shutil.copy(HERE / "grade_snapshot.py", d / "tests" / "grade_snapshot.py")
    for f in GRADING_FILES:
        shutil.copy(src / f, d / "tests" / "widesec" / f)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="Wide SEC tasks.jsonl (with gold rows)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--widesec-src", default=str(HERE.parent / "widesec"),
                    help="the widesec package directory (default: ../widesec, next to this folder)")
    ap.add_argument("--image", default="python:3.12-slim")
    ap.add_argument("--ids", nargs="*", help="only these task ids")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    src = Path(a.widesec_src).resolve()
    if not (src / "grader.py").exists():
        raise SystemExit(f"{src} is not the widesec package directory (no grader.py)")
    tasks = [json.loads(line) for line in open(a.tasks)]
    if a.ids:
        tasks = [t for t in tasks if t["id"] in set(a.ids)]
    if a.limit:
        tasks = tasks[: a.limit]
    out = Path(a.out)
    for t in tasks:
        write_task(t, out, src, a.image)
    print(f"wrote {len(tasks)} tasks to {out}")


if __name__ == "__main__":
    main()
