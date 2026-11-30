"""Refit the per-editor action budget (designgym.core.budget.COEF) from scripted-expert GUI traces.

    python scripts/fit_budget.py path/to/*/cua.jsonl [--min-reward 0.98]

Each input line is one cua-v1 trace. Its `meta` gives the editor (`skin`), the actions the expert spent
(`actions`) and the element count (`n_elements`). The text / non-text split comes from the expert's opening plan,
which the recorder writes as "Layers from the back: 8 pictures (...) and 2 texts (...)". Traces whose counts do not add
up to `n_elements` are skipped. The script prints the fit per editor (actions = base + per_image * non-text +
per_text * text), the spread of actual / predicted (pick the buffer from p95 / p99), and a COEF block to paste
into core/budget.py.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import numpy as np

COUNT = re.compile(r"(\d+) (picture|text|shape)s?\b")


def rows(paths: list[str], min_reward: float):
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                m = r.get("meta") or {}
                if m.get("surface", "gui") != "gui" or not m.get("actions") or (m.get("reward") or 0) < min_reward:
                    continue
                plan = next((x.get("content") or "" for x in r.get("messages", []) if x.get("role") == "assistant"),
                            "")
                counts = defaultdict(int)
                for n, kind in COUNT.findall(plan[:400]):
                    counts[kind] += int(n)
                texts, others = counts["text"], counts["picture"] + counts["shape"]
                if texts + others != m.get("n_elements"):
                    continue
                yield m["skin"], others, texts, m["actions"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", nargs="+", help="cua-v1 JSONL files")
    ap.add_argument("--min-reward", type=float, default=0.98, help="only traces at least this good (kept)")
    a = ap.parse_args()
    by_skin: dict[str, list] = defaultdict(list)
    for skin, others, texts, actions in rows(a.traces, a.min_reward):
        by_skin[skin].append((others, texts, actions))
    coef = {}
    print(f"{'skin':18s} {'n':>5s} {'base':>6s} {'image':>6s} {'text':>6s} {'p50':>5s} {'p95':>5s} {'p99':>5s}")
    for skin, data in sorted(by_skin.items()):
        x = np.array(data, dtype=float)
        design = np.c_[np.ones(len(x)), x[:, 0], x[:, 1]]
        c = np.linalg.lstsq(design, x[:, 2], rcond=None)[0]
        ratio = x[:, 2] / (design @ c)
        coef[skin] = tuple(round(float(v), 1) for v in c)
        print(f"{skin:18s} {len(x):5d} {c[0]:6.1f} {c[1]:6.1f} {c[2]:6.1f} "
              f"{np.quantile(ratio, .5):5.2f} {np.quantile(ratio, .95):5.2f} {np.quantile(ratio, .99):5.2f}")
    print("\nCOEF = {")
    for skin, c in coef.items():
        print(f'    "{skin}": {c},')
    print("}")


if __name__ == "__main__":
    main()
