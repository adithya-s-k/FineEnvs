"""WideSearch (ByteDance Seed, arXiv 2508.07999): 200 table-filling tasks (100 en, 100 zh) over the open web.

- data: ByteDance-Seed/WideSearch (widesearch.jsonl + widesearch_gold/<id>.csv).
- tools: web search + page reading (`web.WebBackend`); the team fills one shared table whose columns are the task's
  required columns (header names as in the gold table); the final response is that table as a ```markdown block.
- score: the official evaluation (src/evaluation/{evaluation,metric_utils,data_loader}.py, MIT, vendored below):
  markdown parse, LLM primary-key alignment, per-column preprocess + metric (exact_match, number_near, date_near,
  url_match, llm_judge per column), inner join on the unique columns; item F1 (the headline), row F1, success rate.
  Judge: gpt-4.1-2025-04-14 as in the official config (its temperature is never sent, so the API default applies).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from copy import deepcopy
from io import StringIO
from pathlib import Path
from urllib.parse import urlparse

from .core import Backend
from .web import WEB_TIPS, WebBackend

REPO = "ByteDance-Seed/WideSearch"


# ---------------- vendored from ByteDance-Seed/WideSearch (MIT) ----------------

def norm_column(col: str) -> str:
    return col.strip().lower().replace(" ", "")


def extract_number(content):
    numbers = re.findall(r"[-+]?\d*\.\d+%?|[-+]?\d+\.?\d*%?", str(content).replace(",", ""))
    return numbers[0] if numbers else "NULL"


def norm_str(content):
    return str(content).lower().strip().replace(" ", "").replace("*", "")


def norm_date(content):
    import dateparser

    d = dateparser.parse(content, settings={"PREFER_DAY_OF_MONTH": "first"})
    return content if d is None else d.strftime("%Y-%m-%d")


PREPROCESS = {"extract_number": extract_number, "norm_str": norm_str, "norm_date": norm_date}


def exact_match(response: str, target: str):
    return (1.0 if response.lower() == target.lower() else 0.0), "exact"


def url_match(response: str, target: str):
    pat = re.compile(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+")
    r = {urlparse(u).netloc for u in pat.findall(response)}
    t = {urlparse(u).netloc for u in pat.findall(target)}
    return (1.0 if r == t else 0.0), "url"


def _num(s: str):
    try:
        return float(s.replace("%", "")) / 100.0 if "%" in s else float(s)
    except (ValueError, TypeError):
        return None


def number_near(response: str, target: str, criterion: float):
    r, t = _num(response), _num(target)
    if r is None or t is None:
        return (1.0 if r is None and t is None and response == target else 0.0), "number"
    return (1.0 if abs(r - t) <= abs(t) * criterion else 0.0), "number"


def date_near(response: str, target: str):
    import dateparser

    def p(x):
        try:
            return dateparser.parse(x, settings={"PREFER_DAY_OF_MONTH": "first"})
        except Exception:  # noqa: BLE001
            return None

    r, t = p(response), p(target)
    if r is None or t is None:
        return (1.0 if r is None and t is None else 0.0), "date"
    return (1.0 if abs((r - t).days) <= 31 else 0.0), "date"


METRICS = {"exact_match": exact_match, "url_match": url_match, "number_near": number_near, "date_near": date_near}

PRIMARY_KEY_PROMPT = """Your task is to align two vocabularies. The inputs are the vocabulary to be aligned and the reference vocabulary respectively. Note that you need to perform semantic alignment (not positional alignment). If two strings are exactly the same, they must correspond to each other. These two strings are supposed to represent the same entity, with differences only in the expression forms and formats.


The vocabulary to be aligned is as follows:
{response}

The reference vocabulary is as follows:
{reference}

The alignment rules are as follows:
List the values in the vocabulary to be aligned one by one. If there is a value in the reference vocabulary that has the same meaning as this value, `transform` should be represented as the value from the reference vocabulary; otherwise, `transform` should be represented as the original value from the vocabulary to be aligned.

Note that `origin` must be taken from the vocabulary to be aligned keeping the original format, and `transform` must be taken from the reference vocabulary. For example: Some words in the vocabulary to be aligned might be the words in the reference vocabulary with Markdown formatting added, keep the to be aligned format in `origin` and the reference format in `transform`.

For the `origin`, first find the `transform` that is the closest in meaning and then judge whether they correspond to each other. Those entities not correspond to each other could not output.

Please output the alignment results in the following format:
```json
{{
    "origin_str1": "transform_str1",
    "origin_str2": "transform_str2"
}}
```
"""

EVAL_COLUMN_PROMPT = """You are an expert in grading answers. Your task is to score the responses to a certain question. Below, you will be provided with a set of standard answers, a set of responses to be graded, and specific grading criteria.

Each answer and each response has an idx. Please score each pair of answers and responses in this set according to the following methods:
1. The scoring range is from 0 to 1. A score of 1 indicates a completely correct answer. For deduction items, please refer to the specific grading criteria section.
2. After reading the standard answers, responses to be graded, and grading criteria, please first analyze and judge them item by item according to the grading criteria.
3. The score can only be an integer of 0 or 1.
4. After the analysis and judgment, please provide the final scoring results. Each pair should have a score. Output in Markdown JSON format, as shown below:
```json
{{
    "idx_xxx": score,
    "idx_yyy": score,
    ...
}}
```

====== criterion-start ======
{criterion}
====== criterion-end ======

====== response-start ======
{response}
====== response-end ======

Now start scoring. Please make sure to analyze each item step by step before providing the final scoring results.

"""


def parse_markdown_json(completion: str):
    m = re.findall(r"```json\s*(\{.*?\})\s*```", completion or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m[-1])
    except Exception:  # noqa: BLE001
        return None


def extract_dataframe(response: str):
    """WideSearchResponse.extract_dataframe."""
    import pandas as pd

    md = re.findall(r"```markdown(.*?)```", response, re.DOTALL)
    if not md:
        pipes = [m.start() for m in re.finditer(r"\|", response)]
        if len(pipes) >= 4:
            start = response.rfind("\n", 0, pipes[0])
            start = 0 if start == -1 else start
            end = response.find("\n", pipes[-1])
            end = len(response) if end == -1 else end
            md = re.findall(r"((?:\|.*\n?)+)", response[start:end])
    if not md:
        return None
    lines = md[0].strip().split("\n")
    lines[0] = lines[0].replace(" ", "").lower()
    lines = [x.strip() for x in lines]
    keep = ["|".join(p.strip() for p in x.split("|")) for x in lines if not set(x.strip()).issubset(set("|- :")) and "|" in x]
    df = pd.read_csv(StringIO("\n".join(keep)), sep="|")
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


async def evaluate_single_query(evaluation: dict, answer_df, response: str, llm) -> dict:
    """`evaluation.evaluate_single_query` with an async `llm(prompt) -> str` in place of llm_completion."""
    import pandas as pd

    zero = {"score": 0.0, "precision_by_row": 0.0, "recall_by_row": 0.0, "f1_by_row": 0.0,
            "precision_by_item": 0.0, "recall_by_item": 0.0, "f1_by_item": 0.0}
    required, unique = evaluation["required"], evaluation["unique_columns"]
    answer_df = answer_df.copy()
    answer_df.columns = [norm_column(c) for c in answer_df.columns]
    response_df = extract_dataframe(response) if response else None
    if response_df is None:
        return {**zero, "msg": "response_df is None"}
    response_df.columns = [norm_column(c) for c in response_df.columns]
    if set(required) != set(response_df.columns):
        cmap = parse_markdown_json(await llm(PRIMARY_KEY_PROMPT.format(response=response_df.columns.tolist(), reference=required))) or {}
        response_df = response_df.rename(columns=cmap)
    if set(required) != set(response_df.columns):
        return {**zero, "msg": f"required_columns {required} != response_df {list(response_df.columns)}"}
    for col in required:
        try:
            at, rt = answer_df[col].dtype, response_df[col].dtype
        except Exception:  # noqa: BLE001
            at = rt = None
        if (rt == float and at == int) or (rt == int and at == float):
            if rt == int:
                response_df[col] = response_df[col].astype(float)
            elif at == int:
                answer_df[col] = answer_df[col].astype(float)
        answer_df[col] = answer_df[col].astype(str)
        response_df[col] = response_df[col].astype(str)
    response_df = response_df.drop_duplicates(subset=unique)
    answer_df = answer_df.drop_duplicates(subset=unique)
    for col in unique:
        item = evaluation["eval_pipeline"].get(col)
        if item is None:
            continue
        if "llm_judge" in item.get("metric", []) or "exact_match" in item.get("metric", []):
            pk = parse_markdown_json(await llm(PRIMARY_KEY_PROMPT.format(response=response_df[col].tolist(),
                                                                         reference=answer_df[col].tolist()))) or {}
            response_df[col + "_before_map"] = response_df[col]
            response_df[col] = response_df[col].apply(lambda x: pk.get(x, x))
    for col, item in evaluation["eval_pipeline"].items():
        for fn in item.get("preprocess", []):
            response_df[col] = response_df[col].apply(PREPROCESS[fn])
            answer_df[col] = answer_df[col].apply(PREPROCESS[fn])
    score = 0.0
    if answer_df.shape == response_df.shape:
        if answer_df.sort_values(by=required).reset_index(drop=True).equals(
                response_df.sort_values(by=required).reset_index(drop=True)):
            score = 1.0
    inner = pd.merge(answer_df, response_df, on=unique, how="inner", suffixes=("_query", "_response"))
    scores = pd.DataFrame(index=inner.index)
    for col in required:
        if col in unique:
            scores[f"{col}_exact_match"] = 1.0
            continue
        item = evaluation["eval_pipeline"][col]
        crit = item.get("criterion")
        for fn in item.get("metric", []):
            if fn != "llm_judge":
                vals = [METRICS[fn](r, t, crit)[0] if fn == "number_near" else METRICS[fn](r, t)[0]
                        for r, t in zip(inner[col + "_response"], inner[col + "_query"])]
            else:
                resp, tar = inner[col + "_response"].tolist(), inner[col + "_query"].tolist()
                if not resp:
                    vals = []
                else:
                    d = {f"idx_{i}": {"response": r, "target": t} for i, (r, t) in enumerate(zip(resp, tar))}
                    sd = parse_markdown_json(await llm(EVAL_COLUMN_PROMPT.format(criterion=crit, response=d)))
                    vals = [sd.get(f"idx_{i}", 0) for i in range(len(resp))] if sd is not None else [0] * len(resp)
            scores[f"{col}_{fn}"] = vals
    tp_row = scores.min(axis=1).sum() if len(scores.columns) else 0.0
    tp_item = scores.sum().sum()
    npred, ngt = len(response_df), len(answer_df)
    p_row = tp_row / npred if npred else 0.0
    r_row = tp_row / ngt if ngt else 0.0
    p_item = tp_item / (npred * len(required)) if npred else 0.0
    r_item = tp_item / (ngt * len(required)) if ngt else 0.0

    def f1(p, r):
        return 2 * p * r / (p + r) if p + r > 1e-9 else 0.0

    out = {"score": score, "precision_by_row": float(p_row), "recall_by_row": float(r_row), "f1_by_row": f1(p_row, r_row),
           "precision_by_item": float(p_item), "recall_by_item": float(r_item), "f1_by_item": f1(p_item, r_item),
           "msg": f"matched {len(inner)} of {ngt} gold rows, {npred} predicted"}
    if p_item == r_item == out["f1_by_item"] == 1.0 and p_row == r_row == out["f1_by_row"] == 1.0:
        out["score"] = 1.0
    return out


# ---------------- the adapter ----------------

class WideSearch:
    name = "widesearch"
    kind = "table"
    unit = "rows"
    note = ("You research on the open web with search, open_page and find_in_page. Build the answer as one table in the "
            "shared table tool; it is turned into the requested Markdown table when everyone has submitted.")
    tool_tips = WEB_TIPS
    context_tips = """- Your context is limited (about 28,000 tokens) and every tool result stays in it. find_in_page returns a few lines; open_page and search return long pages, so use them sparingly and never read the same page twice.
- Write each value with set_cells the moment you read it: cells already written count even if you run out of context later.
- Once half your calls are used, stop looking for new rows and finish the ones you have."""

    def __init__(self, data: str = "", lang: str = "all", judge: str = "gpt-4.1", cache: str = "", tasks: list | None = None,
                 backend=None):
        self.data_dir, self.lang, self.judge_name, self.cache = data, lang, judge, cache
        self._tasks, self._backend, self._judge = tasks, backend, None

    def _download(self) -> Path:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(REPO, repo_type="dataset", local_dir=self.data_dir or None))

    def load(self, split: str = "", limit: int = 0, sample: bool = False, seed: int = 0) -> list[dict]:
        import pandas as pd

        if self._tasks is None:
            root = Path(self.data_dir) if self.data_dir and (Path(self.data_dir) / "widesearch.jsonl").exists() else self._download()
            tasks = []
            for line in open(root / "widesearch.jsonl"):
                r = json.loads(line)
                ev = json.loads(r["evaluation"]) if isinstance(r["evaluation"], str) else r["evaluation"]
                gold = pd.read_csv(root / "widesearch_gold" / f"{r['instance_id']}.csv", encoding="utf-8-sig")
                header = [c.strip() for c in gold.columns]
                cols = [c for c in header if norm_column(c) in ev["required"]]
                gold.columns = header
                tasks.append({"id": r["instance_id"], "language": r["language"], "query": r["query"], "evaluation": ev,
                              "columns": cols, "gold_csv": gold[cols].to_csv(index=False)})
            self._tasks = tasks
        tasks = [t for t in self._tasks if self.lang in ("all", t["language"])]
        if split:
            tasks = [t for t in tasks if t["language"] == split]
        if sample and limit:
            tasks = random.Random(seed).sample(tasks, min(limit, len(tasks)))
        elif limit:
            tasks = tasks[:limit]
        return tasks

    def tier(self, task):
        return task["language"]

    def columns(self, task):
        return task["columns"]

    def columns_help(self, task):
        keys = [c for c in task["columns"] if norm_column(c) in task["evaluation"]["unique_columns"]]
        return ("Columns to fill (use these names in set_cells, exactly):\n" + "\n".join(f"- {c}" for c in task["columns"])
                + f"\nKey columns (they identify a row; fill them in every row): {', '.join(keys)}")

    def question(self, task):
        return task["query"]

    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = WebBackend(self.cache)
        return self._backend

    def rules(self, turns) -> str:
        return f"""How to answer:
- Build the table with set_cells: one row per entity the request asks for, one cell per column, including the key columns. Name the row by its key values (e.g. "Arts & Humanities / Harvard University").
- Use what you read on the web; follow the request's formats (names, numerals, units). Leave a cell empty rather than guess, but do not leave rows out: missing rows and cells lower the score.
- You have {turns} tool calls for searching, reading and the board; set_cells and submit do not count against them. Write cells as you find values, and call submit when you are done."""

    def user_prompt(self, task) -> str:
        return f"Request:\n{task['query']}\n\n{self.columns_help(task)}"

    def response(self, task, ep) -> str:
        cols = task["columns"]
        keys = [c for c in cols if norm_column(c) in task["evaluation"]["unique_columns"]]

        def cell(v):
            return " ".join(str(v).replace("|", "/").split())

        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in ep.table():
            if len(keys) == 1 and keys[0] not in r:  # a single key left empty: the row's own label is its key
                r = {**r, keys[0]: r["_label"]}
            lines.append("| " + " | ".join(cell(r.get(c, "")) for c in cols) + " |")
        return "```markdown\n" + "\n".join(lines) + "\n```"

    async def score(self, task, ep) -> dict:
        import pandas as pd

        from .judge import Judge

        if self._judge is None:
            self._judge = Judge(self.judge_name, max_tokens=10240)
        resp = self.response(task, ep) if ep.table() else ""
        gold = pd.read_csv(StringIO(task["gold_csv"]))
        try:
            r = await evaluate_single_query(deepcopy(task["evaluation"]), gold, resp, self._judge)
        except Exception as e:  # noqa: BLE001  (the official code returns zeros on evaluator errors)
            r = {"score": 0.0, "f1_by_item": 0.0, "f1_by_row": 0.0, "precision_by_item": 0.0, "recall_by_item": 0.0,
                 "msg": f"evaluator error: {e!r}"[:500]}
        return {"score": r["f1_by_item"], "m_item_f1": r["f1_by_item"], "m_row_f1": r.get("f1_by_row", 0.0),
                "m_success": r["score"], "m_item_precision": r.get("precision_by_item", 0.0),
                "m_item_recall": r.get("recall_by_item", 0.0), "m_rows": len(ep.table()),
                "judge": r.get("msg", "")[:1000]}
