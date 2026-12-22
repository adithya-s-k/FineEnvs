"""FinSearchComp (ByteDance Seed, arXiv 2509.13160): financial search questions, T2 + T3 only.

- data: ByteSeedXpert/FinSearchComp (finsearchcomp_data.json, 635 records). T1 "time-sensitive data fetching"
  (244: "latest NVDA price") is left out: its shipped gold is a 2025-08-14 snapshot and the paper grades it against
  prices fetched on the day of the run, so it cannot be graded fairly now. T2 simple historical lookup (219) and
  T3 complex historical investigation (172) have static answers; later papers report T2/T3 the same way.
- tools: web search + page reading (`web.WebBackend`); one shared answer (set_answer).
- score: each record's own judge system prompt and template (the paper's Appendix C), binary, parsed from
  {"answer_score": n} (the repo's eval.py parser is broken, issue #2, so this parser is our own). The paper does not
  name its judge model; we use gpt-4.1.
"""

from __future__ import annotations

import json
import random
import re

from .core import Backend
from .web import WEB_TIPS, WebBackend

REPO = "ByteSeedXpert/FinSearchComp"


def parse_score(text: str) -> int | None:
    m = re.findall(r'"?answer_score"?\s*[:：]\s*"?(\d)', text or "")
    return int(m[-1]) if m else None


class FinSearchComp:
    name = "finsearchcomp"
    kind = "answer"
    unit = "leads"
    note = ("You research on the open web with search, open_page and find_in_page. Questions are about markets, "
            "companies and macroeconomic statistics; prefer official sources (filings, exchanges, statistics bureaus, "
            "central banks).")
    tool_tips = WEB_TIPS
    context_tips = """- Your context is limited (about 28,000 tokens) and every tool result stays in it. find_in_page returns a few lines; open_page and search return long pages, so use them sparingly and never read the same page twice.
- Store a candidate with set_answer as soon as you have one: a stored answer counts even if you run out of context later; replace it if you find a better one.
- Once half your calls are used, stop opening new lines of inquiry and confirm the best answer you have."""

    def __init__(self, data: str = "", tasks_filter: str = "T2,T3", judge: str = "gpt-4.1", cache: str = "",
                 tasks: list | None = None, backend=None):
        self.data_path, self.keep, self.judge_name, self.cache = data, tasks_filter.split(","), judge, cache
        self._tasks, self._backend, self._judge = tasks, backend, None

    def load(self, split: str = "", limit: int = 0, sample: bool = False, seed: int = 0) -> list[dict]:
        if self._tasks is None:
            path = self.data_path
            if not path:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(REPO, "finsearchcomp_data.json", repo_type="dataset")
            recs = json.load(open(path))
            tasks = []
            for r in recs:
                t = r["prompt_id"][1:3]
                if t not in self.keep:
                    continue
                region = "global" if "(Global)" in r["label"] else "china"
                tasks.append({"id": r["prompt_id"], "task": t, "region": region, "prompt": r["prompt"],
                              "reference": r.get("response_reference") or r.get("response_reference_translate", ""),
                              "judge_system": r["judge_system_prompt"], "judge_template": r["judge_prompt_template"]})
            self._tasks = tasks
        tasks = self._tasks
        if split:  # e.g. "global", "china", "T2", "T3", "global-T3"
            tasks = [t for t in tasks if all(p in (t["region"], t["task"]) for p in split.split("-"))]
        if sample and limit:
            tasks = random.Random(seed).sample(tasks, min(limit, len(tasks)))
        elif limit:
            tasks = tasks[:limit]
        return tasks

    def tier(self, task):
        return f"{task['task']}-{task['region']}"

    def columns(self, task):
        return []

    def question(self, task):
        return task["prompt"]

    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = WebBackend(self.cache)
        return self._backend

    def rules(self, turns) -> str:
        return f"""How to answer:
- Answer the question by searching the web; use what you read, and compute carefully when the question asks for a calculation.
- Store the answer with set_answer: the final answer with its unit and the precision the question asks for (every part, if it has several), a short explanation with the sources (URLs), and your confidence.
- You have {turns} tool calls for searching, reading and the board; set_answer and submit do not count against them. Call submit when you are done."""

    def user_prompt(self, task) -> str:
        return f"Question: {task['prompt']}"

    async def score(self, task, ep) -> dict:
        from .judge import Judge

        if self._judge is None:
            self._judge = Judge(self.judge_name)
        a = ep.answer
        resp = f"{a['answer']}\n\n{a.get('explanation', '')}".strip() if a else (getattr(ep, "final_text", "") or "")
        if resp:
            user = task["judge_template"].replace("{prompt}", task["prompt"]).replace(
                "{response_reference}", task["reference"]).replace("{response}", resp)
            raw = await self._judge(user, system=task["judge_system"])
            s = parse_score(raw)
        else:
            raw, s = "", 0
        return {"score": float(s == 1), "m_accuracy": float(s == 1), "m_answered": float(bool(resp)),
                "judge_parse_error": s is None, "judge": raw[-1500:]}
