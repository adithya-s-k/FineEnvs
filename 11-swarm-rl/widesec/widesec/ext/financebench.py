"""FinanceBench (Patronus AI, arXiv 2311.11944): 150 open-source questions over 361 SEC filings and earnings documents
(10-K, 10-Q, 8-K, earnings reports; 32 companies, 2015-2023).

Ported as the paper's "shared store" setting, the one where search matters (GPT-4-Turbo RAG: 19%, against 79-85% when
the right filing is pasted in): every page of every document in one index, the agent must find the filing and the page.
- corpus: the repo's PDFs, one entry per page (PyMuPDF, 0-indexed like the gold evidence pages), id "<doc>_p<page>",
  text prefixed with the document name and page; Pyserini BM25 (defaults), built inside the Job.
- tools: search (top 5 pages, each cut to its first 512 Qwen3-0.6B tokens, as BrowseComp-Plus) and read_page (one page
  in full).
- answer: one shared answer (set_answer), or the final message.
- score: the paper graded by hand (correct / incorrect / refusal) and published no judge. We use a binary gpt-4.1 judge
  (`JUDGE`) checked against the paper's 2,400 human labels (`validate-judge`); refusals count as wrong, as in the paper.
  Also: evidence page and document recall over the pages the team was shown.

    python -m widesec.ext.financebench prep --out /workspace/local/fb            # PDFs -> pages -> BM25 index
    python -m widesec.ext.financebench validate-judge --n 300                     # judge vs human labels
"""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
from pathlib import Path

from .browsecomp_plus import parse_judge
from .core import Backend, clip

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main/{}"

JUDGE = """You are grading an answer to a question about a company's financial filings, against a reference answer written by a financial analyst.

[question]: {question}

[reference answer]: {answer}

[reference justification]: {justification}

[response]: {response}

Grading rules:
- The response is correct if its final answer agrees with the reference answer. Numbers may differ by rounding or by up to 1% relative, and may be written in another unit or scale if they denote the same value (for example $1.2 billion and 1,200 million, or 12.5% and 0.125).
- For questions that ask for an explanation, a judgement or a yes/no, the response is correct if it reaches the same conclusion and states the key facts of the reference without contradicting it. Extra correct detail is fine.
- The response is incorrect if it gives a different value or conclusion, contradicts itself, or reaches the right number through reasoning that contradicts the reference.
- A refusal or a statement that the information is not available is incorrect.

Explain your judgement in one or two sentences, then end with exactly one line: "correct: yes" or "correct: no"."""


def _evidence(r: dict) -> list[dict]:
    ev = r.get("evidence") or []
    if isinstance(ev, str):
        try:
            ev = ast.literal_eval(ev)
        except (ValueError, SyntaxError):
            ev = []
    return ev


class PageSearcher:
    """Pyserini BM25 over pages; same hit shape as BrowseComp-Plus (docid, score, snippet), plus `page(id)`."""

    def __init__(self, index_path: str, k: int = 5, snippet_tokens: int = 512):
        from .browsecomp_plus import Searcher

        self.s = Searcher(index_path, k=k, snippet_tokens=snippet_tokens)

    def search(self, query: str) -> list[dict]:
        return self.s.search(query)

    def page(self, page_id: str) -> str | None:
        with self.s.lock:
            d = self.s.searcher.doc(page_id.strip())
            return json.loads(d.raw())["contents"] if d is not None else None


class ListPageSearcher:
    """In-memory stand-in for tests: {page_id: text}."""

    def __init__(self, pages: dict[str, str]):
        from .browsecomp_plus import ListSearcher

        self.pages = pages
        self.s = ListSearcher(pages)

    def search(self, query):
        return self.s.search(query)

    def page(self, page_id):
        return self.pages.get(page_id.strip())


class PagesBackend(Backend):
    def __init__(self, searcher):
        self.searcher = searcher

    def specs(self):
        return [("search", "Search every page of the filings library (BM25). Returns the top 5 pages: page id, score, and "
                 "the start of the page's text. Page ids look like 3M_2018_10K_p59 (document, then 0-based page).",
                 {"query": ("string", "search words; include the company, the year and the form, e.g. '3M 2018 10-K capital expenditures'")}, ["query"]),
                ("read_page", "Read one page in full. Ask for the next or previous page by changing the number after _p.",
                 {"page_id": ("string", "page id, e.g. 3M_2018_10K_p59")}, ["page_id"])]

    def call(self, name, args):
        if name == "search":
            q = args["query"]
            if not isinstance(q, str) or not q.strip():
                raise ValueError("query must be a non-empty string")
            hits = self.searcher.search(q)
            return json.dumps([{"page_id": h["docid"], "score": h["score"], "snippet": h["snippet"]} for h in hits], indent=2), \
                [h["docid"] for h in hits]
        if name == "read_page":
            pid = str(args["page_id"]).strip()
            text = self.searcher.page(pid)
            if text is None:
                return f"No page {pid!r}. Page ids come from search results, e.g. 3M_2018_10K_p59.", []
            return clip(f"page {pid}\n\n{text}"), [pid]
        raise KeyError(name)


class FinanceBench:
    name = "financebench"
    kind = "answer"
    unit = "leads"
    note = ("The library holds 361 financial documents of 32 US public companies from 2015 to 2023: annual reports "
            "(10-K), quarterly reports (10-Q), current reports (8-K) and earnings releases, searchable page by page. "
            "Documents are named like 3M_2018_10K, AMCOR_2023Q2_10Q or ADOBE_2022_8K_dated-2022-06-16.")
    tool_tips = """Using the tools well:
- Put the company, the fiscal year and the form in every search (e.g. "Adobe FY2022 10-K operating cash flow"); the page ids in the results tell you which filing a page is from.
- Read the page that holds the statement or table (read_page); neighbouring pages are _p<n-1> and _p<n+1>.
- Check the table's units ("in millions", "in thousands") and compute ratios from the reported lines when the question asks for one.
- Tool arguments are one JSON object with the exact parameter names."""
    context_tips = """- Your context is limited (about 28,000 tokens) and every tool result stays in it (a search returns about 3,000 tokens, a page about 1,000), so never repeat a search or reread a page.
- Store an answer with set_answer as soon as you have one: a stored answer counts even if you run out of context later; replace it if you find a better one.
- Once half your calls are used, stop opening new lines of inquiry and finish with the best answer you have."""

    def __init__(self, questions: str = "", index: str = "", judge: str = "gpt-4.1", searcher=None, tasks: list | None = None):
        self.questions_path, self.index_path, self.judge_name = questions, index, judge
        self._searcher, self._tasks, self._judge = searcher, tasks, None

    def load(self, split: str = "", limit: int = 0, sample: bool = False, seed: int = 0) -> list[dict]:
        if self._tasks is None:
            if self.questions_path:
                lines = open(self.questions_path).read().splitlines()
            else:
                import urllib.request

                lines = urllib.request.urlopen(RAW.format("data/financebench_open_source.jsonl")).read().decode().splitlines()
            tasks = []
            for l in lines:
                r = json.loads(l)
                ev = _evidence(r)
                tasks.append({"id": r["financebench_id"], "question": r["question"], "answer": str(r["answer"]),
                              "justification": r.get("justification") or "", "doc": r["doc_name"],
                              "type": r["question_type"], "reasoning": r.get("question_reasoning") or "",
                              "evidence": sorted({f"{e.get('evidence_doc_name') or r['doc_name']}_p{e['evidence_page_num']}"
                                                  for e in ev if e.get("evidence_page_num") is not None})})
            self._tasks = tasks
        tasks = self._tasks
        if split:
            tasks = [t for t in tasks if t["type"] == split]
        if sample and limit:
            tasks = random.Random(seed).sample(tasks, min(limit, len(tasks)))
        elif limit:
            tasks = tasks[:limit]
        return tasks

    def tier(self, task):
        return task["type"]

    def columns(self, task):
        return []

    def question(self, task):
        return task["question"]

    def backend(self) -> Backend:
        if self._searcher is None:
            self._searcher = PageSearcher(self.index_path)
        return PagesBackend(self._searcher)

    def rules(self, turns) -> str:
        return f"""How to answer:
- Answer from the filings in the library; use only what you read there, and compute carefully when the question asks for a ratio or a change.
- Store the answer with set_answer: the final answer with its unit and sign (for a judgement, the conclusion and the key figures behind it), an explanation that cites the page ids you used, and your confidence.
- You have {turns} tool calls for searching, reading and the board; set_answer and submit do not count against them. Call submit when you are done."""

    def user_prompt(self, task) -> str:
        return f"Question: {task['question']}"

    async def score(self, task, ep) -> dict:
        from .judge import Judge

        if self._judge is None:
            self._judge = Judge(self.judge_name)
        a = ep.answer
        resp = f"{a['answer']}\n\nExplanation: {a.get('explanation', '')}".strip() if a else (getattr(ep, "final_text", "") or "")
        if resp:
            raw = await self._judge(JUDGE.format(question=task["question"], answer=task["answer"],
                                                 justification=task["justification"] or "(none)", response=resp))
            ok, _ = parse_judge(raw)
        else:
            raw, ok = "", False
        ev = set(task["evidence"])
        docs_seen = {re.sub(r"_p\d+$", "", s) for s in ep.seen}
        return {"score": float(bool(ok)), "m_accuracy": float(bool(ok)), "m_answered": float(bool(resp)),
                "m_evidence_recall": len(ev & ep.seen) / len(ev) if ev else 0.0,
                "m_doc_found": float(task["doc"] in docs_seen),
                "m_searches": sum(1 for e in ep.log if e["tool"] == "search"),
                "judge_parse_error": ok is None, "judge": raw[-1200:]}


# ---------------- corpus build (inside a Job) ----------------

def prep(out: str, threads: int = 8) -> dict:
    """Clone the PDFs (~705 MB), split every document into pages, build the BM25 index."""
    import fitz  # PyMuPDF

    root = Path(out)
    repo = root / "repo"
    if not (repo / "pdfs").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/patronus-ai/financebench", str(repo)], check=True)
    coll = root / "collection"
    coll.mkdir(parents=True, exist_ok=True)
    n_docs = n_pages = 0
    with open(coll / "pages.jsonl", "w") as f:
        for pdf in sorted((repo / "pdfs").glob("*.pdf")):
            doc = pdf.stem
            try:
                d = fitz.open(pdf)
            except Exception as e:  # noqa: BLE001
                print(f"skip {doc}: {e}")
                continue
            n_docs += 1
            for i, page in enumerate(d):
                text = " ".join(page.get_text().split("\n")).strip()
                text = re.sub(r"[ \t]+", " ", text)
                f.write(json.dumps({"id": f"{doc}_p{i}", "contents": f"{doc} | page {i}\n{text}"}) + "\n")
                n_pages += 1
    q = root / "questions.jsonl"
    if not q.exists():
        subprocess.run(["cp", str(repo / "data" / "financebench_open_source.jsonl"), str(q)], check=True)
    # the 84 documents the questions use: AgenticRAG's corpus (an easier tier, and its 92% anchor)
    linked = {json.loads(l)["doc_name"] for l in open(q)}
    lcoll = root / "collection-linked"
    lcoll.mkdir(parents=True, exist_ok=True)
    with open(coll / "pages.jsonl") as fi, open(lcoll / "pages.jsonl", "w") as fo:
        for line in fi:
            if re.sub(r"_p\d+$", "", json.loads(line)["id"]) in linked:
                fo.write(line)
    out = {"questions": str(q)}
    for name, c in (("index", coll), ("index-linked", lcoll)):
        idx = root / name
        if not any(idx.glob("segments_*")):
            subprocess.run(["python", "-m", "pyserini.index.lucene", "--collection", "JsonCollection", "--input", str(c),
                            "--index", str(idx), "--generator", "DefaultLuceneDocumentGenerator", "--threads",
                            str(threads), "--storeRaw"], check=True)
        out[name.replace("-", "_")] = str(idx)
    print(f"{n_docs} documents, {n_pages} pages; {len(linked)} question documents")
    return out


async def validate_judge(n: int = 300, seed: int = 0, judge: str = "gpt-4.1") -> dict:
    """Agreement of the judge with the paper's human labels (Correct Answer vs Incorrect Answer / Refusal)."""
    import asyncio
    import urllib.request

    from .judge import Judge

    files = ["gpt-4-1106-preview_sharedStore", "gpt-4-1106-preview_singleStore", "gpt-4-1106-preview_oracle",
             "gpt-4-1106-preview_inContext", "gpt-4_closedBook", "claude-2_inContext", "llama2_singleStore",
             "llama2_sharedStore"]
    tasks = {t["id"]: t for t in FinanceBench().load()}
    rows = []
    for f in files:
        for l in urllib.request.urlopen(RAW.format(f"results/{f}.jsonl")).read().decode().splitlines():
            r = json.loads(l)
            if r["financebench_id"] in tasks and r.get("label") and r.get("model_answer"):
                rows.append((f, r))
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    j = Judge(judge)

    async def one(f, r):
        t = tasks[r["financebench_id"]]
        raw = await j(JUDGE.format(question=t["question"], answer=t["answer"], justification=t["justification"] or "(none)",
                                   response=str(r["model_answer"])))
        ok, _ = parse_judge(raw)
        return f, r["label"], bool(ok)

    res = await asyncio.gather(*(one(f, r) for f, r in rows))
    agree = sum((lab == "Correct Answer") == ok for _, lab, ok in res)
    tp = sum(lab == "Correct Answer" and ok for _, lab, ok in res)
    out = {"n": len(res), "agreement": agree / len(res), "human_correct": sum(lab == "Correct Answer" for _, lab, _ in res),
           "judge_correct": sum(ok for *_, ok in res), "both_correct": tp, "judge_usage": j.usage}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import asyncio
    import sys

    if sys.argv[1:2] == ["prep"]:
        prep(sys.argv[sys.argv.index("--out") + 1])
    elif sys.argv[1:2] == ["validate-judge"]:
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 300
        asyncio.run(validate_judge(n))
