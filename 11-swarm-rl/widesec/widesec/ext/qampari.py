"""QAMPARI (Amouyal et al., arXiv 2205.12665): 1,000 test questions whose answer is a list of entities (median 8, up
to 200), over Wikipedia (2021-08-01, 25.9M passages of about 100 words).

Ported as SPADER (arXiv 2606.00593, github.com/KhanCold/spader) evaluates agents on it, the published local-corpus agent
setting (Qwen3-8B ReAct: F1 0.218, P 0.419, R 0.173):
- search: Pyserini BM25 (defaults) over SPADER's prebuilt index (KhanCold/QAMPARI_wikipedia_2021, 25 GB), top 50
  reranked by BAAI/bge-reranker-v2-m3 (fp16, max length 512), top 5 kept; one call may carry several queries, results
  interleaved by rank and cut at 10,000 characters, as SPADER's retrieval server returns them.
- answer: one shared answer list (add_answers); an agent that ends with <answer>["A", "B"]</answer> in text (SPADER's
  format) is scored on that.
- score: SPADER's run_test/utils/metrics.py: normalised exact match against each gold entity's aliases, macro P/R/F1;
  no judge.

    python -m widesec.ext.qampari prep --out /workspace/local/qampari     # questions + index (inside a Job)
"""

from __future__ import annotations

import ast
import json
import random
import re
import string
import threading
from pathlib import Path

from .core import Backend

QUESTIONS = "https://huggingface.co/datasets/momo4382/QAMPARI/resolve/main/test_data.jsonl"
INDEX_REPO = "KhanCold/QAMPARI_wikipedia_2021"


# ---------------- SPADER's metric (run_test/utils/metrics.py) ----------------

def normalize_answer(text) -> str:
    text = str(text).lower()
    text = text.replace("''", '"').replace("``", '"')
    text = text.replace("’", "'").replace("‘", "'").replace("”", '"').replace("“", '"')
    exclude = set(string.punctuation + "—" + "–" + "‐")
    text = "".join(ch for ch in text if ch not in exclude)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score_list(predicted: list[str], gold: list[list[str]]) -> dict:
    """gold: one alias list per entity; entities with identical normalised alias sets are merged."""
    sets, seen = [], set()
    for aliases in gold:
        a = frozenset(normalize_answer(x) for x in aliases) - {""}
        if a and a not in seen:
            seen.add(a)
            sets.append(a)
    all_aliases = set().union(*sets) if sets else set()
    pred = {normalize_answer(p) for p in predicted} - {""}
    matched = sum(1 for a in sets if pred & a)
    p = len(pred & all_aliases) / len(pred) if pred else 0.0
    r = matched / len(sets) if sets else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "exact_match": float(f1 == 1.0), "n_pred": len(pred), "n_gold": len(sets)}


def parse_answer_text(text: str) -> list[str] | None:
    """SPADER's get_answers: the last <answer>...</answer>, a JSON list (or a Python literal); else the whole content."""
    m = re.findall(r"<answer>(.*?)</answer>", text or "", re.S)
    if not m:
        return None
    body = m[-1].strip()
    for parse in (json.loads, ast.literal_eval):
        try:
            v = parse(body)
            return [str(x) for x in v] if isinstance(v, list) else [str(v)]
        except Exception:  # noqa: BLE001
            continue
    return [body]


# ---------------- search ----------------

class RerankSearcher:
    """BM25 top `initial_k` -> bge-reranker-v2-m3 -> top `k`, per query (SPADER's retrieval_server.py)."""

    def __init__(self, index_path: str, k: int = 5, initial_k: int = 50, rerank: bool = True, device: str = ""):
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(index_path)
        self.k, self.initial_k, self.rerank = k, initial_k, rerank
        self.lock, self.gpu = threading.Lock(), threading.Lock()
        if rerank:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                "BAAI/bge-reranker-v2-m3", torch_dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device).eval()

    def search(self, query: str) -> list[dict]:
        with self.lock:
            hits = self.searcher.search(query, self.initial_k if self.rerank else self.k)
            docs = []
            for h in hits:
                raw = json.loads(h.lucene_document.get("raw"))
                title = (raw.get("meta") or {}).get("title", "")
                docs.append({"docid": h.docid, "title": title, "contents": raw["contents"]})
        if self.rerank and docs:
            with self.gpu, self.torch.no_grad():
                scores = []
                for i in range(0, len(docs), 16):
                    b = self.tok([[query, d["contents"]] for d in docs[i:i + 16]], padding=True, truncation=True,
                                 max_length=512, return_tensors="pt").to(self.device)
                    scores += self.model(**b).logits.view(-1).float().tolist()
            docs = [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])]
        return docs[: self.k]


class ListPassages:
    """In-memory stand-in for tests: {docid: (title, contents)}."""

    def __init__(self, passages: dict):
        from .browsecomp_plus import ListSearcher

        self.p = passages
        self.s = ListSearcher({k: v[1] for k, v in passages.items()})

    def search(self, query):
        return [{"docid": h["docid"], "title": self.p[h["docid"]][0], "contents": self.p[h["docid"]][1]}
                for h in self.s.search(query)]


class PassagesBackend(Backend):
    MAX_CHARS = 10000

    def __init__(self, searcher):
        self.searcher = searcher

    def specs(self):
        return [("search", "Search Wikipedia (about 26 million passages of about 100 words). Give one query or several "
                 "(queries); each returns its top 5 passages with their page titles.",
                 {"query": ("string", "a search query"), "queries": ("strings", "several search queries at once")}, [])]

    def call(self, name, args):
        qs = args.get("queries") or ([args["query"]] if args.get("query") else [])
        if isinstance(qs, str):
            qs = [qs]
        qs = [q for q in (str(x).strip() for x in qs) if q][:5]
        if not qs:
            raise ValueError("give query or queries")
        per = [(q, self.searcher.search(q)) for q in qs]
        result = [{"query": q, "documents": []} for q in qs]
        size, ids, cut = 0, [], False
        for rank in range(max(len(d) for _, d in per)):  # round-robin by rank, capped like SPADER's server
            for i, (_, docs) in enumerate(per):
                if rank < len(docs):
                    d = docs[rank]
                    piece = {"title": d["title"], "contents": d["contents"]}
                    size += len(d["contents"]) + len(d["title"]) + 40
                    if size > self.MAX_CHARS:
                        cut = True
                        break
                    result[i]["documents"].append(piece)
                    ids.append(d["docid"])
            if cut:
                break
        out = json.dumps(result, indent=2, ensure_ascii=False)
        if cut:
            out += f"\nSystem Note: Retrieval results truncated at {self.MAX_CHARS} characters."
        return out, ids


class Qampari:
    name = "qampari"
    kind = "list"
    unit = "leads"
    note = ("The search tool searches a fixed snapshot of English Wikipedia (August 2021) split into short passages; it "
            "is the only source you have.")
    tool_tips = """Using the tools well:
- The answer is a list: search for pages that list many answers at once (filmographies, discographies, "list of" pages, category-like passages) and for each sub-group the question covers.
- Several queries in one search call are cheaper than several calls; vary the wording when results repeat.
- Name each answer the way Wikipedia titles it.
- Tool arguments are one JSON object with the exact parameter names."""
    context_tips = """- Your context is limited (about 28,000 tokens) and every search result stays in it (up to about 3,000 tokens each), so never repeat a query.
- Add answers with add_answers as soon as you confirm them: answers already added count even if you run out of context later.
- Once half your calls are used, stop opening new angles and finish the ones you have."""

    def __init__(self, questions: str = "", index: str = "", rerank: bool = True, searcher=None, tasks: list | None = None):
        self.questions_path, self.index_path, self.rerank = questions, index, rerank
        self._searcher, self._tasks = searcher, tasks

    def load(self, split: str = "", limit: int = 0, sample: bool = False, seed: int = 0) -> list[dict]:
        if self._tasks is None:
            if self.questions_path:
                lines = open(self.questions_path).read().splitlines()
            else:
                import urllib.request

                lines = urllib.request.urlopen(QUESTIONS).read().decode().splitlines()
            tasks = []
            for l in lines:
                r = json.loads(l)
                gold = []
                for a in r["answer_list"]:
                    al = a.get("aliases") or []
                    if isinstance(al, str):
                        try:
                            al = ast.literal_eval(al)
                        except (ValueError, SyntaxError):
                            al = [al]
                    gold.append([a["answer_text"], *[x for x in al if x]])
                n = len(gold)
                tasks.append({"id": f"qampari-{r['qid']}", "question": r["question_text"], "gold": gold,
                              "size": "1-5" if n <= 5 else "6-15" if n <= 15 else "16+"})
            self._tasks = tasks
        tasks = self._tasks
        if split:
            tasks = [t for t in tasks if t["size"] == split]
        if sample and limit:
            tasks = random.Random(seed).sample(tasks, min(limit, len(tasks)))
        elif limit:
            tasks = tasks[:limit]
        return tasks

    def tier(self, task):
        return task["size"]

    def columns(self, task):
        return []

    def question(self, task):
        return task["question"]

    def backend(self) -> Backend:
        if self._searcher is None:
            self._searcher = RerankSearcher(self.index_path, rerank=self.rerank)
        return PassagesBackend(self._searcher)

    def rules(self, turns) -> str:
        return f"""How to answer:
- The answer is a list of entities. Add every entity you confirm with add_answers, named as Wikipedia titles it; remove wrong ones with remove_answers. Wrong entries lower the score, missing ones too.
- Use only what you read in the search results.
- You have {turns} tool calls for searching and the board; add_answers, remove_answers and submit do not count against them. Call submit when you are done."""

    def user_prompt(self, task) -> str:
        return f"Question: {task['question']}"

    async def score(self, task, ep) -> dict:
        pred = [v["text"] for v in ep.items.values()]
        from_text = False
        if not pred:
            parsed = parse_answer_text(getattr(ep, "final_text", "") or "")
            if parsed:
                pred, from_text = parsed, True
        s = score_list(pred, task["gold"])
        searches = [e for e in ep.log if e["tool"] == "search"]
        nq = sum(len(e["args"].get("queries") or [1]) if isinstance(e.get("args"), dict) else 1 for e in searches)
        return {"score": s["f1"], "m_f1": s["f1"], "m_precision": s["precision"], "m_recall": s["recall"],
                "m_exact": s["exact_match"], "m_n_pred": s["n_pred"], "m_n_gold": s["n_gold"],
                "m_searches": len(searches), "m_queries": nq, "m_from_text": float(from_text),
                "m_answered": float(bool(pred))}


def prep(out: str) -> dict:
    """The questions (12 MB) and SPADER's prebuilt BM25 index (25 GB tar, streamed and unpacked)."""
    import urllib.request

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    q = root / "test.jsonl"
    if not q.exists():
        q.write_bytes(urllib.request.urlopen(QUESTIONS).read())
    idx = next(root.glob("**/qampari_bm25_index"), None)
    if idx is None:  # stream the tar through huggingface_hub (token from the environment, never on a command line)
        import tarfile
        import time

        from huggingface_hub import HfFileSystem

        t0 = time.time()
        with HfFileSystem().open(f"datasets/{INDEX_REPO}/QAMPARI_wikipedia_2021.tar", "rb", block_size=64 << 20) as fh:
            with tarfile.open(fileobj=fh, mode="r|") as tar:
                tar.extractall(root, filter="data")
        idx = next(root.glob("**/qampari_bm25_index"))
        print(f"QAMPARI index unpacked in {time.time() - t0:.0f} s", flush=True)
    return {"questions": str(q), "index": str(idx)}


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["prep"]:
        print(prep(sys.argv[sys.argv.index("--out") + 1]))
