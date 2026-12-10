"""TRQA, Total Recall QA (arXiv 2603.18516): one number computed over a complete set of entities ("the average year
of birth of every ..."), so the agent must find every entity. Splits: Wiki1 (169 test), Wiki2 (1,258 test, from QUEST +
QALD-10) over a rewritten Wikipedia (2025-10-01), and Ecommerce (900 test) over a synthetic product corpus that no model
has seen.

Ported as the paper's deep-research-agent setting (github.com/mahta-r/total-recall-qa, c5_task_evaluation):
- corpus: the partial Wikipedia corpus (5.9M passages, the paper's Table 8 re-run) or the e-commerce corpus;
- search: E5-base-v2 (`query: ` prefix, mean pooling, max 64 tokens, fp16) over the prebuilt flat FAISS index
  (mahtaa/trqa_experiments), top 3 passages, formatted as their passages2string ("Doc i (Title: ...) text");
- answer: one shared answer; the team splits the entities (prompt kind "aggregate");
- score: their generation_eval_metrics: first number in the answer, both rounded to 3 decimals; exact match (EM, the
  headline) and soft match within 10/20/50/90% of the gold value. No judge.
Questions, answers and qrel doc ids ship encrypted with the record's canary (sha256 XOR); decrypted only in memory.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
import re
import threading
from pathlib import Path

from .core import Backend

REPO, EXP = "mahtaa/trqa", "mahtaa/trqa_experiments"
FILES = {
    "wiki1": ("data/wiki1/test_queries_wiki1.jsonl", "data/wiki1/test_qrels_wiki1.jsonl"),
    "wiki2": ("data/wiki2/test_queries_wiki2.jsonl", "data/wiki2/test_qrels_wiki2.jsonl"),
    "ecommerce": ("data/ecommerce/test_queries_ecommerce.jsonl", "data/ecommerce/test_qrels_ecommerce.jsonl"),
}
CORPUS = {"wiki": ("data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl", "indices/wiki_partial/e5_partial/e5_Flat.index"),
          "ecommerce": ("data/ecommerce/corpus_ecommerce_rewritten.jsonl", "indices/ecommerce/e5/e5_Flat.index")}

# ---------------- their scorer (c5_task_evaluation/metrics/generation_eval_metrics.py) ----------------
_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\d*\.\d+)")


def extract_number(s) -> float | None:
    if s is None or (isinstance(s, str) and s.strip() == ""):
        return None
    m = _NUMBER_RE.search(str(s).strip())
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def score_number(pred, gold, decimals: int = 3) -> dict:
    p, g = extract_number(pred), extract_number(gold)
    out = {"em": 0.0, **{f"sm{t}": 0.0 for t in (10, 20, 50, 90)}, "pred": p}
    if p is None or g is None or math.isnan(p) or math.isnan(g):
        return out
    p, g = round(p, decimals), round(g, decimals)
    out["em"] = float(p == g)
    for t in (10, 20, 50, 90):
        out[f"sm{t}"] = float(abs(p - g) <= t / 100 * abs(g)) if g != 0 else float(p == g)
    return out


def decrypt(b64: str, canary: str) -> str:
    if not canary:
        return b64
    enc = base64.b64decode(b64)
    key = hashlib.sha256(canary.encode()).digest()
    return bytes(a ^ b for a, b in zip(enc, key * (len(enc) // len(key) + 1))).decode()


def final_answer_text(text: str) -> str:
    """The agent's answer when it ends with plain text: an <answer> tag, a Finish[...] (their ReAct format), an
    'Exact Answer:' line, or the text itself."""
    for pat in (r"<answer>(.*?)</answer>", r"Finish\[(.*?)\]", r"(?:Exact Answer|Final Answer|Answer)\s*[:：]\s*(.+)"):
        m = re.findall(pat, text or "", re.S | re.I)
        if m:
            return m[-1].strip()
    return text or ""


# ---------------- search ----------------

class E5Searcher:
    """Flat FAISS over E5-base-v2 passage embeddings; row i of the index is line i of the corpus jsonl."""

    def __init__(self, index_path: str, corpus_path: str, k: int = 3, device: str = ""):
        import faiss
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.index = faiss.read_index(index_path)
        self.docs = []
        with open(corpus_path) as f:
            for line in f:
                d = json.loads(line)
                self.docs.append((d["id"], d.get("title", ""), d["contents"]))
        if self.index.ntotal != len(self.docs):
            raise ValueError(f"index has {self.index.ntotal} rows, corpus {len(self.docs)}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained("intfloat/e5-base-v2")
        self.model = AutoModel.from_pretrained("intfloat/e5-base-v2",
                                               torch_dtype=torch.float16 if self.device == "cuda" else torch.float32)
        self.model = self.model.to(self.device).eval()
        self.k = k
        self.lock = threading.Lock()
        self.vecs = None
        if self.device == "cuda":  # the same exact inner-product scan as the flat index, on the GPU (fp32)
            xb = self.index.reconstruct_n(0, self.index.ntotal)
            self.vecs = torch.from_numpy(xb).to(self.device)
            del xb
        else:
            faiss.omp_set_num_threads(8)

    def encode(self, query: str):
        t = self.tok([f"query: {query}"], max_length=64, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            h = self.model(**t).last_hidden_state
            m = t["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1)  # mean pooling, as their Encoder (no normalisation)
        return e.float().cpu().numpy()

    def search(self, query: str) -> list[dict]:
        with self.lock:
            emb = self.encode(query)
            if self.vecs is not None:
                q = self.torch.from_numpy(emb).to(self.device)
                ids = self.torch.topk(self.vecs @ q[0], self.k).indices.tolist()
        if self.vecs is None:
            ids = [i for i in self.index.search(emb, self.k)[1][0] if i >= 0]
        return [{"docid": self.docs[i][0], "title": self.docs[i][1], "contents": self.docs[i][2]} for i in ids]


class ListDocs:
    """In-memory stand-in for tests: {docid: (title, contents)}."""

    def __init__(self, docs: dict, k: int = 3):
        from .browsecomp_plus import ListSearcher

        self.d = docs
        self.s = ListSearcher({k_: v[1] for k_, v in docs.items()}, k=k)

    def search(self, query):
        return [{"docid": h["docid"], "title": self.d[h["docid"]][0], "contents": self.d[h["docid"]][1]}
                for h in self.s.search(query)]


class DocsBackend(Backend):
    def __init__(self, searcher, corpus_note: str):
        self.searcher, self.corpus_note = searcher, corpus_note

    def specs(self):
        return [("search", f"Search {self.corpus_note}. Returns the top 3 passages, each with its id and title.",
                 {"query": ("string", "a search query")}, ["query"])]

    def call(self, name, args):
        q = args["query"]
        if not isinstance(q, str) or not q.strip():
            raise ValueError("query must be a non-empty string")
        hits = self.searcher.search(q)
        if not hits:
            return "No results.", []
        # their passages2string, with each passage's id so it can be cited
        out = "".join(f"Doc {i + 1} [id {h['docid']}] (Title: {h['title']}) {h['contents']}\n" for i, h in enumerate(hits))
        return out, [h["docid"] for h in hits]


class TRQA:
    name = "trqa"
    kind = "answer"
    prompt_kind = "aggregate"
    unit = "leads"
    tool_tips = """Using the tools well:
- First find the complete set of entities the question covers: search for list-like passages and for each sub-group; then find the one value the question needs for each entity.
- Search returns only 3 passages: use short, specific queries (an entity name plus the attribute, e.g. "Malenkov born").
- Compute the answer from the values you found (average, sum, count, difference, ...) and give it with the precision the question implies.
- Tool arguments are one JSON object with the exact parameter names."""
    context_tips = """- Your context is limited (about 28,000 tokens) and every search result stays in it, so never repeat a query.
- Keep a running list of entities and values in your messages (or on the board), and store an answer with set_answer as soon as you can compute one; replace it when you find more values.
- Once half your calls are used, stop looking for new entities and finish the ones you have."""

    def __init__(self, split: str = "wiki2", data: str = "", index: str = "", corpus: str = "", k: int = 3,
                 searcher=None, tasks: list | None = None):
        self.split, self.data_dir, self.index_path, self.corpus_path, self.k = split, data, index, corpus, k
        self._searcher, self._tasks = searcher, tasks
        self.note = ("The search tool searches a fixed collection of synthetic product, seller and review records (an "
                     "e-commerce catalogue); it is the only source you have and its facts may differ from the real world."
                     if split == "ecommerce" else
                     "The search tool searches a fixed snapshot of English Wikipedia (October 2025) split into short "
                     "passages; it is the only source you have.")

    def _path(self, rel: str) -> str:
        if self.data_dir:
            return str(Path(self.data_dir) / rel)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(REPO, rel, repo_type="dataset")

    def load(self, split: str = "", limit: int = 0, sample: bool = False, seed: int = 0) -> list[dict]:
        sp = split or self.split
        if self._tasks is None:
            qf, rf = FILES[sp]
            qrels: dict[str, list[str]] = {}
            for line in open(self._path(rf)):
                r = json.loads(line)
                if int(r.get("relevance", 1)) > 0:
                    qrels.setdefault(r["query_id"], []).append(decrypt(r["doc_id"], r.get("canary", "")))
            tasks = []
            for line in open(self._path(qf)):
                r = json.loads(line)
                c = r.get("canary", "")
                tasks.append({"id": f"trqa-{sp}-{r['id']}", "qid": r["id"], "split": sp,
                              "question": decrypt(r["question"], c), "answer": decrypt(r["answer"], c),
                              "qrels": qrels.get(r["id"], [])})
            self._tasks = tasks
        tasks = self._tasks
        if sample and limit:
            tasks = random.Random(seed).sample(tasks, min(limit, len(tasks)))
        elif limit:
            tasks = tasks[:limit]
        return tasks

    def tier(self, task):
        return task["split"]

    def columns(self, task):
        return []

    def question(self, task):
        return task["question"]

    def backend(self) -> Backend:
        if self._searcher is None:
            self._searcher = E5Searcher(self.index_path, self.corpus_path, k=self.k)
        what = "the e-commerce catalogue" if self.split == "ecommerce" else "Wikipedia"
        return DocsBackend(self._searcher, what)

    def rules(self, turns) -> str:
        return f"""How to answer:
- The answer is one number, computed over every entity that meets the question's conditions; use only what you read in the search results.
- Store it with set_answer: the number alone in answer (no words; units as the question implies), an explanation listing each entity with its value and passage id, and your confidence.
- You have {turns} tool calls for searching and the board; set_answer and submit do not count against them. Call submit when you are done."""

    def user_prompt(self, task) -> str:
        return f"Question: {task['question']}"

    async def score(self, task, ep) -> dict:
        a = ep.answer
        resp = a["answer"] if a else final_answer_text(getattr(ep, "final_text", "") or "")
        s = score_number(resp, task["answer"])
        gold = set(task["qrels"])
        return {"score": s["em"], "m_em": s["em"], "m_sm10": s["sm10"], "m_sm20": s["sm20"], "m_sm50": s["sm50"],
                "m_sm90": s["sm90"], "m_answered": float(s["pred"] is not None),
                "m_gold_recall": len(gold & ep.seen) / len(gold) if gold else 0.0, "m_n_gold": len(gold),
                "m_searches": sum(1 for e in ep.log if e["tool"] == "search"), "pred": s["pred"]}


def prep(out: str, splits=("wiki1", "wiki2", "ecommerce")) -> dict:
    """Queries, qrels, the corpora and the prebuilt E5 indices (about 35 GB, inside a Job)."""
    from huggingface_hub import hf_hub_download

    root = Path(out)
    for sp in splits:
        for rel in FILES[sp]:
            hf_hub_download(REPO, rel, repo_type="dataset", local_dir=root)
    need = {"ecommerce"} if splits == ("ecommerce",) else ({"wiki", "ecommerce"} if "ecommerce" in splits else {"wiki"})
    paths = {}
    for c in need:
        corpus, index = CORPUS[c]
        hf_hub_download(REPO, corpus, repo_type="dataset", local_dir=root)
        hf_hub_download(EXP, index, repo_type="dataset", local_dir=root)
        paths[c] = {"corpus": str(root / corpus), "index": str(root / index)}
    return {"data": str(root), "corpora": paths}
