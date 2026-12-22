"""The grade: cell F1 of a submitted table against the gold table, with every cell's citation checked.

A submitted cell is correct when all of these hold:
1. its row resolves to a gold company (ticker, name, former name; a second row for the same company is an extra row),
2. the value is right: money/number within 1% with the right sign, percent within 0.5 points, text equal after
   normalisation (case, punctuation, "&"/"and", corporate suffixes, a few aliases),
3. it cites a chunk the team was actually shown by a tool (no guessed ids),
4. that chunk belongs to one of the company's own filings and contains the gold value.

Precision counts every non-empty cell the team wrote in a requested column, on any row (extra rows cost precision);
recall counts every gold cell. Cells with no gold (the value could not be grounded in the filing) are neutral: they
are not in the gold count and a value written there is not counted as a prediction. The grade is only computed when
the episode ends; nothing here is exposed to the agent mid-episode.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .numbers import find_value, norm_text, number_correct, parse_agent_number, text_correct


@dataclass
class Cell:
    value: str
    chunk_id: str | None = None
    agent: str = ""


@dataclass
class Row:
    label: str  # what the agent called the company
    cik: int | None  # resolved by the env when the row was written; None if it matched no company
    cells: dict[str, Cell] = field(default_factory=dict)


@dataclass
class Grade:
    f1: float
    precision: float
    recall: float
    correct: int
    predicted: int
    gold: int
    table_success: bool
    extra_rows: int
    missing_rows: int
    reasons: dict[str, int]
    per_cell: list[dict]

    def summary(self) -> dict:
        d = self.__dict__.copy()
        d.pop("per_cell")
        return d


def _pct(s: str) -> float | None:
    s = str(s).strip().rstrip("%").strip()
    m = re.fullmatch(r"([-+−]?)\s*(\d+(?:\.\d+)?)", s.replace("−", "-"))
    if not m:
        return None
    v = float(m.group(2))
    return -v if m.group(1) in ("-", "−") else v


def value_correct(kind: str, agent: str, gold, alts: list, sign_free: bool = False) -> bool:
    if kind in ("money", "number", "per_share"):
        tol = 0.01
        if sign_free:
            v = parse_agent_number(agent)
            return v is not None and any(number_correct(str(abs(v)), abs(float(g)), tol) for g in [gold, *alts])
        return any(number_correct(agent, float(g), tol) for g in [gold, *alts])
    if kind == "percent":
        v = _pct(agent)
        return v is not None and abs(v - float(gold)) <= 0.5
    return text_correct(agent, [str(gold), *[str(a) for a in alts]])


def chunk_supports(kind: str, text: str, gold, alts: list, support: list | None = None) -> bool:
    if kind == "percent":  # computed: the chunk must show one of the inputs (support values)
        return any(find_value(text, float(v)) for v in (support or []))
    if kind in ("money", "number", "per_share"):
        return any(find_value(text, float(g), kind) for g in [gold, *alts])
    toks = [re.escape(t) for t in re.split(r"[\s,.&]+", str(gold).replace("&", " ")) if t and t.lower() != "and"]
    pats = [re.compile(r"\b" + r"[\s,.&]+(?:and\s+)?".join(toks) + r"\b", re.I)]
    pats += [re.compile(r"\b" + re.escape(str(a)) + r"\b", re.I) for a in alts if str(a).strip()]
    return any(p.search(text) for p in pats)


def _sign_free(column: str) -> bool:
    from .columns import COLUMNS

    return bool(COLUMNS.get(column) and COLUMNS[column].sign_free)


def grade(task: dict, rows: list[Row], seen: set[str], chunk_lookup: Callable[[str], tuple[str, str] | None]) -> Grade:
    """`chunk_lookup(chunk_id) -> (ticker, text)` or None for an unknown id."""
    columns = task["columns"]
    gold_rows = {int(r["cik"]): r for r in task["rows"]}
    gold_count = sum(1 for r in task["rows"] for c in columns if c in r["cells"])
    reasons: dict[str, int] = {}
    per_cell = []

    def why(k):
        reasons[k] = reasons.get(k, 0) + 1

    used: set[int] = set()
    correct = predicted = extra_rows = 0
    for row in rows:
        filled = {c: cell for c, cell in row.cells.items() if c in columns and str(cell.value).strip()}
        g = gold_rows.get(row.cik) if row.cik is not None else None
        if g is None or row.cik in used:
            if filled:
                extra_rows += 1
            for c, cell in filled.items():
                predicted += 1
                why("duplicate_row" if g is not None else "not_a_gold_row")
                per_cell.append({"row": row.label, "column": c, "value": cell.value, "ok": False, "agent": cell.agent,
                                 "reason": "duplicate_row" if g is not None else "not_a_gold_row"})
            continue
        used.add(row.cik)
        tickers = {t.upper() for t in g.get("tickers", [])} | {str(g.get("ticker", "")).upper()}
        for c, cell in filled.items():
            gc = g["cells"].get(c)
            if gc is None:  # no grounded gold for this cell: neutral
                continue
            predicted += 1
            ok, reason = True, "ok"
            if not value_correct(gc["kind"], cell.value, gc["gold"], gc.get("alts", []), _sign_free(c)):
                ok, reason = False, "wrong_value"
            elif not cell.chunk_id:
                ok, reason = False, "no_citation"
            elif cell.chunk_id not in seen:
                ok, reason = False, "citation_not_seen"
            else:
                hit = chunk_lookup(cell.chunk_id)
                if hit is None:
                    ok, reason = False, "citation_unknown"
                elif hit[0].upper() not in tickers:
                    ok, reason = False, "citation_other_company"
                elif not chunk_supports(gc["kind"], hit[1], gc["gold"], gc.get("alts", []), gc.get("support")):
                    ok, reason = False, "citation_lacks_value"
            correct += ok
            why(reason)
            per_cell.append({"row": row.label, "cik": row.cik, "column": c, "value": cell.value,
                             "chunk_id": cell.chunk_id, "ok": ok, "reason": reason, "agent": cell.agent})
    missing_rows = len(set(gold_rows) - used)
    p = correct / predicted if predicted else 0.0
    r = correct / gold_count if gold_count else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return Grade(f1, p, r, correct, predicted, gold_count, correct == gold_count == predicted and extra_rows == 0,
                 extra_rows, missing_rows, reasons, per_cell)


# ---------- resolving an agent's row label to a company ----------

_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|lp|llc|"
                     r"the|n\.?v|s\.?a|ag|se|trust|bancorp)\b\.?", re.I)


def norm_company(s: str) -> str:
    s = str(s or "").lower().replace("&", " and ")
    s = re.sub(r"\(.*?\)", " ", s)
    s = _SUFFIX.sub(" ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class Resolver:
    """Agent row label -> CIK, over every company in the library (not just the task's rows: resolving only gold
    companies would tell the agent which rows are right). Accepts a ticker, the name, a former name, or "Name (TICK)"."""

    def __init__(self, companies: list[dict]):
        self.by_ticker: dict[str, int] = {}
        self.by_name: dict[str, set[int]] = {}
        self.names: dict[int, str] = {}
        for c in companies:
            if not c.get("cik"):
                continue
            cik = int(c["cik"])
            self.names.setdefault(cik, c["name"])
            for t in [c.get("ticker"), *(c.get("tickers") or [])]:
                if t:
                    self.by_ticker[t.upper()] = cik
            for n in [c.get("name"), *(c.get("former_names") or [])]:
                if n:
                    self.by_name.setdefault(norm_company(n), set()).add(cik)

    def resolve(self, label: str) -> int | None:
        s = str(label or "").strip()
        if not s:
            return None
        m = re.search(r"\(([A-Z][A-Z0-9.\-]{0,9})\)\s*$", s)
        if m and m.group(1).upper() in self.by_ticker:
            return self.by_ticker[m.group(1).upper()]
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9.\-]{0,9}", s) and s.upper() in self.by_ticker and s.upper() == s:
            return self.by_ticker[s.upper()]
        hits = self.by_name.get(norm_company(s))
        if hits and len(hits) == 1:
            return next(iter(hits))
        if s.upper() in self.by_ticker:
            return self.by_ticker[s.upper()]
        return None
