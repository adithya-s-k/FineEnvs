"""Step 5, v2: a diverse task generator for training (v1 `tasks.py` stays as the frozen benchmark's generator).

A task is still "a row set x a few columns, gold from grounded cells", but every axis varies:

- Row selectors (how the companies are found): named companies (by name, ticker or both), industry, industry + state,
  HQ state, HQ city, state of incorporation, stock exchange, fiscal-year-end month, auditor, 8-K events (industry +
  item + window, rare items across all industries, repeat filers), value thresholds and signs inside an industry,
  top-k by a metric, and unions of several selectors for long tasks.
- Columns: 60 (income statement, cash flow, balance sheet, per share, share counts, headcount, cover page, proxy pay,
  bank and insurer line items, computed margins and growth, tagged text), picked per task for the rows' industry.
- Wording: several openers, row clauses, column-list layouts and column names per spec, so two tasks with the same
  spec rarely read alike. Every constraint is always stated (industry name and SIC code, state, dates, item number,
  thresholds with units, k and the ranking metric), and computed columns always come with their definition.

Membership must be exact or the grade punishes right answers, so a selector is used only when the attribute it filters
on is known for every company it could match: SEC company records (industry, state, city, incorporation, exchange,
fiscal year end, 8-K items) are complete; values for thresholds and top-k come from XBRL and must exist, unambiguous,
for every company in the base set, with no company within 5% of the cut.

Guessing: a text column whose most common answer covers more than 60% of a task's rows is dropped, and so is any
column the selector already fixes (incorporation state when filtering on it).

Held out: `--exclude` task files (benchmarks) contribute specs that are never generated and gold cells that are removed
from every generated task (they stay in the table, ungraded). `--eval-frac` of the selector universes go to a separate
eval pool, never trained on.

    python -m widesec.build.taskgen --data <data> --out tasks_v2.jsonl --n 20000 --exclude bench.jsonl lh.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

from ..columns import COLUMNS, DERIVED, STATES
from ..numbers import norm_text
from .tasks import ITEMS, SIC_GROUPS, STATE_NAMES

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
RARE_ITEMS = ["1.05", "4.01", "3.01", "1.02", "2.01", "5.03", "3.02", "2.03", "2.05", "2.06", "4.02", "5.01"]
ITEMS = {**ITEMS, "2.05": "costs associated with exit or disposal activities (Item 2.05)",
         "2.06": "material impairments (Item 2.06)",
         "4.02": "non-reliance on previously issued financial statements (Item 4.02)",
         "5.01": "changes in control of the registrant (Item 5.01)"}
WINDOWS = {"2025": ("2025-01-01", "2025-12-31"), "Q1": ("2025-01-01", "2025-03-31"), "Q2": ("2025-04-01", "2025-06-30"),
           "Q3": ("2025-07-01", "2025-09-30"), "Q4": ("2025-10-01", "2025-12-31"), "H1": ("2025-01-01", "2025-06-30"),
           "H2": ("2025-07-01", "2025-12-31"),
           **{f"M{m:02d}": (f"2025-{m:02d}-01", f"2025-{m:02d}-{[31,28,31,30,31,30,31,31,30,31,30,31][m-1]}") for m in range(1, 13)}}
BANK_SIC = ("602", "603", "6035", "6036", "671")
INSURER_SIC = ("63", "64")

# metrics a threshold or ranking may use: column, plain name, unit kind ("money" or "count")
METRICS = {"revenue": ("total revenue", "money"), "total_assets": ("total assets", "money"),
           "net_income": ("net income", "money"), "rd": ("research and development expense", "money"),
           "cash": ("cash and cash equivalents", "money"),
           "operating_cash_flow": ("net cash from operating activities", "money"),
           "equity": ("total stockholders' equity", "money"), "sga": ("selling, general and administrative expense", "money")}
MONEY_CUTS = [c * 1e6 for c in (5, 10, 25, 50, 100, 250, 500)] + [c * 1e9 for c in (1, 2, 5, 10, 25, 50, 100)]
COUNT_CUTS = [50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000]

TEXT_COLS = ["auditor", "hq_city", "incorporation_state", "auditor_city", "exchange", "ceo_name"]
HEAVY = ["ceo_pay", "revenue_growth", "gross_margin", "operating_margin", "net_margin", "rd_intensity",
         "liabilities_to_assets", "asset_growth"]
SELECTOR_FIXES = {"incorporation": "incorporation_state", "auditor": "auditor", "city": "hq_city", "exchange": "exchange"}


def money_words(v: float) -> str:
    if v >= 1e9:
        x = v / 1e9
        return f"${x:g} billion"
    return f"${v / 1e6:g} million"


def count_words(v: float) -> str:
    return f"{int(v):,}"


# ---------------------------------------------------------------- data

@dataclass
class World:
    uni: dict[int, dict]  # cik -> company record (one 10-K in the library)
    g: dict[int, dict[str, dict]]  # cik -> column -> grounded cell
    raw: dict[int, dict[str, float]]  # cik -> column -> XBRL value (any grounding status), for membership tests
    items: dict[int, list[tuple[str, str]]]  # cik -> [(filing date, 8-K item code)]
    excluded_cells: set = field(default_factory=set)  # (cik, column) never graded in the tasks being made
    eval_excluded: set = field(default_factory=set)  # never graded in eval/test tasks either (benchmark gold only)
    heldout: set = field(default_factory=set)  # companies never graded in training (clean-F1 rows of eval/test)

    def name(self, cik: int) -> str:
        return self.uni[cik]["name"]


def _derive(cs: dict) -> None:
    """Computed percent columns from two grounded cells of the same filing, each with exactly one accepted value."""
    for col, (num, den, how) in DERIVED.items():
        a, b = cs.get(num), cs.get(den)
        if not a or not b:
            continue
        if len(set(json.loads(a["alts"]))) > 1 or len(set(json.loads(b["alts"]))) > 1:
            continue
        x, y = json.loads(a["gold"]), json.loads(b["gold"])
        if not y or abs(y) < 1e6:
            continue
        v = (x - y) / abs(y) * 100 if how == "growth" else x / y * 100
        if how == "ratio" and not (-500 <= v <= 500):
            continue
        cs[col] = {"column": col, "kind": "percent", "gold": json.dumps(round(v, 2)), "alts": "[]", "support": [x, y],
                   "evidence": json.dumps(json.loads(a["evidence"]) + json.loads(b["evidence"])), "accn": a["accn"]}


def load(data: Path, db: Path | None = None) -> World:
    uni = {r["cik"]: r for r in pq.read_table(data / "build" / "universe.parquet").to_pylist()
           if len(json.loads(r["tenk_accns"])) == 1}
    g: dict[int, dict] = defaultdict(dict)
    raw: dict[int, dict] = defaultdict(dict)
    for c in pq.read_table(data / "build" / "grounded_cells.parquet").to_pylist():
        if c["cik"] not in uni or c["column"] not in COLUMNS:
            continue
        if COLUMNS[c["column"]].kind != "text":
            try:
                raw[c["cik"]][c["column"]] = float(json.loads(c["gold"]))
            except (TypeError, ValueError):
                pass
        if c["status"] == "grounded":
            g[c["cik"]][c["column"]] = c
    for cs in g.values():
        _derive(cs)
    items: dict[int, list] = defaultdict(list)
    tick = {u["ticker"]: cik for cik, u in uni.items()}
    p8 = data / "build" / "filings_8k.parquet"
    if p8.exists():
        rows = pq.read_table(p8).to_pylist()
        it = ((r["ticker"], r["filing_date"], r["items"]) for r in rows)
    else:
        con = sqlite3.connect(db or data / "index" / "widesec.sqlite")
        it = con.execute("SELECT ticker, filing_date, items FROM filings WHERE form='8-K'")
    for t, fd, its in it:
        cik = tick.get(t)
        if cik:
            for x in json.loads(its or "[]"):
                items[cik].append((fd, x.replace("Item", "").strip()))
    return World(uni, g, raw, items)


# ---------------------------------------------------------------- selectors

def sic_name(sic: str) -> str:
    return f"{SIC_GROUPS[sic]} (SIC code {sic}{'' if len(sic) == 4 else 'x'})"


class Sel:
    """A row selector: a spec, the matching companies, and how a request says it."""

    def __init__(self, kind: str, params: dict, ciks: list[int], clause: list[str]):
        self.kind, self.params, self.ciks, self.clause = kind, params, sorted(ciks), clause  # clause: noun-phrase variants

    @property
    def key(self) -> str:
        return json.dumps({"kind": self.kind, **self.params}, sort_keys=True)


def _base(w: World, sic: str | None = None) -> list[int]:
    return [c for c, u in w.uni.items() if not sic or u["sic"].startswith(sic)]


def sel_named(w: World, rng: random.Random, ks: list[int] | None = None) -> Sel | None:
    k = rng.choice(ks or [2, 3, 3, 4, 4, 5, 6, 8])
    mode = rng.choice(["industry", "industry", "state", "any"])
    pool = list(w.g)
    if mode == "industry":
        sic = rng.choice([s for s in SIC_GROUPS if len(s) <= 3])
        pool = [c for c in pool if w.uni[c]["sic"].startswith(sic)]
    elif mode == "state":
        st = rng.choice(list(STATE_NAMES))
        pool = [c for c in pool if w.uni[c]["hq_state"] == st]
    if len(pool) < k:
        return None
    ciks = rng.sample(pool, k)
    ref = rng.choice(["name", "name", "ticker", "both"])
    def show(c):
        u = w.uni[c]
        return u["name"] if ref == "name" else u["ticker"] if ref == "ticker" else f"{u['name']} ({u['ticker']})"
    names = [show(c) for c in ciks]
    lst = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    noun = ("the company with ticker " if len(names) == 1 else "the companies with tickers ") + lst if ref == "ticker" else lst
    return Sel("named", {"ciks": sorted(ciks), "ref": ref}, ciks, [noun])


def sel_industry(w: World, rng, lo, hi, with_state=False) -> Sel | None:
    sic = rng.choice(list(SIC_GROUPS))
    rows = _base(w, sic)
    if with_state:
        sts = Counter(w.uni[c]["hq_state"] for c in rows if w.uni[c]["hq_state"] in STATE_NAMES)
        if not sts:
            return None
        st = rng.choice(list(sts))
        rows = [c for c in rows if w.uni[c]["hq_state"] == st]
        if not lo <= len(rows) <= hi:
            return None
        return Sel("industry_state", {"sic": sic, "state": st}, rows,
                   [f"{sic_name(sic)} headquartered in {STATE_NAMES[st]}",
                    f"{STATE_NAMES[st]}-based {sic_name(sic)}"])
    if not lo <= len(rows) <= hi:
        return None
    return Sel("industry", {"sic": sic}, rows, [sic_name(sic)])


def sel_state(w: World, rng, lo, hi) -> Sel | None:
    st = rng.choice(list(STATE_NAMES))
    rows = [c for c, u in w.uni.items() if u["hq_state"] == st]
    if not lo <= len(rows) <= hi:
        sic2 = rng.choice([s for s in SIC_GROUPS if len(s) == 2])
        rows = [c for c in rows if w.uni[c]["sic"].startswith(sic2)]
        if not lo <= len(rows) <= hi:
            return None
        return Sel("industry_state", {"sic": sic2, "state": st}, rows, [f"{sic_name(sic2)} headquartered in {STATE_NAMES[st]}"])
    return Sel("state", {"state": st}, rows, [f"company headquartered in {STATE_NAMES[st]}",
                                              f"company with its principal executive offices in {STATE_NAMES[st]}"])


def sel_city(w: World, rng, lo, hi) -> Sel | None:
    cities = Counter((u["hq_city_record"], u["hq_state"]) for u in w.uni.values() if u["hq_city_record"] and u["hq_state"] in STATE_NAMES)
    opts = [k for k, v in cities.items() if lo <= v <= hi]
    if not opts:
        return None
    city, st = rng.choice(opts)
    rows = [c for c, u in w.uni.items() if u["hq_city_record"] == city and u["hq_state"] == st]
    # the cover page's own city must agree for every company the record puts there
    for c in rows:
        cc = w.g.get(c, {}).get("hq_city")
        if cc and norm_text(json.loads(cc["gold"])) != norm_text(city):
            return None
    return Sel("city", {"city": city, "state": st}, rows,
               [f"company headquartered in {city}, {STATE_NAMES[st]}", f"company whose principal executive offices are in {city}, {STATE_NAMES[st]}"])


def sel_incorporation(w: World, rng, lo, hi) -> Sel | None:
    codes = Counter(u["incorporation_state_record"] for u in w.uni.values() if u["incorporation_state_record"] in STATES)
    code = rng.choice([c for c in codes if c != "DE"] + ["DE"])
    rows = [c for c, u in w.uni.items() if u["incorporation_state_record"] == code]
    sic = None
    if len(rows) > hi:
        sic = rng.choice([s for s in SIC_GROUPS if len(s) <= 3])
        rows = [c for c in rows if w.uni[c]["sic"].startswith(sic)]
    if not lo <= len(rows) <= hi:
        return None
    where = STATES[code]
    pre = f"{sic_name(sic)} " if sic else "company "
    return Sel("incorporation", {"inc": code, "sic": sic}, rows,
               [f"{pre}incorporated in {where}", f"{pre}organized under the laws of {where}"])


def sel_exchange(w: World, rng, lo, hi) -> Sel | None:
    ex = rng.choice(["NYSE", "Nasdaq"])
    sic = rng.choice(list(SIC_GROUPS))
    rows = [c for c in _base(w, sic) if ex in [e.strip() for e in (w.uni[c]["exchanges"] or "").split(",")]]
    if not lo <= len(rows) <= hi:
        return None
    name = "the New York Stock Exchange" if ex == "NYSE" else "Nasdaq"
    return Sel("exchange", {"sic": sic, "exchange": ex}, rows, [f"{sic_name(sic)} whose common stock is listed on {name}"])


def sel_fye(w: World, rng, lo, hi) -> Sel | None:
    m = rng.choice(range(1, 12))
    rows = [c for c, u in w.uni.items() if (u["fiscal_year_end"] or "")[:2] == f"{m:02d}"]
    sic = None
    if len(rows) > hi:
        sic = rng.choice([s for s in SIC_GROUPS if len(s) == 2])
        rows = [c for c in rows if w.uni[c]["sic"].startswith(sic)]
    if not lo <= len(rows) <= hi:
        return None
    pre = f"{sic_name(sic)} " if sic else "company "
    return Sel("fye", {"month": m, "sic": sic}, rows,
               [f"{pre}whose fiscal year ends in {MONTHS[m - 1]}", f"{pre}with a fiscal year ending in {MONTHS[m - 1]}"])


def sel_auditor(w: World, rng, lo, hi) -> Sel | None:
    sic = rng.choice([s for s in SIC_GROUPS if len(s) <= 3])
    base = _base(w, sic)
    auds = {}
    for c in base:
        a = w.g.get(c, {}).get("auditor")
        if not a:
            return None  # an unknown auditor could be a match
        auds[c] = json.loads(a["gold"])
    by = defaultdict(list)
    for c, a in auds.items():
        by[norm_text(a)].append(c)
    opts = [v for v in by.values() if lo <= len(v) <= hi]
    if not opts:
        return None
    rows = rng.choice(opts)
    firm = auds[rows[0]]
    return Sel("auditor", {"sic": sic, "auditor": norm_text(firm)}, rows,
               [f"{sic_name(sic)} audited by {firm}", f"{sic_name(sic)} whose independent auditor is {firm}"])


def sel_event(w: World, rng, lo, hi) -> Sel | None:
    sic = rng.choice(list(SIC_GROUPS))
    code = rng.choice(list(ITEMS))
    win = rng.choice(list(WINDOWS))
    a, b = WINDOWS[win]
    rows = [c for c in _base(w, sic) if any(a <= d <= b and it == code for d, it in w.items.get(c, []))]
    if not lo <= len(rows) <= hi:
        return None
    return Sel("event", {"sic": sic, "item": code, "window": win}, rows,
               [f"{sic_name(sic)} that filed a Form 8-K reporting {ITEMS[code]} between {a} and {b}",
                f"{sic_name(sic)} with a Form 8-K filed between {a} and {b} that reports {ITEMS[code]}"])


def sel_rare_event(w: World, rng, lo, hi) -> Sel | None:
    code = rng.choice(RARE_ITEMS)
    win = rng.choice(["2025", "H1", "H2", "Q1", "Q2", "Q3", "Q4"])
    a, b = WINDOWS[win]
    rows = [c for c in w.uni if any(a <= d <= b and it == code for d, it in w.items.get(c, []))]
    if not lo <= len(rows) <= hi:
        return None
    return Sel("rare_event", {"item": code, "window": win}, rows,
               [f"company that filed a Form 8-K reporting {ITEMS[code]} between {a} and {b}"])


def sel_event_count(w: World, rng, lo, hi) -> Sel | None:
    sic = rng.choice([s for s in SIC_GROUPS if len(s) <= 3])
    code = rng.choice(["8.01", "7.01", "5.02", "1.01", "2.03", "3.02"])
    n = rng.choice([2, 3, 4])
    cnt = {c: sum(1 for d, it in w.items.get(c, []) if it == code and d.startswith("2025")) for c in _base(w, sic)}
    rows = [c for c, k in cnt.items() if k >= n]
    if not lo <= len(rows) <= hi:
        return None
    return Sel("event_count", {"sic": sic, "item": code, "n": n}, rows,
               [f"{sic_name(sic)} that filed at least {n} Forms 8-K reporting {ITEMS[code]} during 2025"])


def sel_threshold(w: World, rng, lo, hi) -> Sel | None:
    sic = rng.choice([s for s in SIC_GROUPS if len(s) <= 3])
    metric = rng.choice(list(METRICS))
    base = _base(w, sic)
    if len(base) < lo or any(metric not in w.raw.get(c, {}) for c in base):
        return None  # membership must be decidable for every company
    vals = {c: w.raw[c][metric] for c in base}
    name, unit = METRICS[metric]
    signed = metric in ("net_income", "operating_cash_flow")
    if signed and rng.random() < 0.5:
        neg = rng.random() < 0.7
        rows = [c for c, v in vals.items() if (v < 0) == neg and v != 0]
        what = {"net_income": ("reported a net loss", "reported positive net income"),
                "operating_cash_flow": ("used cash in operating activities (negative operating cash flow)",
                                        "generated positive cash from operating activities")}[metric][0 if neg else 1]
        if not lo <= len(rows) <= hi:
            return None
        return Sel("sign", {"sic": sic, "metric": metric, "negative": neg}, rows,
                   [f"{sic_name(sic)} that {what} in the fiscal year of its 2025 annual report"])
    cuts = COUNT_CUTS if unit == "count" else MONEY_CUTS
    above = rng.random() < 0.6
    for cut in rng.sample(cuts, len(cuts)):
        if any(abs(abs(v) - cut) < 0.05 * cut for v in vals.values()):
            continue  # too close to call from a rounded print
        rows = [c for c, v in vals.items() if (v > cut if above else v < cut)]
        if lo <= len(rows) <= hi:
            amt = money_words(cut) if unit == "money" else count_words(cut)
            cmp = "above" if above else "below"
            return Sel("threshold", {"sic": sic, "metric": metric, "above": above, "cut": cut}, rows,
                       [f"{sic_name(sic)} whose {name} was {cmp} {amt} in its 2025 annual report",
                        f"{sic_name(sic)} reporting {name} {'of more than' if above else 'of less than'} {amt} (per the 10-K filed in 2025)"])
    return None


def sel_topk(w: World, rng, lo, hi) -> Sel | None:
    sic = rng.choice(list(SIC_GROUPS))
    metric = rng.choice(["revenue", "total_assets", "net_income", "rd", "cash", "equity", "operating_cash_flow"])
    base = _base(w, sic)
    k = rng.randint(max(lo, 3), max(lo, min(hi, 12)))
    if len(base) < k + 3 or any(metric not in w.raw.get(c, {}) for c in base):
        return None
    largest = rng.random() < 0.75
    order = sorted(base, key=lambda c: w.raw[c][metric], reverse=largest)
    a, b = abs(w.raw[order[k - 1]][metric]), abs(w.raw[order[k]][metric])
    if abs(a - b) < 0.03 * max(a, b):
        return None  # the cut must be clear
    name = METRICS[metric][0]
    word = "largest" if largest else "smallest"
    if metric == "net_income":
        word = "most profitable" if largest else "least profitable (largest net loss first)"
    return Sel("topk", {"sic": sic, "metric": metric, "k": k, "largest": largest}, order[:k],
               [f"{k} {sic_name(sic)} with the {word} {name} in their 2025 annual reports"
                if metric != "net_income" else f"{k} {word} {sic_name(sic)} by net income in their 2025 annual reports"])


def sel_union(w: World, rng, lo, hi, parts: list[Sel]) -> Sel | None:
    ciks: list[int] = []
    for p in parts:
        ciks += [c for c in p.ciks if c not in ciks]
    if not lo <= len(ciks) <= hi:
        return None
    clause = "; ".join(f"({i + 1}) {p.clause[0]}" for i, p in enumerate(parts))
    return Sel("union", {"parts": [json.loads(p.key) for p in parts]}, ciks, [f"company in the library that matches any of these descriptions: {clause}"])


# tier -> (selector, weight, row range)
PLAN = {
    "easy": [("named", 1.0, (2, 8))],
    "medium": [("industry", 2, (6, 16)), ("industry_state", 1.5, (5, 16)), ("state", 1, (5, 16)), ("city", 1, (3, 12)),
               ("incorporation", 1, (4, 16)), ("exchange", 1, (5, 16)), ("fye", 1, (4, 16)), ("auditor", 1, (4, 14)),
               ("threshold", 1.5, (4, 16)), ("topk", 1.5, (3, 10)), ("rare_event", 1, (3, 16))],
    "hard": [("industry", 1, (16, 34)), ("event", 2, (12, 34)), ("rare_event", 1, (16, 34)), ("event_count", 1, (8, 30)),
             ("threshold", 1.5, (16, 34)), ("state", 1, (16, 34)), ("incorporation", 1, (16, 34)), ("fye", 1, (16, 34)),
             ("exchange", 1, (16, 34)), ("auditor", 1, (12, 34))],
    "long": [("union", 1, (35, 150))],
    # few cells, each hard to find: computed ratios, growth and proxy pay for 1-3 named companies. The call budget
    # is ample, so reading carefully pays and nothing rewards rushing (FinanceBench-style depth, not breadth)
    "deep": [("named_deep", 1.0, (1, 3))],
}
DEEP_KS = [1, 1, 2, 2, 3]


def draw(w: World, rng: random.Random, kind: str, lo: int, hi: int) -> Sel | None:
    f = {"named": lambda: sel_named(w, rng), "named_deep": lambda: sel_named(w, rng, DEEP_KS), "industry": lambda: sel_industry(w, rng, lo, hi),
         "industry_state": lambda: sel_industry(w, rng, lo, hi, with_state=True), "state": lambda: sel_state(w, rng, lo, hi),
         "city": lambda: sel_city(w, rng, lo, hi), "incorporation": lambda: sel_incorporation(w, rng, lo, hi),
         "exchange": lambda: sel_exchange(w, rng, lo, hi), "fye": lambda: sel_fye(w, rng, lo, hi),
         "auditor": lambda: sel_auditor(w, rng, lo, hi), "event": lambda: sel_event(w, rng, lo, hi),
         "rare_event": lambda: sel_rare_event(w, rng, lo, hi), "event_count": lambda: sel_event_count(w, rng, lo, hi),
         "threshold": lambda: sel_threshold(w, rng, lo, hi), "topk": lambda: sel_topk(w, rng, lo, hi)}
    if kind == "union":
        parts = []
        for _ in range(rng.choice([2, 2, 3, 3, 4]) * 4):
            k2, _, (a, b) = rng.choice(PLAN["hard"] + PLAN["medium"])
            s = draw(w, rng, k2, a, b)
            if s and s.kind != "named" and all(set(s.ciks).isdisjoint(p.ciks) or rng.random() < 0.3 for p in parts):
                parts.append(s)
            if len(parts) >= 2 and sum(len(p.ciks) for p in parts) >= lo:
                break
        return sel_union(w, rng, lo, hi, parts) if len(parts) >= 2 else None
    return f[kind]()


# ---------------------------------------------------------------- columns

# columns whose cells rarely survive grounding (2026-12-06 build: headcount 6 cells, public float 0% grounded, insurer
# premiums 6 cells): never asked for, so a task never leans on a handful of companies
SPARSE = {"employees", "public_float", "premiums_earned"}


def column_pool(w: World, sel: Sel) -> list[str]:
    sics = Counter(w.uni[c]["sic"] for c in sel.ciks)
    bank = sum(v for s, v in sics.items() if s.startswith(BANK_SIC)) > 0.6 * len(sel.ciks)
    insurer = sum(v for s, v in sics.items() if s.startswith(INSURER_SIC)) > 0.6 * len(sel.ciks)
    out = []
    for c in COLUMNS.values():
        if c.hidden or c.id in ("revenue_prev",) or c.id in SPARSE:
            continue
        if c.family == "bank" and not bank or c.family == "insurer" and not insurer:
            continue
        if SELECTOR_FIXES.get(sel.kind) == c.id:
            continue
        out.append(c.id)
    return out


def gold_row(w: World, cik: int, cols: list[str], excluded: set | None = None) -> dict:
    u = w.uni[cik]
    cells = {}
    excluded = w.excluded_cells if excluded is None else excluded
    for c in cols:
        x = w.g.get(cik, {}).get(c)
        if not x or (cik, c) in excluded:
            continue
        e = {"kind": COLUMNS[c].kind, "gold": json.loads(x["gold"]),
             "alts": json.loads(x["alts"]) if isinstance(x["alts"], str) else x["alts"],
             "evidence": json.loads(x["evidence"])[:4], "accn": x["accn"]}
        if "support" in x:
            e["support"] = x["support"]
        cells[c] = e
    row = {"cik": cik, "ticker": u["ticker"], "tickers": [t for t in (u["all_tickers"] or u["ticker"]).split(",") if t],
           "name": u["name"], "cells": cells}
    if cik in w.heldout:
        row["heldout"] = True  # never graded in training: the clean-F1 rows
    return row


def pick_columns(w: World, rng: random.Random, sel: Sel, n_cols: int, deep: bool = False) -> list[str] | None:
    pool = column_pool(w, sel)
    graded = [k for k in sel.ciks if k not in w.heldout]  # held-out companies' rows are listed but never graded
    if len(graded) < max(1 if deep else 2, 0.5 * len(sel.ciks)):
        return None
    n = len(graded)
    cover = {c: sum(1 for k in graded if c in w.g.get(k, {})) / n for c in pool}
    ok = [c for c in pool if cover[c] >= 0.6]
    if len(ok) < n_cols:
        return None
    # text columns: drop any whose most common answer covers > 60% of the rows (guessable)
    def guessable(c):
        if COLUMNS[c].kind != "text" or n < 5:
            return False
        vals = Counter(norm_text(json.loads(w.g[k][c]["gold"])) for k in graded if c in w.g.get(k, {}))
        return vals.most_common(1)[0][1] > 0.6 * sum(vals.values())
    ok = [c for c in ok if not guessable(c)]
    weights = {c: (1.6 if COLUMNS[c].v2 else 1.0) * ((4.0 if deep else 0.6) if c in HEAVY else 1.0)
               * ((0.2 if deep else 0.7) if COLUMNS[c].kind == "text" else 1.0) for c in ok}
    max_heavy = 4 if deep else 2
    cols: list[str] = []
    quota = -(-3 * n_cols // 5) if deep else 0  # deep: at least 60% computed / proxy columns
    if sum(1 for c in ok if c in HEAVY) < quota:
        return None
    while len(cols) < n_cols and len(cols) < len(ok):
        rest = [c for c in ok if c not in cols]
        if sum(1 for x in cols if x in HEAVY) < quota:
            rest = [c for c in rest if c in HEAVY] or rest
        c = rng.choices(rest, [weights[x] for x in rest])[0]
        if c in DERIVED and any(DERIVED[c][0] == x or DERIVED.get(x, (None,))[0] == DERIVED[c][0] for x in cols):
            ok.remove(c)  # one computed column per input at most
            continue
        cols.append(c)
        if sum(1 for x in cols if x in HEAVY) > max_heavy:
            cols.pop()
            ok.remove(c)
    if len(cols) < n_cols:
        return None
    total = sum(1 for k in graded for c in cols if c in w.g.get(k, {}) and (k, c) not in w.excluded_cells)
    if total / (n * n_cols) < 0.75:
        return None
    return cols


# ---------------------------------------------------------------- wording

NOTES = {
    "ceo_pay": "CEO pay is the total compensation of the principal executive officer for the latest year in the "
               "pay-versus-performance table of the company's 2025 proxy statement (DEF 14A)",
    "ceo_name": "the CEO is the principal executive officer named in the pay-versus-performance table of the 2025 proxy statement",
    "revenue_growth": "revenue growth compares the fiscal year in the 2025 annual report with the prior year reported in the same report, in percent",
    "gross_margin": "gross margin = gross profit / total revenue x 100",
    "operating_margin": "operating margin = operating income (loss) / total revenue x 100",
    "net_margin": "net margin = net income (loss) / total revenue x 100",
    "rd_intensity": "R&D intensity = research and development expense / total revenue x 100",
    "liabilities_to_assets": "liabilities to assets = total liabilities / total assets x 100, both at fiscal year end",
    "asset_growth": "asset growth = (total assets at fiscal year end - total assets a year earlier) / total assets a year earlier x 100, both from the same balance sheet",
}
SOURCE = ["as reported in its annual report (Form 10-K) filed in 2025", "from the Form 10-K it filed in 2025",
          "per its 2025 annual report on Form 10-K", "taken from the annual report (10-K) it filed during 2025"]


def col_title(rng, c: str) -> str:
    col = COLUMNS[c]
    return rng.choice([col.title, col.title, *col.alias]) if col.alias else col.title


def col_list(rng, cols: list[str]) -> tuple[str, str]:
    names = [col_title(rng, c) for c in cols]
    style = rng.choice(["prose", "prose", "semicolon", "numbered"])
    if style == "prose" or len(names) == 1:
        return style, (", ".join(names[:-1]) + " and " + names[-1]) if len(names) > 1 else names[0]
    if style == "semicolon":
        return style, "; ".join(names)
    return style, " ".join(f"({i + 1}) {n}" for i, n in enumerate(names))


def word(rng, sel: Sel, cols: list[str]) -> tuple[str, dict]:
    clause = rng.choice(sel.clause)
    style, cl = col_list(rng, cols)
    src = rng.choice(SOURCE)
    has_proxy = any(COLUMNS[c].source == "DEF 14A" for c in cols)
    tail = f" Values other than CEO data come from the 10-K." if has_proxy else ""
    if sel.kind == "named":
        opts = [f"For {clause}, give the {cl}, {src}.",
                f"I need the {cl} for {clause}, {src}.",
                f"Build a table with one row each for {clause}. Columns: {cl}. Use each company's annual report (Form 10-K) filed in 2025.",
                f"Pull the following for {clause} {src}: {cl}."]
    elif sel.kind == "topk":
        opts = [f"Identify the {clause} and give, for each, the {cl}. Rank and report figures {src}.",
                f"Which are the {clause}? For each, list the {cl}, {src}.",
                f"Build a table of the {clause}, with columns {cl}. All figures {src}."]
    elif sel.kind == "union":
        opts = [f"List every {clause}. For each company give its {cl}, {src}.",
                f"Build one table covering every {clause}. Columns: {cl}. Use each company's 2025 annual report (Form 10-K)."]
    else:
        opts = [f"List every {clause} in the library that filed an annual report (Form 10-K) in 2025, with its {cl}, {src}.",
                f"Find all {clause.replace('company ', 'companies ', 1) if clause.startswith('company ') else clause} in the library with a 2025 Form 10-K and give their {cl}.",
                f"Build a table of every {clause} that filed a 10-K in 2025. Columns: {cl}. Figures {src}.",
                f"I'm screening every {clause} with a 10-K filed in 2025 — for each one, pull the {cl}.",
                f"Give me a table: every {clause} in the library that filed a 10-K in 2025, with columns {cl}, {src}."]
    i = rng.randrange(len(opts))
    req = opts[i] + tail
    notes = [NOTES[c] for c in cols if c in NOTES]
    if notes:
        req += " Notes: " + "; ".join(notes) + "."
    if rng.random() < 0.3:
        req += rng.choice([" Give dollar amounts in US dollars.", " Report money in dollars as printed (convert thousands or millions).",
                           " Write one value per cell; cite the filing passage each value comes from."])
    return req, {"opener": f"{sel.kind if sel.kind in ('named', 'topk', 'union') else 'filter'}:{i}", "list": style,
                 "clause": sel.clause.index(clause)}


# ---------------------------------------------------------------- the hard, realistic test set

# Analyst workflows: a coherent column set and how an analyst would put the request. `need`: columns that must be
# present (the rest fill up to 5-7 from `cols` by coverage); `rows`: who it suits ("any", "bank", "insurer").
WORKFLOWS = {
    "peer_comps": {"cols": ["revenue", "revenue_growth", "gross_margin", "operating_margin", "net_margin", "eps_diluted",
                            "rd_intensity", "capex"], "need": ["revenue"], "rows": "any",
                   "ask": ["I'm building a peer comp table for {who}.", "Put together trading comps for {who}.",
                           "We need an operating comparison across {who}."]},
    "credit": {"cols": ["cash", "total_liabilities", "liabilities_to_assets", "long_term_debt", "interest_expense",
                        "operating_cash_flow", "current_assets", "current_liabilities"], "need": ["cash"], "rows": "any",
               "ask": ["Run a liquidity and leverage screen on {who}.", "Credit review: I need balance-sheet risk metrics for {who}.",
                       "Flag financial strain across {who} — pull the liquidity and leverage figures."]},
    "capital_returns": {"cols": ["net_income", "operating_cash_flow", "buybacks", "dividends_paid", "dividends_per_share",
                                 "capex", "diluted_shares"], "need": ["operating_cash_flow"], "rows": "any",
                        "ask": ["How much cash are {who} returning to shareholders?",
                                "Capital allocation review for {who}: cash generated vs. returned and reinvested."]},
    "governance_pay": {"cols": ["ceo_name", "ceo_pay", "auditor", "net_income", "revenue_growth", "incorporation_state",
                                "exchange"], "need": ["ceo_pay"], "rows": "any",
                       "ask": ["Pay-for-performance check on {who}: CEO pay next to results.",
                               "Governance sheet for {who} — who runs them, what they are paid, who audits them."]},
    "bank_health": {"cols": ["deposits", "net_interest_income", "noninterest_income", "credit_loss_provision", "net_income",
                             "equity", "total_assets", "eps_diluted"], "need": ["net_interest_income"], "rows": "bank",
                    "ask": ["Bank health dashboard for {who}.", "Compare funding, earnings and credit costs across {who}."]},
    "insurer_review": {"cols": ["net_income", "total_assets", "equity", "eps_diluted", "dividends_per_share", "cash",
                                "income_tax", "investing_cash_flow"], "need": ["net_income"], "rows": "insurer",
                       "ask": ["Insurer comparison for {who}: premiums, profitability and capital."]},
    "growth_investment": {"cols": ["revenue", "revenue_growth", "asset_growth", "rd", "capex", "stock_comp", "d_and_a",
                                   "goodwill"], "need": ["revenue_growth"], "rows": "any",
                          "ask": ["Who is investing for growth among {who}? Pull growth and investment metrics.",
                                  "Growth screen across {who}."]},
    "working_capital": {"cols": ["receivables", "inventory", "accounts_payable", "current_assets", "current_liabilities",
                                 "cost_of_revenue", "revenue"], "need": ["current_assets"], "rows": "any",
                        "ask": ["Working-capital review for {who}.", "Compare receivables, inventory and payables across {who}."]},
}
TEST_SELECTORS = [("threshold", 2, (20, 60)), ("industry", 1.5, (25, 70)), ("event", 1.5, (20, 60)),
                  ("exchange", 1, (20, 60)), ("state", 1, (25, 70)), ("auditor", 1, (15, 50)), ("topk", 0.5, (12, 12)),
                  ("union", 2, (60, 150))]


def workflow_columns(w: World, rng, sel: Sel, wf: dict) -> list[str] | None:
    sics = Counter(w.uni[c]["sic"] for c in sel.ciks)
    bank = sum(v for s, v in sics.items() if s.startswith(BANK_SIC)) > 0.6 * len(sel.ciks)
    insurer = sum(v for s, v in sics.items() if s.startswith(INSURER_SIC)) > 0.6 * len(sel.ciks)
    if wf["rows"] == "bank" and not bank or wf["rows"] == "insurer" and not insurer:
        return None
    n = len(sel.ciks)
    fixed = SELECTOR_FIXES.get(sel.kind)
    cover = {c: sum(1 for k in sel.ciks if c in w.g.get(k, {}) and (k, c) not in w.eval_excluded) / n
             for c in wf["cols"] if c != fixed}
    # balance-sheet and cash-flow cells ground less often (~40-60%), so a 12-150 company set rarely has five workflow
    # columns at 60%: take columns graded for >= 45% of rows, 60% overall (ungraded cells are neutral in the grade)
    if any(cover.get(c, 0) < 0.45 for c in wf["need"]):
        return None
    def guessable(c):  # a near-constant text column (Delaware, Nasdaq) is a free guess, not research
        if COLUMNS[c].kind != "text":
            return False
        vals = Counter(norm_text(json.loads(w.g[k][c]["gold"])) for k in sel.ciks if c in w.g.get(k, {}))
        return bool(vals) and vals.most_common(1)[0][1] > 0.6 * sum(vals.values())
    ok = sorted((c for c, v in cover.items() if v >= 0.45 and not guessable(c)), key=lambda c: -cover[c])
    k = min(len(ok), rng.choice([5, 6, 6, 7]))
    if k < 5:
        return None
    cols = list(wf["need"]) + [c for c in ok if c not in wf["need"]][: k - len(wf["need"])]
    total = sum(1 for kk in sel.ciks for c in cols if c in w.g.get(kk, {}) and (kk, c) not in w.eval_excluded)
    return cols if total / (n * len(cols)) >= 0.6 else None


def generate_test(w: World, n: int, seed: int, eval_frac: float, prefix: str = "v2-test-") -> tuple[list[dict], Counter]:
    """Hard tasks shaped like analyst work: 5-7 coherent columns from one workflow, 12-150 companies, only on
    universes held out of training (`held_out`), several definitions to apply. Wording opens with the analyst's
    purpose, then states every constraint."""
    rng = random.Random(seed + 7)
    out, seen, stats = [], set(), Counter()
    tries = 0
    while len(out) < n and tries < n * 3000:
        tries += 1
        kind, _, (lo, hi) = rng.choices(TEST_SELECTORS, [x[1] for x in TEST_SELECTORS])[0]
        sel = draw(w, rng, kind, lo, hi)
        if not sel or not held_out(sel.key, eval_frac):
            stats["not_held_out" if sel else f"miss:{kind}"] += 1
            continue
        if sel.key in seen:  # one test task per company set
            continue
        t = make_test_task(w, rng, sel, f"{prefix}{len(out) + 1:04d}", stats)
        if t:
            seen.add(sel.key)
            out.append(t)
    return out, stats


def make_test_task(w: World, rng, sel: Sel, task_id: str, stats: Counter | None = None,
                   full: set | None = None) -> dict | None:
    """One workflow-shaped hard task on a held-out selector, every cell graded, held-out-company rows marked.
    `full`: workflows already at their share of the test set."""
    fits = [(n, wf) for n, wf in WORKFLOWS.items() if not full or n not in full]
    rng.shuffle(fits)
    for name, wf in fits:
        cols = workflow_columns(w, rng, sel, wf)
        if cols:
            break
        if stats is not None:
            stats[f"cols:{name}"] += 1
    else:
        return None
    spec = {"type": sel.kind, **sel.params, "columns": sorted(cols)}
    rows = [gold_row(w, c, cols, w.eval_excluded) for c in sel.ciks]
    req, wording = word(rng, sel, cols)
    purpose = rng.choice(wf["ask"]).format(who="the companies below" if sel.kind == "named" else "this group")
    t = {"tier": "test", "workflow": name, "selector": sel.kind, "spec": spec, "columns": cols, "rows": rows,
         "request": purpose + " " + req, "wording": wording, "n_rows": len(rows),
         "n_cells": sum(len(r["cells"]) for r in rows)}
    t["coverage"] = round(t["n_cells"] / (len(rows) * len(cols)), 3)
    t["clean_cells"] = sum(len(r["cells"]) for r in rows if r.get("heldout"))
    t["id"] = task_id
    return t


# ---------------------------------------------------------------- driver

def n_cols_for(rng, tier: str) -> int:
    return rng.choice({"easy": [1, 2, 2, 3, 3, 4], "medium": [2, 3, 3, 4, 5], "hard": [3, 3, 4, 4, 5, 6],
                       "long": [3, 4, 4, 5, 6], "deep": [3, 3, 4, 4, 5]}[tier])


def held_out(key: str, frac: float) -> bool:
    return frac > 0 and int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def generate(w: World, n: int, seed: int, mix: dict, exclude_specs: set, eval_frac: float, per_universe: int = 4,
             prefix: str = "v2-", eval_max: int = 800, test_n: int = 0, test: list | None = None):
    rng = random.Random(seed)
    out, ev = [], []
    seen: set = set(exclude_specs)
    uses: Counter = Counter()
    stats: Counter = Counter()
    tiers = list(mix)
    budget = {t: int(round(n * mix[t])) for t in tiers}
    made = Counter()
    tries = 0
    while sum(made.values()) < n and tries < n * 400:
        tries += 1
        open_t = [t for t in tiers if made[t] < budget[t]]
        if not open_t:
            break
        tier = rng.choice(open_t)
        kind, _, (lo, hi) = rng.choices(PLAN[tier], [p[1] for p in PLAN[tier]])[0]
        sel = draw(w, rng, kind, lo, hi)
        if not sel:
            stats[f"miss:{kind}"] += 1
            continue
        if uses[sel.key] >= per_universe:
            stats["universe_cap"] += 1
            continue
        n_union = sum(t["selector"] == "union" for t in test) if test is not None else 0
        if (test is not None and len(test) < test_n and held_out(sel.key, eval_frac) and len(sel.ciks) >= 12
                and sel.kind != "named" and not (sel.kind == "union" and n_union >= test_n // 2)
                and sel.key not in {json.dumps({"kind": t["selector"], **{k: v for k, v in t["spec"].items() if k not in ("type", "columns")}}, sort_keys=True) for t in test}):
            # a large held-out company set: the hard test set takes it first (workflow columns, all cells graded);
            # each workflow at most an even share, unions at most half, so no one kind of task dominates
            per_wf = Counter(t["workflow"] for t in test)
            cap = -(-test_n // (len(WORKFLOWS) - 2))  # bank and insurer sets are rare: share over the other six
            full = {k for k, v in per_wf.items() if v >= cap}
            tt = make_test_task(w, rng, sel, f"{prefix}test-{len(test) + 1:04d}", stats, full)
            if tt:
                uses[sel.key] = per_universe  # never reused for the eval pool
                test.append(tt)
                continue
        cols = pick_columns(w, rng, sel, n_cols_for(rng, tier), deep=tier == "deep")
        if not cols:
            stats[f"cols:{kind}"] += 1
            continue
        spec = {"type": sel.kind, **sel.params, "columns": sorted(cols)}
        key = json.dumps(spec, sort_keys=True)
        if key in seen:
            stats["dup"] += 1
            continue
        seen.add(key)
        uses[sel.key] += 1
        rows = [gold_row(w, c, cols) for c in sel.ciks]
        req, wording = word(rng, sel, cols)
        t = {"tier": tier, "selector": sel.kind, "spec": spec, "columns": cols, "rows": rows, "request": req,
             "wording": wording, "n_rows": len(rows), "n_cells": sum(len(r["cells"]) for r in rows)}
        t["coverage"] = round(t["n_cells"] / (len(rows) * len(cols)), 3)
        if held_out(sel.key, eval_frac):  # never trained on; the first `eval_max` become the eval pool
            if len(ev) < eval_max:  # every cell graded (held-out companies included)
                t["rows"] = [gold_row(w, c, cols, w.eval_excluded) for c in sel.ciks]
                t["n_cells"] = sum(len(r["cells"]) for r in t["rows"])
                t["coverage"] = round(t["n_cells"] / (len(t["rows"]) * len(cols)), 3)
                t["clean_cells"] = sum(len(r["cells"]) for r in t["rows"] if r.get("heldout"))
                t["id"] = f"{prefix}eval-{tier}-{len(ev) + 1:05d}"
                ev.append(t)
            continue
        made[tier] += 1
        t["id"] = f"{prefix}{tier}-{made[tier]:05d}"
        out.append(t)
        if len(out) % 1000 == 0:
            print(f"{len(out)} tasks ({dict(made)}), {tries} tries", flush=True)
    return out, ev, stats


def strip_cells(tasks: list[dict], cells: set) -> int:
    n = 0
    for t in tasks:
        for r in t["rows"]:
            for c in [c for c in r["cells"] if (r["cik"], c) in cells]:
                del r["cells"][c]
                n += 1
        t["n_cells"] = sum(len(r["cells"]) for r in t["rows"])
    return n


def diversity(tasks: list[dict]) -> dict:
    def top(cnt, k=12):
        return dict(cnt.most_common(k))
    rows = sorted(t["n_rows"] for t in tasks)
    return {"tasks": len(tasks), "by_tier": dict(Counter(t["tier"] for t in tasks)),
            "by_selector": dict(Counter(t["selector"] for t in tasks)),
            "columns_used": len({c for t in tasks for c in t["columns"]}),
            "column_counts": top(Counter(c for t in tasks for c in t["columns"]), 70),
            "companies": len({r["cik"] for t in tasks for r in t["rows"]}),
            "distinct_universes": len({json.dumps({k: v for k, v in t["spec"].items() if k != "columns"}, sort_keys=True) for t in tasks}),
            "distinct_requests_prefix40": len({t["request"][:40] for t in tasks}),
            "rows_quantiles": [rows[int(q * (len(rows) - 1))] for q in (0, .25, .5, .75, .9, 1)] if rows else [],
            "openers": top(Counter(t["wording"]["opener"] for t in tasks), 30)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--db", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-out", default="")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", default="easy=0.2,medium=0.35,hard=0.3,long=0.15")
    ap.add_argument("--eval-frac", type=float, default=0.10, help="share of selector universes held out for eval/test")
    ap.add_argument("--holdout-companies", type=float, default=0.25, help="share of companies never graded in training")
    ap.add_argument("--per-universe", type=int, default=4)
    ap.add_argument("--test-n", type=int, default=0, help="hard analyst-workflow test tasks (held-out universes)")
    ap.add_argument("--test-out", default="")
    ap.add_argument("--exclude", nargs="*", action="extend", default=[],
                    help="benchmark task files (.jsonl or .jsonl.gz; repeatable, so held-out dev/test sets add to the "
                         "benchmark): specs never generated, gold cells ungraded")
    a = ap.parse_args()
    w = load(Path(a.data), Path(a.db) if a.db else None)
    print(f"companies {len(w.uni)}, with grounded cells {len(w.g)}, grounded cells "
          f"{sum(len(v) for v in w.g.values())}, 8-K filers {len(w.items)}")
    print("grounded cells per column:", dict(Counter(c for cs in w.g.values() for c in cs).most_common()))
    specs, bench_cells = set(), set()
    for f in a.exclude:
        for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            b = json.loads(l)
            specs.add(json.dumps(b["spec"], sort_keys=True))
            bench_cells |= {(r["cik"], c) for r in b["rows"] for c in b["columns"]}
    # Held out by company, not by cell: with ~900 companies, stripping every eval cell from training left almost
    # nothing to train on (2026-12-06 v2b: 728 tasks). A hashed `--holdout-companies` share of companies is never
    # graded in training (still listed as rows when a filter matches them); eval and test tasks grade every cell and
    # mark those rows, so their clean F1 counts only answers training never rewarded.
    w.heldout = {c for c in w.uni if held_out(f"company:{c}", a.holdout_companies)}
    w.eval_excluded = bench_cells
    w.excluded_cells = bench_cells | {(c, col) for c in w.heldout for col in COLUMNS}
    print(f"held-out companies: {len(w.heldout)} of {len(w.uni)}")
    mix = {k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))}
    test: list = []
    out, ev, stats = generate(w, a.n, a.seed, mix, specs, a.eval_frac, a.per_universe, test_n=a.test_n, test=test)
    print(f"test set: {len(test)} tasks (workflows {dict(Counter(t['workflow'] for t in test))})")
    print(f"misses {dict(stats.most_common(20))}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for t in out:
            f.write(json.dumps(t) + "\n")
    if a.eval_out:
        with open(a.eval_out, "w") as f:
            for t in ev:
                f.write(json.dumps(t) + "\n")
    if a.test_out and test:
        with open(a.test_out, "w") as f:
            for t in test:
                f.write(json.dumps(t) + "\n")
    rep = {"train": diversity(out), "eval": diversity(ev), "test": diversity(test) if test else {},
           "test_workflows": dict(Counter(t["workflow"] for t in test))}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["train"], indent=1))


if __name__ == "__main__":
    main()
