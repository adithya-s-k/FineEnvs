"""The env: a library of 2025 SEC filings, EDGAR-shaped tools over it, and a team's shared table and board.

`Library` is read-only and shared by every episode. `Episode` is one task for one team: the shared table, the board,
the set of chunks the team has been shown, per-agent turn counts, and the grade at the end. Tools return plain text,
like the pages a person would read; none of them returns an XBRL value, the gold table or a score.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field

from .columns import COLUMNS
from .grader import Cell, Grade, Resolver, Row, grade
from .numbers import norm_text, parse_agent_number

PAGE_CHARS = 7000  # one open_filing page
SNIPPET_TOKENS = 40
MAX_OUT = 9000


def _clip(s: str, n: int = MAX_OUT) -> str:
    return s if len(s) <= n else s[:n] + f"\n[... cut at {n} characters]"


class Library:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        con = self.con
        self.companies = [dict(zip(("ticker", "cik", "name", "sic", "sic_description", "state", "former_names",
                                    "n_filings", "forms"), r))
                          for r in con.execute("SELECT ticker,cik,name,sic,sic_description,state,former_names,n_filings,forms FROM companies")]
        by_cik: dict[int, dict] = {}
        for c in self.companies:
            c["former_names"] = json.loads(c["former_names"] or "[]")
            if c["cik"]:
                e = by_cik.setdefault(int(c["cik"]), {"cik": int(c["cik"]), "name": c["name"], "tickers": [],
                                                      "former_names": c["former_names"]})
                e["tickers"].append(c["ticker"])
        self.resolver = Resolver([{"cik": k, "name": v["name"], "tickers": v["tickers"], "former_names": v["former_names"]}
                                  for k, v in by_cik.items()])
        self.cik_tickers = {k: v["tickers"] for k, v in by_cik.items()}

    @property
    def con(self) -> sqlite3.Connection:
        c = getattr(self._local, "con", None)
        if c is None:
            c = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
            self._local.con = c
        return c

    # ---- tools ----
    def company_search(self, query: str = "", state: str = "", industry_code: str = "", page: int = 1) -> str:
        q, args = "SELECT ticker,cik,name,sic,sic_description,state,forms FROM companies WHERE 1=1", []
        if query:
            q += " AND (lower(name) LIKE ? OR upper(ticker)=? OR lower(former_names) LIKE ? OR lower(sic_description) LIKE ?)"
            like = f"%{query.lower()}%"
            args += [like, query.upper(), like, like]
        if state:
            q += " AND upper(state)=?"
            args.append(state.upper().strip())
        if industry_code:
            q += " AND sic LIKE ?"
            args.append(f"{str(industry_code).strip()}%")
        rows = self.con.execute(q + " ORDER BY name", args).fetchall()
        page = max(1, int(page or 1))
        sel = rows[(page - 1) * 10 : page * 10]
        if not rows:
            return "No companies match."
        out = [f"{len(rows)} companies match; page {page} of {(len(rows) + 9) // 10}:"]
        for t, cik, name, sic, desc, st, forms in sel:
            f = json.loads(forms)
            fs = ", ".join(f"{k} x{v}" for k, v in sorted(f.items(), key=lambda kv: -kv[1])[:5])
            out.append(f"- {name} | ticker {t} | CIK {cik} | SIC {sic} {desc} | state {st} | 2025 filings: {fs}")
        return "\n".join(out)

    def list_filings(self, ticker: str, form: str = "") -> str:
        q, args = "SELECT accn,form,filing_date,n_chunks,items,company FROM filings WHERE ticker=?", [ticker.upper().strip()]
        if form:
            q += " AND form=?"
            args.append(form.strip().upper().replace("10K", "10-K"))
        rows = self.con.execute(q + " ORDER BY filing_date", args).fetchall()
        if not rows:
            return f"No filings for ticker {ticker!r}" + (f" with form {form}" if form else "") + ". Check the ticker with company_search."
        out = [f"{rows[0][5]} ({ticker.upper()}): {len(rows)} filings in 2025"]
        for accn, fm, fd, n, items, _ in rows[:60]:
            it = json.loads(items or "[]")
            out.append(f"- {fd} {fm} accession {accn} ({n} chunks)" + (f" items: {', '.join(it)}" if it else ""))
        if len(rows) > 60:
            out.append(f"[{len(rows) - 60} more; filter by form]")
        return "\n".join(out)

    @staticmethod
    def _fts_query(q: str, mode: str) -> str:
        phrases = re.findall(r'"([^"]+)"', q)
        rest = re.sub(r'"[^"]+"', " ", q)
        words = [w for w in re.findall(r"[A-Za-z0-9]+", rest) if len(w) > 1]
        parts = [f'"{p.replace(chr(34), "")}"' for p in phrases] + [f'"{w}"' for w in words]
        return f" {mode} ".join(parts)

    def full_text_search(self, query: str, form: str = "", ticker: str = "", date_from: str = "", date_to: str = "",
                         page: int = 1, industry_code: str = "") -> tuple[str, list[str]]:
        page = max(1, int(page or 1))
        rows, mode = [], "AND"
        filt = ""
        if ticker:
            filt += ' AND ticker : "' + re.sub(r"[^A-Za-z0-9]", " ", ticker).strip() + '"'
        elif industry_code:
            code = re.sub(r"[^0-9]", "", str(industry_code))
            ticks = [t for (t,) in self.con.execute("SELECT ticker FROM companies WHERE sic LIKE ?", (f"{code}%",))]
            if not code or not ticks:
                return f"No companies with industry code {industry_code!r}.", []
            filt += " AND ticker : (" + " OR ".join('"' + re.sub(r"[^A-Za-z0-9]", " ", t).strip() + '"' for t in ticks) + ")"
        if form:
            filt += ' AND form : "' + re.sub(r"[^A-Za-z0-9]", " ", form).strip() + '"'
        for mode in ("AND", "OR"):
            fq = self._fts_query(query, mode)
            if not fq:
                return "Empty query.", []
            match = f"text : ({fq}){filt}"
            q = ("SELECT c.chunk_id,c.company,c.ticker,c.form,c.filing_date,c.accn,"
                 f"snippet(fts,0,'[',']',' … ',{SNIPPET_TOKENS}) FROM fts JOIN chunks c ON c.rowid=fts.rowid "
                 "WHERE fts MATCH ?")
            args: list = [match]
            if form:  # the indexed form column matches "10-K" also inside "10-K/A": keep exact forms only
                q += " AND c.form=?"
                args.append(form.strip().upper())
            if date_from:
                q += " AND c.filing_date>=?"
                args.append(date_from)
            if date_to:
                q += " AND c.filing_date<=?"
                args.append(date_to)
            q += " ORDER BY rank LIMIT 10 OFFSET ?"
            args.append((page - 1) * 10)
            try:
                rows = self.con.execute(q, args).fetchall()
            except sqlite3.OperationalError as e:
                return f"Search error: {e}", []
            if rows or mode == "OR":
                break
        if not rows:
            return "No results.", []
        out = [f"Results {(page - 1) * 10 + 1}-{(page - 1) * 10 + len(rows)}" + (" (no chunk has every word; showing chunks with any)" if mode == "OR" else "") + ":"]
        for cid, comp, t, fm, fd, accn, snip in rows:
            out.append(f"- chunk {cid} | {comp} ({t}) | {fm} filed {fd} | accession {accn}\n  {' '.join(snip.split())}")
        return "\n".join(out), [r[0] for r in rows]

    def open_filing(self, accession: str, page: int = 1) -> tuple[str, list[str]]:
        rows = self.con.execute("SELECT chunk_id,text,company,form,filing_date,ticker FROM chunks WHERE accn=? ORDER BY chunk_i",
                                (accession.strip(),)).fetchall()
        if not rows:
            return f"No filing with accession {accession!r}.", []
        pages, cur, size = [], [], 0
        for r in rows:
            if cur and size + len(r[1]) > PAGE_CHARS:
                pages.append(cur)
                cur, size = [], 0
            cur.append(r)
            size += len(r[1])
        pages.append(cur)
        page = min(max(1, int(page or 1)), len(pages))
        head = f"{rows[0][2]} ({rows[0][5]}) {rows[0][3]} filed {rows[0][4]}, accession {accession}: page {page} of {len(pages)}"
        body = "\n\n".join(f"=== chunk {cid} ===\n{text}" for cid, text, *_ in pages[page - 1])
        return _clip(head + "\n\n" + body, PAGE_CHARS + 2500), [r[0] for r in pages[page - 1]]

    def read_chunk(self, chunk_id: str) -> tuple[str, list[str]]:
        r = self.con.execute("SELECT accn,chunk_i,text,company,form,filing_date FROM chunks WHERE chunk_id=?", (chunk_id.strip(),)).fetchone()
        if not r:
            return f"No chunk {chunk_id!r}.", []
        accn, ci, text, comp, fm, fd = r
        nb = self.con.execute("SELECT chunk_id,chunk_i FROM chunks WHERE accn=? AND chunk_i IN (?,?) ORDER BY chunk_i",
                              (accn, ci - 1, ci + 1)).fetchall()
        prev = next((c for c, i in nb if i == ci - 1), None)
        nxt = next((c for c, i in nb if i == ci + 1), None)
        return _clip(f"chunk {chunk_id} | {comp} {fm} filed {fd} | accession {accn}\nprevious: {prev}  next: {nxt}\n\n{text}"), [chunk_id]

    def find_in_filing(self, accession: str, text: str) -> tuple[str, list[str]]:
        needle = text.strip().lower()
        if len(needle) < 3:
            return "Search text must be at least 3 characters.", []
        rows = self.con.execute("SELECT chunk_id,text FROM chunks WHERE accn=? AND instr(lower(text), ?)>0 ORDER BY chunk_i",
                                (accession.strip(), needle)).fetchall()
        if not rows:
            return f"No match for {text!r} in accession {accession}.", []
        out, ids = [f"{len(rows)} chunks contain {text!r}:"], []
        for cid, t in rows[:15]:
            low = t.lower()
            hits, start = [], 0
            while len(hits) < 3:
                i = low.find(needle, start)
                if i < 0:
                    break
                hits.append(" ".join(t[max(0, i - 160) : i + len(needle) + 240].split()))
                start = i + len(needle)
            out.append(f"- chunk {cid}: " + " … ".join(hits))
            ids.append(cid)
        return _clip("\n".join(out)), ids

    def chunk_lookup(self, chunk_id: str, window: int = 1):
        """(ticker, text) for grading a citation: the cited chunk plus `window` chunks on each side in the same
        filing, since a filing page shows several chunks and tables can cross a chunk edge."""
        r = self.con.execute("SELECT ticker,text,accn,chunk_i FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        if not r:
            return None
        if not window:
            return (r[0], r[1])
        rows = self.con.execute("SELECT text FROM chunks WHERE accn=? AND chunk_i BETWEEN ? AND ? ORDER BY chunk_i",
                                (r[2], r[3] - window, r[3] + window)).fetchall()
        return (r[0], "\n".join(x[0] for x in rows))


@dataclass
class BoardMsg:
    i: int
    sender: str
    text: str


def _same_value(a: str, b: str) -> bool:
    """Two values the grader cannot tell apart: numbers within its 1% tolerance (same sign), or text that normalises
    alike. A teammate rewriting such a value would take the cell's credit without changing the table."""
    x, y = parse_agent_number(a), parse_agent_number(b)
    if x is not None and y is not None:
        if x == 0 or y == 0:
            return x == y
        return (x > 0) == (y > 0) and abs(x - y) <= 0.01 * max(abs(x), abs(y))
    return norm_text(a) == norm_text(b)


SPAWN_MAX_AGENTS = 8  # a spawn swarm's size cap, its depth cap below agent1, and the fewest calls a copy can get
SPAWN_MAX_DEPTH = 2
SPAWN_MIN_CALLS = 5
# A spawn swarm agent's own research calls (0: no cap). With a cap, agent1 can use the rest of the pool only by
# handing it to copies, so a policy that would rather work alone has to split the work.
SPAWN_OWN_CAP = int(os.environ.get("WIDESEC_SPAWN_OWN_CAP", "0") or 0)
# Strict submit (training only): once an agent's research calls are used up, only submit runs, and the cells of an agent
# that ends without calling submit itself are not graded. Removes the safety net (write after the budget, automatic
# submit with the table kept) that let agents search to the last call; on single-answer benchmarks that habit leaves
# questions unanswered.
STRICT_SUBMIT = os.environ.get("WIDESEC_STRICT_SUBMIT", "") not in ("", "0")
OWN_CAPPED = ("company_search", "list_filings", "full_text_search", "open_filing", "read_chunk", "find_in_filing", "read_table")


@dataclass
class Episode:
    """One task for one team. `agents` are names like "agent1"; `board=False` makes post/read_board unavailable."""

    task: dict
    lib: Library
    agents: list[str]
    board: bool = True
    rows: list[Row] = field(default_factory=list)
    msgs: list[BoardMsg] = field(default_factory=list)
    read_upto: dict[str, int] = field(default_factory=dict)
    seen: set[str] = field(default_factory=set)
    submitted: set[str] = field(default_factory=set)
    log: list[dict] = field(default_factory=list)
    malformed: int = 0
    verifiers: frozenset = frozenset()  # agents that may only check, correct or clear rows already in the table
    workers: tuple = ()  # agents whose found cells count for the collaboration balance (default: every agent)
    spawn_pool: int = 0  # > 0: a spawn swarm; agent1 starts with this many research calls and may hand them out
    closed: bool = False  # set when the table is graded: later writes are refused
    dropped: set = field(default_factory=set)  # strict submit: agents that ended without submitting; their cells go

    def __post_init__(self):
        self.agents = list(self.agents)
        self.read_upto = {a: 0 for a in self.agents}
        self.seen_by = {a: set() for a in self.agents}  # chunks each agent was shown itself (credit for a find)
        self.seen_full: set[str] = set()  # chunks shown in full or as lines (open, read, find), not only as a snippet
        self._lock = threading.Lock()
        # the research-call ledger of a spawn swarm: allotted calls, calls used, depth, assigned companies, spawn tree
        self.budget: dict[str, int] = {self.agents[0]: self.spawn_pool} if self.spawn_pool else {}
        self.used: dict[str, int] = {a: 0 for a in self.agents}
        self.own: dict[str, int] = {}  # each agent's own research tool calls (see SPAWN_OWN_CAP)
        self.depth: dict[str, int] = {self.agents[0]: 0} if self.spawn_pool else {}
        self.assigned: dict[str, set] = {}
        self.spawns: list[dict] = []  # {parent, child, companies, calls, brief, parent_used}
        self.start_at: dict[str, int] = {self.agents[0]: 0} if self.spawn_pool else {}
        # every stored write and clear, per row and column, in order: the leave-one-out counterfactual replays it
        self.history: dict[int, dict[str, list[tuple[str, Cell | None]]]] = {}

    # ---- the spawn swarm ----
    def spawn(self, agent: str, brief: str, companies, calls) -> str:
        """Start a copy of `agent` with a fresh context on `companies`, handing it `calls` of the caller's remaining
        research calls (the team's pool is fixed: spawning divides it, never adds to it)."""
        if not self.spawn_pool:
            raise ValueError("spawn is not available in this setup")
        if isinstance(companies, str):
            companies = [c.strip() for c in companies.split(",") if c.strip()]
        if not isinstance(companies, list) or not companies or not all(isinstance(c, str) and c.strip() for c in companies):
            raise ValueError("companies must be a non-empty list of company names or tickers")
        companies = [re.sub(r"[\[\]]", "", c).strip()[:80] for c in companies]  # no fake [spawned:...] tags
        if not all(companies):
            raise ValueError("companies must be a non-empty list of company names or tickers")
        calls = int(calls)
        with self._lock:
            if len(self.agents) >= SPAWN_MAX_AGENTS:
                return f"Not started: the team already has {SPAWN_MAX_AGENTS} agents."
            if agent in self.submitted or self.closed:
                return "Not started: you have already submitted."
            if self.depth.get(agent, 0) + 1 > SPAWN_MAX_DEPTH:
                return f"Not started: agents {SPAWN_MAX_DEPTH} levels below agent1 cannot start copies."
            left = self.budget.get(agent, 0) - self.used.get(agent, 0)
            if calls < SPAWN_MIN_CALLS or calls > left - 1:
                return (f"Not started: give between {SPAWN_MIN_CALLS} and {max(SPAWN_MIN_CALLS, left - 1)} calls "
                        f"(you have {left} left and keep at least 1).")
            keys = {}
            for c in companies:
                cik = self.lib.resolver.resolve(c)
                keys[cik if cik is not None else c.strip().lower()] = c.strip()
            for other, own in self.assigned.items():
                if other == agent or other in self.submitted:
                    continue
                clash = [keys[k] for k in keys if k in own]
                if clash:
                    return f"Not started: {', '.join(clash)} already assigned to {other}."
            child = f"agent{len(self.agents) + 1}"
            self.agents.append(child)
            self.read_upto[child] = 0
            self.seen_by[child] = set()
            self.used[child] = 0
            self.budget[child] = calls
            self.budget[agent] -= calls
            self.depth[child] = self.depth.get(agent, 0) + 1
            self.assigned[child] = set(keys)
            if agent in self.assigned:
                self.assigned[agent] -= set(keys)
            self.start_at[child] = self.start_at.get(agent, 0) + self.used.get(agent, 0)
            self.spawns.append({"parent": agent, "child": child, "companies": list(keys.values()), "keys": list(keys),
                                "calls": calls,
                                "brief": str(brief)[:1000], "parent_used": self.used.get(agent, 0),
                                "depth": self.depth[child]})
            names = ", ".join(keys.values())
            self.msgs.append(BoardMsg(len(self.msgs), agent, f"[started {child} on {names} with {calls} calls] {str(brief)[:300]}"))
        return (f"Started {child} on {names} with {calls} research calls; you have {left - calls - 1} left. "
                f"[spawned:{child}]")

    def spawn_info(self, agent: str) -> dict | None:
        return next((x for x in self.spawns if x["child"] == agent), None)

    def count_call(self, agent: str) -> None:
        """A research call that failed before it reached a tool (malformed): it still uses the agent's budget."""
        with self._lock:
            self.used[agent] = self.used.get(agent, 0) + 1

    def remaining(self, agent: str) -> int | None:
        """Research calls an agent of a spawn swarm has left (None outside a spawn swarm)."""
        if not self.spawn_pool:
            return None
        return self.budget.get(agent, 0) - self.used.get(agent, 0)

    def spawn_stats(self) -> dict:
        crit = max((self.start_at.get(a, 0) + self.used.get(a, 0) for a in self.agents), default=0)
        return {"agents": len(self.agents), "spawns": len(self.spawns),
                "max_depth": max(self.depth.values(), default=0), "critical_path": crit,
                "calls_used": sum(self.used.values()), "pool": self.spawn_pool, "tree": self.spawns}

    def allocation(self, per_cell: list[dict]) -> dict:
        """How well a spawn swarm split the request (graded against the task's company list; logs, audits and an
        optional reward term): `plan_coverage` share of the request's companies handed to some copy, `plan_precision`
        share of handed-out companies that belong to the request, `claimed` share of the request's companies either handed out or written by agent1 itself, `delivered` share of
        the handed-out request
        companies that ended with a correct cell, `covered` share of all request companies with a correct cell,
        `empty_copies` copies with no correct cell, plus companies and calls per copy and calls per company."""
        gold = {r["cik"] for r in self.task.get("rows", [])}
        handed = [k for s in self.spawns for k in s.get("keys", [])]
        hit = {k for k in handed if k in gold}
        root = self.agents[0] if self.agents else ""
        claimed = hit | {pc.get("cik") for pc in per_cell if pc.get("agent") == root and pc.get("cik") in gold}
        ok_rows = {pc.get("cik") for pc in per_cell if pc.get("ok")}
        ok_by_agent: dict[str, int] = {}
        for pc in per_cell:
            if pc.get("ok"):
                ok_by_agent[pc.get("agent")] = ok_by_agent.get(pc.get("agent"), 0) + 1
        n = len(self.spawns)
        # discovery (team level, for the `discovery_weight` reward): which of the request's companies the team found,
        # handed out or wrote a row for, against companies it named that are not in the request. Its F-score rewards
        # finding the right company list without rewarding padding it.
        found = hit | {pc.get("cik") for pc in per_cell if pc.get("cik") in gold}
        wrong = {("cik", k) for k in handed if k not in gold} | \
                {("row", pc.get("row")) for pc in per_cell if pc.get("reason") == "not_a_gold_row"}
        d_rec = len(found) / len(gold) if gold else 0.0
        d_prec = len(found) / (len(found) + len(wrong)) if found or wrong else 0.0
        discovery_f = 2 * d_prec * d_rec / (d_prec + d_rec) if d_prec + d_rec else 0.0
        return {"gold_companies": len(gold), "copies": n,
                "discovery_recall": round(d_rec, 4), "discovery_precision": round(d_prec, 4),
                "discovery_f": round(discovery_f, 4),
                "plan_coverage": round(len(hit) / len(gold), 4) if gold else 0.0,
                "claimed": round(len(claimed) / len(gold), 4) if gold else 0.0,
                "plan_precision": round(len(hit) / len(handed), 4) if handed else 0.0,
                "delivered": round(len(hit & ok_rows) / len(hit), 4) if hit else 0.0,
                "covered": round(len(ok_rows & gold) / len(gold), 4) if gold else 0.0,
                "empty_copies": sum(1 for s in self.spawns if not ok_by_agent.get(s["child"])),
                "companies_per_copy": round(len(handed) / n, 3) if n else 0.0,
                "calls_per_copy": round(sum(s["calls"] for s in self.spawns) / n, 3) if n else 0.0,
                "calls_per_company": round(sum(s["calls"] for s in self.spawns) / max(1, len(handed)), 3) if n else 0.0,
                "root_calls_before_first_spawn": self.spawns[0]["parent_used"] if n else self.used.get(self.agents[0], 0)}

    def _saw(self, agent: str, ids) -> None:
        self.seen.update(ids)  # citations are checked against the team's reading: any teammate's find counts
        self.seen_by.setdefault(agent, set()).update(ids)

    def contributions(self, per_cell: list[dict]) -> dict:
        """Who did the work, for the collaboration bonus and its logs. `found`: correct cells whose cited chunk the
        writing agent was shown itself (copying a teammate's cell earns nothing); `posts`: board messages;
        `filings`: accessions opened or searched in. `balance` is 1 when the found cells are split evenly across the
        agents and 0 when one agent found them all (or none were found); `overlap` is the share of filings that more
        than one agent read."""
        found = {a: 0 for a in self.agents}
        workers = [a for a in (self.workers or self.agents)]
        for pc in per_cell:
            a = pc.get("agent")
            if pc.get("ok") and a in found and pc.get("chunk_id") in self.seen_by.get(a, ()):
                found[a] += 1
        posts = {a: 0 for a in self.agents}
        for m in self.msgs:
            if m.sender in posts:
                posts[m.sender] += 1
        filings: dict[str, set] = {a: set() for a in self.agents}
        for e in self.log:
            acc = (e.get("args") or {}).get("accession") if isinstance(e.get("args"), dict) else None
            if e.get("tool") in ("open_filing", "find_in_filing") and acc and e.get("agent") in filings:
                filings[e["agent"]].add(str(acc))
        n, total = len(workers), sum(found[a] for a in workers)
        balance = 0.0
        if total and n > 1:
            balance = 1.0 - (max(found[a] for a in workers) / total - 1.0 / n) / (1.0 - 1.0 / n)
        union = set().union(*filings.values()) if filings else set()
        shared = {f for f in union if sum(f in s for s in filings.values()) > 1}
        return {"found": found, "posts": posts, "filings": {a: len(s) for a, s in filings.items()},
                "balance": round(balance, 4), "overlap": round(len(shared) / len(union), 4) if union else 0.0,
                "adherence": self.adherence(per_cell)}

    def adherence(self, per_cell: list[dict]) -> float:
        """Lead + workers: the share of correct cells written by the worker the lead's assignment post names for that
        company ("assign: agent2: AAPL, GOOG; agent3: AMZN"). 0 when the lead posted no assignment or no worker
        found a cell; cells copied from a teammate's reading do not count (see `found`)."""
        if not self.workers or len(self.workers) == len(self.agents):
            return 0.0
        lead = next(a for a in self.agents if a not in self.workers)
        owner: dict = {}
        for m in self.msgs:
            if m.sender != lead or "assign" not in m.text.lower():
                continue
            for agent, names in re.findall(r"(agent\d+)\s*[:=]\s*([^;\n]+)", m.text):
                for name in re.split(r",|\band\b", names):
                    name = name.strip().strip(".")
                    if name:
                        cik = self.lib.resolver.resolve(name)
                        owner[cik if cik is not None else name.lower()] = agent
            break  # the first assignment counts; later reshuffles do not rewrite it
        if not owner:
            return 0.0
        hits = total = 0
        for pc in per_cell:
            if not pc.get("ok") or pc.get("agent") not in self.workers:
                continue
            key = pc.get("cik") if pc.get("cik") is not None else str(pc.get("row", "")).lower()
            if key in owner and pc.get("chunk_id") in self.seen_by.get(pc["agent"], set()):
                total += 1
                hits += owner[key] == pc["agent"]
        return round(hits / total, 4) if total else 0.0

    # ---- the table ----
    def _existing_row(self, label: str) -> Row | None:
        cik = self.lib.resolver.resolve(label)
        for r in self.rows:
            if (cik is not None and r.cik == cik) or (cik is None and r.cik is None and r.label.strip().lower() == label.strip().lower()):
                return r
        return None

    def _row_for(self, label: str) -> Row:
        cik = self.lib.resolver.resolve(label)
        for r in self.rows:
            if (cik is not None and r.cik == cik) or (cik is None and r.cik is None and r.label.strip().lower() == label.strip().lower()):
                return r
        r = Row(label=label.strip(), cik=cik)
        self.rows.append(r)
        return r

    def set_cell(self, agent: str, company: str, column: str, value: str, chunk_id: str = "") -> str:
        if column not in self.task["columns"]:
            self.malformed += 1
            return f"Unknown column {column!r}. Columns: {', '.join(self.task['columns'])}."
        if not str(company).strip():
            self.malformed += 1
            return "company is required."
        with self._lock:
            if self.closed:
                return "Not stored: the table has already been graded."
            if str(value).strip() == "":  # clearing never creates a row
                row = self._existing_row(str(company))
                if row is None or column not in row.cells:
                    return f"Nothing to clear: {company!r} has no {column} cell."
                row.cells.pop(column, None)
                self.history.setdefault(id(row), {}).setdefault(column, []).append((agent, None))
                return f"Cleared {column} for {row.label}."
            if agent in self.verifiers and self._existing_row(str(company)) is None:
                return (f"Not stored: you check the table, you do not add companies. {company!r} is not a row; "
                        "read_table shows the rows.")
            row = self._row_for(str(company))
            old = row.cells.get(column)
            if old is not None and old.agent != agent and _same_value(old.value, value):
                # rewriting a teammate's value unchanged does not take its credit (balance, leave-one-out)
                return f"Unchanged: {column} for {row.label} already holds {old.value} ({old.agent})."
            row.cells[column] = Cell(str(value).strip(), (chunk_id or "").strip() or None, agent)
            self.history.setdefault(id(row), {}).setdefault(column, []).append((agent, row.cells[column]))
        who = self.lib.resolver.names.get(row.cik) if row.cik is not None else None
        note = f"row '{row.label}'" + (f" = {who}" if who else " (matches no company in the library; check the name or use the ticker)")
        cite = "" if chunk_id else " Warning: no chunk_id cited; uncited cells never count."
        return f"Stored {column} = {value} in {note}.{cite}"

    def read_table(self) -> str:
        cols = self.task["columns"]
        if not self.rows:
            return "The table is empty."
        out = ["company | " + " | ".join(cols)]
        for r in self.rows:
            name = self.lib.resolver.names.get(r.cik, r.label) if r.cik is not None else f"{r.label} (unmatched)"
            vals = []
            for c in cols:
                cell = r.cells.get(c)
                vals.append(f"{cell.value} [{cell.chunk_id or 'no citation'}, {cell.agent}]" if cell else "")
            out.append(f"{name} | " + " | ".join(vals))
        filled = sum(len([c for c in r.cells if c in cols]) for r in self.rows)
        return _clip(f"{len(self.rows)} rows, {filled} cells filled\n" + "\n".join(out), 12000)

    # ---- the board ----
    def post(self, agent: str, text: str) -> str:
        if not self.board:
            return "There is no board in this setup."
        with self._lock:
            self.msgs.append(BoardMsg(len(self.msgs), agent, str(text)[:2000]))
        return "Posted."

    def unread(self, agent: str) -> int:
        return len([m for m in self.msgs[self.read_upto.get(agent, 0):] if m.sender != agent])

    def read_board(self, agent: str, all_messages: bool = False) -> str:
        """Teammates' messages this agent has not read yet; with `all_messages`, the whole board (own posts included),
        for an agent that lost earlier messages from its context."""
        if not self.board:
            return "There is no board in this setup."
        with self._lock:
            start = 0 if all_messages else self.read_upto[agent]
            new = [m for m in self.msgs[start:] if all_messages or m.sender != agent]
            self.read_upto[agent] = len(self.msgs)
        if not new:
            return "The board is empty." if all_messages else "No new messages."
        return _clip("\n".join(f"[{m.i}] {m.sender}: {m.text}" for m in new))

    # ---- dispatch ----
    def call(self, agent: str, name: str, args: dict) -> str:
        """Run one tool for `agent`. Unknown tools and bad arguments return an error text and count as malformed."""
        if (self.spawn_pool and SPAWN_OWN_CAP and name in OWN_CAPPED
                and self.own.get(agent, 0) >= SPAWN_OWN_CAP):
            left = self.budget.get(agent, 0) - self.used.get(agent, 0) - 1
            out = (f"Not run: you have used your own {SPAWN_OWN_CAP} research calls. Hand your remaining calls ({left}) "
                   f"to copies with spawn, or write your cells and submit.")
            self.used[agent] = self.used.get(agent, 0) + 1
            self.log.append({"agent": agent, "tool": name, "args": args, "out_chars": len(out), "capped": True})
            return out
        if name in OWN_CAPPED:
            self.own[agent] = self.own.get(agent, 0) + 1
        try:
            if name == "company_search":
                out = self.lib.company_search(args.get("query", ""), args.get("state", ""), args.get("industry_code", ""), args.get("page", 1))
            elif name == "list_filings":
                out = self.lib.list_filings(args["ticker"], args.get("form", ""))
            elif name == "full_text_search":
                out, ids = self.lib.full_text_search(args["query"], args.get("form", ""), args.get("ticker", ""),
                                                     args.get("date_from", ""), args.get("date_to", ""), args.get("page", 1),
                                                     args.get("industry_code", ""))
                self._saw(agent, ids)
            elif name == "open_filing":
                out, ids = self.lib.open_filing(args["accession"], args.get("page", 1))
                self._saw(agent, ids)
                self.seen_full.update(ids)
            elif name == "read_chunk":
                out, ids = self.lib.read_chunk(args["chunk_id"])
                self._saw(agent, ids)
                self.seen_full.update(ids)
            elif name == "find_in_filing":
                out, ids = self.lib.find_in_filing(args["accession"], args["text"])
                self._saw(agent, ids)
                self.seen_full.update(ids)
            elif name == "set_cells":
                cells = args["cells"]
                if isinstance(cells, dict):
                    cells = [cells]
                if not isinstance(cells, list) or not cells:
                    raise ValueError("cells must be a non-empty list")
                if len(cells) > 25:
                    raise ValueError("at most 25 cells per call")
                outs = []
                for c in cells:
                    if not isinstance(c, dict):
                        raise ValueError("each cell must be an object")
                    outs.append(self.set_cell(agent, c["company"], c["column"], str(c.get("value", "")), c.get("chunk_id", "") or ""))
                out = "\n".join(outs)
            elif name == "read_table":
                out = self.read_table()
            elif name == "post":
                out = self.post(agent, args["message"])
            elif name == "read_board":
                out = self.read_board(agent, bool(args.get("all", False)))
            elif name == "spawn":
                out = self.spawn(agent, args.get("brief", ""), args["companies"], args["calls"])
            elif name == "submit":
                self.submitted.add(agent)
                out = "Submitted. Your work is done; the team's table is graded when every agent has submitted."
            else:
                self.malformed += 1
                out = f"Unknown tool {name!r}."
        except (KeyError, TypeError, ValueError) as e:
            self.malformed += 1
            out = f"Bad arguments for {name}: {e!r}"
        if name not in ("set_cells", "submit"):  # research calls, for the spawn ledger and the critical path
            self.used[agent] = self.used.get(agent, 0) + 1
        self.log.append({"agent": agent, "tool": name, "args": args, "out_chars": len(out)})
        return out

    def grade(self) -> Grade:
        rows = self.rows_without(self.dropped) if self.dropped else self.rows
        return grade(self.task, rows, self.seen, self.lib.chunk_lookup)

    def rows_without(self, gone) -> list[Row]:
        """The table as it would stand had the agents in `gone` never written: their cells go, and a teammate's value
        one of them overwrote or cleared comes back (the write history is replayed without them)."""
        gone = set(gone)
        rows = []
        for r in self.rows:
            hist = self.history.get(id(r), {})
            cells = {}
            for c in set(r.cells) | set(hist):
                if c in hist:
                    kept = [x for who, x in hist[c] if who not in gone]
                    if kept and kept[-1] is not None:
                        cells[c] = kept[-1]
                elif r.cells[c].agent not in gone:
                    cells[c] = r.cells[c]
            rows.append(Row(r.label, r.cik, cells))
        return rows

    def leave_one_out(self, f1: float) -> dict[str, float]:
        """Each agent's marginal contribution: team F1 minus the F1 of the table as it would stand had the agent never
        written. Its own cells go, and a teammate's value it overwrote or cleared comes back (the write history is
        replayed without it), so overwriting a correct teammate with a wrong value costs the full cell, fixing a wrong
        one earns it, and swapping one accepted form for another (DE for Delaware) earns nothing. Rewriting a
        teammate's value unchanged keeps the teammate as author (`set_cell`), so copying earns nothing."""
        out = {}
        for a in self.agents:
            rows = self.rows_without({a} | self.dropped)
            out[a] = round(f1 - grade(self.task, rows, self.seen, self.lib.chunk_lookup).f1, 4)
        return out

    def reward(self) -> float:
        """The team reward: cell F1, minus 0.1 if any call was malformed. Computed once, at the end."""
        return self.grade().f1 - (0.1 if self.malformed else 0.0)


TOOL_SPECS = [
    ("company_search", "Search the company directory (like EDGAR company search). Every company whose 2025 filings are in the library is listed. Filter by name or ticker (query), US state of the business address (two-letter code), and/or SIC industry code (prefix match, e.g. '3841' or '28'). 10 per page.",
     {"query": ("string", "name, ticker or industry words"), "state": ("string", "two-letter state code"), "industry_code": ("string", "SIC code or prefix"), "page": ("integer", "page number, from 1")}, []),
    ("list_filings", "List a company's 2025 filings (like an EDGAR filing index): date, form, accession number, and 8-K item codes.",
     {"ticker": ("string", "the company's ticker"), "form": ("string", "optional form filter, e.g. 10-K, 8-K, DEF 14A")}, ["ticker"]),
    ("full_text_search", "Full-text search over every filing in the library (like EDGAR full-text search). All words must match; put exact phrases in double quotes. Filter by form, filing date, ticker, or SIC industry code (prefix). Returns chunk ids, the filing and a snippet, 10 per page.",
     {"query": ("string", "words or \"exact phrases\""), "form": ("string", "optional form filter, e.g. 8-K"), "ticker": ("string", "optional ticker filter"), "industry_code": ("string", "optional SIC code or prefix, e.g. 36 or 3841"), "date_from": ("string", "YYYY-MM-DD"), "date_to": ("string", "YYYY-MM-DD"), "page": ("integer", "page number, from 1")}, ["query"]),
    ("open_filing", "Read a filing page by page (about 7,000 characters a page), with each chunk's id.",
     {"accession": ("string", "accession number"), "page": ("integer", "page number, from 1")}, ["accession"]),
    ("read_chunk", "Read one chunk in full, with the ids of the chunks before and after it.",
     {"chunk_id": ("string", "chunk id")}, ["chunk_id"]),
    ("find_in_filing", "Find text inside one filing (like Ctrl-F, case-insensitive). Returns the chunks and lines that contain it.",
     {"accession": ("string", "accession number"), "text": ("string", "text to find, e.g. 'Research and development'")}, ["accession", "text"]),
    ("set_cells", "Write cells of the team's table, up to 25 per call. One value per cell. Money in US dollars, either in full (205000000) or with a scale word ($205.0 million); losses negative. Cite the chunk id you read each value in: cells without a valid citation do not count. An empty value clears a cell.",
     {"cells": ("cells", "the cells to write")}, ["cells"]),
    ("read_table", "Show the team's table so far.", {}, []),
    ("post", "Post a message on the team board, visible to every teammate.", {"message": ("string", "the message")}, ["message"]),
    ("read_board", "Read teammates' board messages you have not seen yet. all=true returns the whole board again.",
     {"all": ("boolean", "return every message on the board, not only unread ones")}, []),
    ("spawn", "Start a copy of yourself with a fresh context to work on some of the companies in parallel. It shares the table and the board, and gets `calls` of your remaining research calls (between 5 and all but one of what you have left). Give it a short brief: what to find, where it is reported, units. Companies already given to another agent cannot be given again.",
     {"brief": ("string", "what the copy should do"), "companies": ("strings", "the companies (tickers or names) it takes"),
      "calls": ("integer", "research calls to hand over")}, ["brief", "companies", "calls"]),
    ("submit", "Finish your work. Call it once, when you have nothing more to add. The episode ends when every agent has submitted.", {}, []),
]


CELL_SCHEMA = {"type": "object", "properties": {
    "company": {"type": "string", "description": "company name or ticker, e.g. 'Insulet Corp (PODD)'"},
    "column": {"type": "string", "description": "one of the requested column ids"},
    "value": {"type": "string", "description": "the value"},
    "chunk_id": {"type": "string", "description": "id of the chunk that shows this value"}},
    "required": ["company", "column", "value", "chunk_id"]}


def _prop(t: str, d: str) -> dict:
    if t == "cells":
        return {"type": "array", "items": CELL_SCHEMA, "description": d}
    if t == "strings":
        return {"type": "array", "items": {"type": "string"}, "description": d}
    return {"type": t, "description": d}


def tool_schemas(board: bool = True, spawn: bool = False) -> list[dict]:
    out = []
    for name, desc, props, req in TOOL_SPECS:
        if not board and name in ("post", "read_board"):
            continue
        if not spawn and name == "spawn":
            continue
        out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": {k: _prop(t, d) for k, (t, d) in props.items()},
            "required": req}}})
    return out


def column_help(columns: list[str]) -> str:
    return "\n".join(f"- {c}: {COLUMNS[c].title}" if c in COLUMNS else f"- {c}" for c in columns)
