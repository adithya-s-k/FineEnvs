"""Web research tools for the web benchmarks (WideSearch, FinSearchComp), shaped like the Wide SEC tools:

- search(query, page): Google results through Serper (SERPER_API_KEY) or Tavily (TAVILY_API_KEY): title, URL, date,
  snippet, 10 per page.
- open_page(url, page): the page as text, about 7,000 characters a page (Jina Reader when it answers, else a direct
  fetch with tags stripped), like open_filing.
- find_in_page(url, text): the lines of a page that contain a phrase, like find_in_filing.

Every result is cached on disk (WIDESEC_WEB_CACHE, sqlite), so reruns and every model x setup see the same pages for
the same query and the search bill is paid once.
"""

from __future__ import annotations

import html
import json
import os
import re
import sqlite3
import threading
import time

from .core import Backend, clip

PAGE_CHARS = 7000


class Cache:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._local = threading.local()
        self.con.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT, t REAL)")
        self.con.commit()

    @property
    def con(self):
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
            c.execute("PRAGMA journal_mode=WAL")
            self._local.c = c
        return c

    def get(self, k: str):
        r = self.con.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def put(self, k: str, v) -> None:
        self.con.execute("INSERT OR REPLACE INTO kv VALUES (?,?,?)", (k, json.dumps(v), time.time()))
        self.con.commit()


def _http(method: str, url: str, **kw):
    import httpx

    last = None
    for k in range(4):
        try:
            r = httpx.request(method, url, timeout=kw.pop("timeout", 40), follow_redirects=True, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                last = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(2 ** k)
                continue
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 ** k)
    raise RuntimeError(f"{method} {url[:80]} failed: {last}")


def html_to_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|table|section)>", "\n", s)
    s = re.sub(r"(?i)</t[dh]>", " | ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s).strip()


class WebBackend(Backend):
    def __init__(self, cache: str = "", provider: str = ""):
        self.cache = Cache(cache or os.environ.get("WIDESEC_WEB_CACHE", os.path.expanduser("~/.cache/widesec/web.sqlite")))
        self.provider = provider or ("serper" if os.environ.get("SERPER_API_KEY") else
                                     "tavily" if os.environ.get("TAVILY_API_KEY") else "")
        self.stats = {"search": 0, "search_cached": 0, "fetch": 0, "fetch_cached": 0}

    def specs(self):
        return [
            ("search", "Search the web (like Google). Returns 10 results per page: title, URL, date when known, and a snippet.",
             {"query": ("string", "the search query"), "page": ("integer", "result page, from 1")}, ["query"]),
            ("open_page", "Read a web page as text, page by page (about 7,000 characters a page).",
             {"url": ("string", "the page URL"), "page": ("integer", "page number, from 1")}, ["url"]),
            ("find_in_page", "Find text inside one web page (like Ctrl-F, case-insensitive). Returns the lines that contain it.",
             {"url": ("string", "the page URL"), "text": ("string", "text to find, e.g. 'founded'")}, ["url", "text"]),
        ]

    # ---- search ----
    def _search(self, query: str, page: int) -> list[dict]:
        key = f"search:{self.provider}:{page}:{query.strip()}"
        hit = self.cache.get(key)
        if hit is not None:
            self.stats["search_cached"] += 1
            return hit
        self.stats["search"] += 1
        if self.provider == "serper":
            r = _http("POST", "https://google.serper.dev/search", json={"q": query, "page": page, "num": 10},
                      headers={"X-API-KEY": os.environ["SERPER_API_KEY"]})
            r.raise_for_status()
            d = r.json()
            res = [{"title": x.get("title", ""), "url": x.get("link", ""), "date": x.get("date", ""),
                    "snippet": x.get("snippet", "")} for x in d.get("organic", [])]
            if d.get("answerBox") and page == 1:
                ab = d["answerBox"]
                res.insert(0, {"title": "Answer box: " + ab.get("title", ""), "url": ab.get("link", ""), "date": "",
                               "snippet": ab.get("answer") or ab.get("snippet", "")})
        elif self.provider == "tavily":
            r = _http("POST", "https://api.tavily.com/search", json={"query": query, "max_results": 10 * page},
                      headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"})
            r.raise_for_status()
            res = [{"title": x.get("title", ""), "url": x.get("url", ""), "date": x.get("published_date", ""),
                    "snippet": (x.get("content") or "")[:400]} for x in r.json().get("results", [])][10 * (page - 1):]
        else:
            raise RuntimeError("no web search key: put SERPER_API_KEY or TAVILY_API_KEY in the workspace .env")
        self.cache.put(key, res)
        return res

    # ---- pages ----
    def _page(self, url: str) -> str:
        url = url.strip()
        key = f"page:{url}"
        hit = self.cache.get(key)
        if hit is not None:
            self.stats["fetch_cached"] += 1
            return hit
        self.stats["fetch"] += 1
        text = ""
        try:
            h = {"Accept": "text/plain", "X-Return-Format": "text"}
            if os.environ.get("JINA_API_KEY"):
                h["Authorization"] = f"Bearer {os.environ['JINA_API_KEY']}"
            r = _http("GET", "https://r.jina.ai/" + url, headers=h, timeout=60)
            if r.status_code == 200 and len(r.text.strip()) > 200:
                text = r.text
        except Exception:  # noqa: BLE001
            pass
        if not text:
            try:
                r = _http("GET", url, headers={"User-Agent": "Mozilla/5.0 (research agent)"}, timeout=30)
                ct = r.headers.get("content-type", "")
                text = html_to_text(r.text) if "html" in ct or "<html" in r.text[:500].lower() else r.text
                if r.status_code >= 400:
                    text = f"HTTP {r.status_code}. " + text[:500]
            except Exception as e:  # noqa: BLE001
                text = f"Could not open the page: {e}"
        text = text[:400_000]
        self.cache.put(key, text)
        return text

    def call(self, name, args):
        if name == "search":
            q = args["query"]
            if not isinstance(q, str) or not q.strip():
                raise ValueError("query must be a non-empty string")
            page = max(1, int(args.get("page", 1) or 1))
            res = self._search(q, page)
            if not res:
                return "No results.", []
            out = [f"Results {10 * (page - 1) + 1}-{10 * (page - 1) + len(res)} for {q!r}:"]
            for i, x in enumerate(res, 10 * (page - 1) + 1):
                out.append(f"[{i}] {x['title']} | {x['url']}" + (f" | {x['date']}" if x.get("date") else "") +
                           f"\n    {' '.join(str(x['snippet']).split())}")
            return clip("\n".join(out)), [x["url"] for x in res if x.get("url")]
        if name == "open_page":
            url = str(args["url"])
            text = self._page(url)
            pages = max(1, (len(text) + PAGE_CHARS - 1) // PAGE_CHARS)
            p = min(max(1, int(args.get("page", 1) or 1)), pages)
            body = text[(p - 1) * PAGE_CHARS: p * PAGE_CHARS]
            return f"{url}: page {p} of {pages}\n\n{body}", [url]
        if name == "find_in_page":
            url, needle = str(args["url"]), str(args["text"]).strip().lower()
            if len(needle) < 3:
                return "Search text must be at least 3 characters.", []
            text = self._page(url)
            low, hits, start = text.lower(), [], 0
            while len(hits) < 15:
                i = low.find(needle, start)
                if i < 0:
                    break
                hits.append(" ".join(text[max(0, i - 200): i + len(needle) + 300].split()))
                start = i + len(needle)
            if not hits:
                return f"No match for {args['text']!r} in {url}.", [url]
            return clip(f"{len(hits)} matches for {args['text']!r} in {url}:\n" + "\n".join(f"- {h}" for h in hits)), [url]
        raise KeyError(name)


WEB_TIPS = """Using the tools well:
- Search with a few distinctive words; open the most authoritative page (official site, Wikipedia, the publisher of the ranking or statistic) instead of trusting snippets.
- To find a value inside a long page, use find_in_page with a phrase from its label instead of paging through open_page.
- Tool arguments are one JSON object with the exact parameter names."""
