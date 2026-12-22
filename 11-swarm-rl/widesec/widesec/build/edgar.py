"""CIKs for tickers that neither today's ticker list nor the XBRL data sets know (acquired, renamed, units): EDGAR's
company browser accepts a ticker, also an old one.

Answers are cached in <data>/sec/resolved.json ({ticker: cik or null}) so a rerun asks nothing twice. Only EDGAR's own
answer is cached: "no such ticker" is stored as null, but a failed request (rate limit, timeout, 5xx) is not, so the next
run asks again.
"""

import json
import re
import time
import urllib.parse
from pathlib import Path

import httpx

CIK = re.compile(r"CIK=0*(\d+)|<cik>0*(\d+)</cik>", re.I)
UNKNOWN = object()  # the request failed: EDGAR gave no answer
NO_MATCH = "No matching Ticker Symbol"  # EDGAR's page for a ticker it does not know


def _lookup(ticker: str, headers: dict) -> int | None | object:
    """The CIK EDGAR lists for `ticker`, None if EDGAR knows no such ticker, UNKNOWN if it could not be asked."""
    url = "https://www.sec.gov/cgi-bin/browse-edgar?" + urllib.parse.urlencode(
        {"action": "getcompany", "type": "10-K", "output": "atom", "CIK": ticker})
    for k in range(4):
        try:
            r = httpx.get(url, headers=headers, timeout=30, follow_redirects=True)
        except httpx.TransportError:
            time.sleep(2**k)
            continue
        if r.status_code == 200:
            m = CIK.search(r.text)
            if m:
                return int(m.group(1) or m.group(2))
            if NO_MATCH in r.text:
                return None
        time.sleep(2**k)  # an error status, or a page that is neither an answer nor "no such ticker"
    return UNKNOWN


def resolve(tickers: list[str], sec: Path, headers: dict) -> dict[str, int]:
    """Returns the ticker -> CIK found so far for `tickers`, asking EDGAR only about tickers not yet answered."""
    path = sec / "resolved.json"
    got = json.loads(path.read_text()) if path.exists() else {}
    for t in tickers:
        if t in got:
            continue
        cik = _lookup(t, headers)
        if cik is not UNKNOWN:
            got[t] = cik
            path.write_text(json.dumps(got))
        time.sleep(0.15)
    return {t: got[t] for t in tickers if got.get(t)}
