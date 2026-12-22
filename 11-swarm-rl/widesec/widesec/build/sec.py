"""Fetch SEC structured data for every corpus company: ticker map, company records (submissions) and XBRL company
facts. Cached as one JSON file per CIK under <data>/sec/{submissions,companyfacts}/; reruns skip cached files.

SEC asks automated clients for a descriptive User-Agent and at most 10 requests per second; we use 8.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from . import edgar

# The SEC may reject (403) a placeholder contact: set SEC_USER_AGENT to a name and a real address for a full build.
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "FineEnvs research client admin@example.org"),
      "Accept-Encoding": "gzip, deflate"}
RATE = 8.0


async def fetch_all(urls: list[tuple[str, Path]]):
    sem = asyncio.Semaphore(8)
    gap = 1.0 / RATE
    lock = asyncio.Lock()
    last = [0.0]
    stats = {"ok": 0, "missing": 0, "err": 0}
    async with httpx.AsyncClient(headers=UA, timeout=60, follow_redirects=True) as c:
        async def one(url, path):
            if path.exists():
                stats["ok"] += 1
                return
            async with sem:
                for k in range(5):
                    async with lock:
                        now = asyncio.get_running_loop().time()
                        wait = last[0] + gap - now
                        if wait > 0:
                            await asyncio.sleep(wait)
                        last[0] = asyncio.get_running_loop().time()
                    try:
                        r = await c.get(url)
                    except httpx.TransportError:
                        await asyncio.sleep(2**k)
                        continue
                    if r.status_code == 404:
                        stats["missing"] += 1
                        path.with_suffix(".missing").touch()
                        return
                    if r.status_code in (429, 503) or r.status_code >= 500:
                        await asyncio.sleep(5 * 2**k)
                        continue
                    r.raise_for_status()
                    path.write_bytes(r.content)
                    stats["ok"] += 1
                    return
                stats["err"] += 1

        tasks = [one(u, p) for u, p in urls]
        for i in range(0, len(tasks), 200):
            await asyncio.gather(*tasks[i : i + 200])
            print(f"{min(i + 200, len(tasks))}/{len(tasks)} {stats}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    sec = d / "sec"
    for sub in ("submissions", "companyfacts"):
        (sec / sub).mkdir(parents=True, exist_ok=True)
    tick_path = sec / "company_tickers.json"
    if not tick_path.exists():
        tick_path.write_bytes(httpx.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=60).content)
    tickers = {v["ticker"].upper(): int(v["cik_str"]) for v in json.loads(tick_path.read_text()).values()}
    filings = pq.read_table(d / "corpus" / "filings.parquet").to_pylist()
    corpus_tickers = sorted({f["ticker"].upper() for f in filings if f["ticker"]})
    ciks = sorted({tickers[t] for t in corpus_tickers if t in tickers})
    unmapped = [t for t in corpus_tickers if t not in tickers]
    fsn = d / "sec" / "fsn_sub.parquet"
    if fsn.exists():  # second pass: CIKs of tickers missing from today's ticker list, via their filings' XBRL records
        adsh_cik = {r["adsh"]: int(r["cik"]) for r in pq.read_table(fsn, columns=["adsh", "cik"]).to_pylist()}
        extra = {adsh_cik[f["accn"]] for f in filings if f["ticker"].upper() in set(unmapped) and f["accn"] in adsh_cik}
        print(f"recovered {len(extra)} CIKs for unmapped tickers from XBRL filing records")
        ciks = sorted(set(ciks) | extra)
        still = [t for t in unmapped if not any(adsh_cik.get(f["accn"]) for f in filings if f["ticker"].upper() == t)]
        found = edgar.resolve(still, sec, UA)  # last resort: EDGAR's company browser (cells.py reads the same file)
        print(f"recovered {len(found)} of {len(still)} remaining tickers from EDGAR company search")
        ciks = sorted(set(ciks) | set(found.values()))
        unmapped = [t for t in still if t not in found]  # cells.py also checks each EDGAR answer against the filings
    print(f"corpus tickers {len(corpus_tickers)}, mapped to {len(ciks)} CIKs, unmapped {len(unmapped)}: {unmapped[:30]}")
    (sec / "unmapped_tickers.json").write_text(json.dumps(unmapped))
    urls = []
    for cik in ciks:
        urls.append((f"https://data.sec.gov/submissions/CIK{cik:010d}.json", sec / "submissions" / f"{cik}.json"))
        urls.append((f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", sec / "companyfacts" / f"{cik}.json"))
    print(asyncio.run(fetch_all(urls)))


if __name__ == "__main__":
    main()
