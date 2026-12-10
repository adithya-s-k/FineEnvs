"""SEC Financial Statement and Notes data sets for 2025 filings: tagged text facts (auditor, address, exchange) and
pay-versus-performance facts, kept only for filings that are in the corpus.

Writes <data>/sec/fsn_sub.parquet (one row per corpus filing found), fsn_txt.parquet and fsn_num.parquet.
"""

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from .sec import UA

FILES = ["2025q1", "2025q2", "2025q3", "2025_10", "2025_11", "2025_12", "2026_01", "2026_02"]
BASE = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/{}_notes.zip"
TXT_TAGS = {
    "AuditorName", "AuditorLocation", "AuditorFirmId", "EntityAddressCityOrTown", "EntityAddressStateOrProvince",
    "EntityIncorporationStateCountryCode", "SecurityExchangeName", "TradingSymbol", "EntityRegistrantName",
    "DocumentFiscalYearFocus", "DocumentPeriodEndDate", "CurrentFiscalYearEndDate", "PeoName", "EntityFilerCategory",
}
NUM_TAGS = {"PeoTotalCompAmt", "PeoActuallyPaidCompAmt", "EntityNumberOfEmployees", "EntityPublicFloat",
            "EntityCommonStockSharesOutstanding"}

csv.field_size_limit(sys.maxsize)


def rows(z: zipfile.ZipFile, name: str):
    with z.open(name) as f:
        r = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE)
        yield from r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    raw = d / "sec" / "fsn_raw"
    raw.mkdir(parents=True, exist_ok=True)
    accns = set(pq.read_table(d / "corpus" / "filings.parquet", columns=["accn"]).column("accn").to_pylist())
    subs, txts, nums = [], [], []
    for name in FILES:
        path = raw / f"{name}_notes.zip"
        if not path.exists():
            with httpx.stream("GET", BASE.format(name), headers=UA, timeout=600, follow_redirects=True) as r:
                if r.status_code == 404:
                    print(name, "not published", flush=True)
                    continue
                r.raise_for_status()
                with open(path.with_suffix(".part"), "wb") as f:
                    for b in r.iter_bytes(1 << 20):
                        f.write(b)
            path.with_suffix(".part").rename(path)
        z = zipfile.ZipFile(path)
        names = {n.split("/")[-1]: n for n in z.namelist()}
        keep = set()
        for s in rows(z, names["sub.tsv"]):
            if s["adsh"] in accns:
                keep.add(s["adsh"])
                subs.append({k: s.get(k, "") for k in ("adsh", "cik", "name", "sic", "form", "period", "fy", "fp", "filed", "cityba", "stprba", "fye", "afs")})
        for t in rows(z, names["txt.tsv"]):
            if t["adsh"] in keep and t["tag"] in TXT_TAGS and not t.get("coreg"):
                txts.append({k: t.get(k, "") for k in ("adsh", "tag", "version", "ddate", "qtrs", "iprx", "lang", "value")})
        for n in rows(z, names["num.tsv"]):
            if n["adsh"] in keep and n["tag"] in NUM_TAGS and not n.get("coreg"):
                nums.append({k: n.get(k, "") for k in ("adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "value")})
        print(f"{name}: corpus filings {len(keep)}, txt {len(txts)}, num {len(nums)}", flush=True)
    for nm, rs in (("fsn_sub", subs), ("fsn_txt", txts), ("fsn_num", nums)):
        pq.write_table(pa.Table.from_pylist(rs), d / "sec" / f"{nm}.parquet")
    print("done", len(subs), len(txts), len(nums))


if __name__ == "__main__":
    main()
