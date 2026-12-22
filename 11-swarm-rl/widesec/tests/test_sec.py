"""Ticker -> CIK recovery: what EDGAR's company search answers, what is cached, and who uses it. No network."""

import json
import sys
from types import SimpleNamespace

import httpx
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from widesec.build import cells, edgar, sec  # noqa: E402

ATOM = '<feed><company-info><cik>0001418091</cik></company-info><link href="?action=getcompany&amp;CIK=0001418091"/></feed>'
NO_MATCH = "<html><title>Company Information:</title>No matching Ticker Symbol.</html>"


@pytest.fixture
def ask(monkeypatch):
    """Fakes EDGAR: `ask.replies[ticker]` is (status, body) or an exception; `ask.calls` lists the tickers requested."""
    ask = SimpleNamespace(replies={}, calls=[])

    def get(url, **kw):
        t = httpx.URL(url).params["CIK"]
        ask.calls.append(t)
        reply = ask.replies[t]
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply[0], text=reply[1])

    monkeypatch.setattr(edgar.httpx, "get", get)
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    return ask


def test_found_and_unknown_tickers_are_cached(ask, tmp_path):
    ask.replies = {"TWTR": (200, ATOM), "ZZZZ": (200, NO_MATCH)}
    assert edgar.resolve(["TWTR", "ZZZZ"], tmp_path, {}) == {"TWTR": 1418091}
    assert json.loads((tmp_path / "resolved.json").read_text()) == {"TWTR": 1418091, "ZZZZ": None}
    ask.calls.clear()
    assert edgar.resolve(["TWTR", "ZZZZ"], tmp_path, {}) == {"TWTR": 1418091}
    assert ask.calls == []


@pytest.mark.parametrize("failure", [(403, "denied"), (503, "busy"), (200, "<html>Request Rate Threshold Exceeded</html>"),
                                     httpx.ConnectTimeout("timed out")])
def test_failed_request_is_retried_and_not_cached(ask, tmp_path, failure):
    ask.replies = {"TWTR": failure}
    assert edgar.resolve(["TWTR"], tmp_path, {}) == {}
    assert len(ask.calls) == 4
    ask.replies = {"TWTR": (200, ATOM)}  # the next run asks again
    assert edgar.resolve(["TWTR"], tmp_path, {}) == {"TWTR": 1418091}


def test_sec_and_cells_agree_on_recovered_tickers(ask, tmp_path, monkeypatch):
    (tmp_path / "sec").mkdir()
    (tmp_path / "corpus").mkdir()
    (tmp_path / "sec" / "company_tickers.json").write_text(json.dumps({"0": {"ticker": "AAA", "cik_str": 1}}))
    filings = [{"ticker": t, "accn": a} for t, a in [("AAA", "a"), ("XBRL", "b"), ("TWTR", "c"), ("ZZZZ", "d"), ("OLD", "e")]]
    pq.write_table(pa.Table.from_pylist(filings), tmp_path / "corpus" / "filings.parquet")
    pq.write_table(pa.Table.from_pylist([{"adsh": "b", "cik": "77"}]), tmp_path / "sec" / "fsn_sub.parquet")
    reused = ATOM.replace("1418091", "555")  # OLD now belongs to another company, whose filings do not include "e"
    ask.replies = {"TWTR": (200, ATOM), "ZZZZ": (200, NO_MATCH), "OLD": (200, reused)}
    fetched = set()
    listed = {1418091: ["c"], 555: ["x"]}

    async def fetch_all(urls):
        for _, path in urls:
            fetched.add(int(path.stem))
            if path.parent.name == "submissions" and int(path.stem) in listed:
                path.write_text(json.dumps({"filings": {"recent": {"accessionNumber": listed[int(path.stem)]}}}))

    monkeypatch.setattr(sec, "fetch_all", fetch_all)
    monkeypatch.setattr(sys, "argv", ["sec", "--data", str(tmp_path)])
    sec.main()
    assert ask.calls == ["OLD", "TWTR", "ZZZZ"]  # only what neither the ticker list nor the XBRL records know
    assert json.loads((tmp_path / "sec" / "unmapped_tickers.json").read_text()) == ["ZZZZ"]
    _, _, ticker_cik = cells.load_companies(tmp_path)
    assert ticker_cik == {"AAA": 1, "XBRL": 77, "TWTR": 1418091}  # OLD's answer does not list its filing: dropped
    assert fetched == set(ticker_cik.values()) | {555}
