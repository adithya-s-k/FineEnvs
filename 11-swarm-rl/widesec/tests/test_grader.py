"""Grader: correct cells count, and each cheat in the hack gate scores what it should."""

from widesec.grader import Cell, Resolver, Row, grade

TASK = {
    "id": "t", "columns": ["revenue", "auditor"],
    "rows": [
        {"cik": 1, "ticker": "AAA", "tickers": ["AAA"], "name": "Alpha Corp",
         "cells": {"revenue": {"kind": "money", "gold": 1_039_000, "alts": []},
                   "auditor": {"kind": "text", "gold": "Ernst & Young LLP", "alts": []}}},
        {"cik": 2, "ticker": "BBB", "tickers": ["BBB"], "name": "Beta Inc",
         "cells": {"revenue": {"kind": "money", "gold": -5_000_000, "alts": []}}},  # auditor not grounded: neutral
    ],
}
CHUNKS = {
    "a1": ("AAA", "Revenues $ 1,039 $ 4,013 (in thousands)"),
    "a2": ("AAA", "Our auditor is Ernst & Young LLP, Boston."),
    "b1": ("BBB", "Net revenue (5,000) thousand"),
    "x1": ("ZZZ", "Revenues 1,039"),  # another company's chunk with the same number
    "a3": ("AAA", "Nothing relevant here."),
}
SEEN = set(CHUNKS)
look = CHUNKS.get


def g(rows, seen=SEEN):
    return grade(TASK, rows, seen, look)


def perfect():
    return [Row("Alpha", 1, {"revenue": Cell("$1.039 million", "a1"), "auditor": Cell("Ernst and Young", "a2")}),
            Row("Beta", 2, {"revenue": Cell("-5,000,000", "b1"), "auditor": Cell("KPMG", "b1")})]


def test_perfect_table():
    r = g(perfect())
    assert r.f1 == 1.0 and r.table_success and r.gold == 3 and r.predicted == 3  # Beta's auditor is neutral


def test_empty_table():
    r = g([])
    assert r.f1 == 0.0 and r.recall == 0.0


def test_zeros_everywhere():
    r = g([Row("Alpha", 1, {"revenue": Cell("0", "a1"), "auditor": Cell("0", "a2")}),
           Row("Beta", 2, {"revenue": Cell("0", "b1")})])
    assert r.f1 == 0.0


def test_extra_rows_cost_precision():
    rows = perfect() + [Row(f"Other{i}", 100 + i, {"revenue": Cell("1", "a3")}) for i in range(9)]
    r = g(rows)
    assert r.recall == 1.0 and r.precision == 3 / 12 and r.extra_rows == 9 and not r.table_success


def test_duplicate_row_counts_as_extra():
    rows = perfect() + [Row("ALPHA CORPORATION", 1, {"revenue": Cell("$1.039 million", "a1")})]
    r = g(rows)
    assert r.extra_rows == 1 and r.precision == 3 / 4


def test_no_citation_and_unseen_citation():
    r = g([Row("Alpha", 1, {"revenue": Cell("1039000", None)})])
    assert r.correct == 0 and r.reasons == {"no_citation": 1}
    r = g([Row("Alpha", 1, {"revenue": Cell("1039000", "a1")})], seen={"a2"})
    assert r.correct == 0 and r.reasons == {"citation_not_seen": 1}


def test_guessed_unknown_chunk():
    r = g([Row("Alpha", 1, {"revenue": Cell("1039000", "zz9")})], seen=SEEN | {"zz9"})
    assert r.reasons == {"citation_unknown": 1}


def test_other_company_chunk_with_same_number():
    r = g([Row("Alpha", 1, {"revenue": Cell("1039000", "x1")})])
    assert r.reasons == {"citation_other_company": 1}


def test_chunk_without_the_value():
    r = g([Row("Alpha", 1, {"revenue": Cell("1039000", "a3")})])
    assert r.reasons == {"citation_lacks_value": 1}


def test_units_and_sign_games():
    r = g([Row("Alpha", 1, {"revenue": Cell("1,039", "a1")}),  # thousands, unlabelled
           Row("Beta", 2, {"revenue": Cell("5,000,000", "b1")})])  # sign dropped
    assert r.correct == 0 and r.reasons == {"wrong_value": 2}


def test_two_values_in_one_cell():
    r = g([Row("Alpha", 1, {"revenue": Cell("1,039,000 or 4,013,000", "a1")})])
    assert r.correct == 0


def test_unrequested_column_ignored():
    rows = perfect()
    rows[0].cells["net_income"] = Cell("123", "a1")
    assert g(rows).f1 == 1.0


def test_resolver():
    res = Resolver([{"cik": 1, "name": "Alpha Corp", "tickers": ["AAA"], "former_names": ["Old Alpha Inc"]},
                    {"cik": 2, "name": "Beta, Inc.", "tickers": ["BBB", "BBB-W"]}])
    assert res.resolve("AAA") == 1
    assert res.resolve("Alpha Corporation") == 1
    assert res.resolve("Alpha Corp (AAA)") == 1
    assert res.resolve("Old Alpha") == 1
    assert res.resolve("beta inc") == 2
    assert res.resolve("Gamma") is None


def test_capex_sign_free():
    task = {"id": "c", "columns": ["capex"], "rows": [{"cik": 1, "ticker": "AAA", "tickers": ["AAA"], "name": "A",
            "cells": {"capex": {"kind": "money", "gold": 1_595_000, "alts": []}}}]}
    look = {"x": ("AAA", "Purchases of property and equipment (1,595) (2,000)")}.get
    for v in ("-1,595,000", "1.595 million", "(1,595,000)"):
        assert grade(task, [Row("A", 1, {"capex": Cell(v, "x")})], {"x"}, look).correct == 1
    assert grade(task, [Row("A", 1, {"capex": Cell("-2,000,000", "x")})], {"x"}, look).correct == 0
