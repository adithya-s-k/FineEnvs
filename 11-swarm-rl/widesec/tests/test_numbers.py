import re

import pytest

from widesec.numbers import find_value, number_correct, parse_agent_number, text_correct, value_after_label

TABLE = """Consolidated Statements of Operations

(In thousands, except per share data)

    Year ended December 31,

    2024

    2023

    Revenues
     
    $
    1,039

    $
    4,013

    Operating expenses:

    Research and development

    240,103

    163,950

    Net loss

    (298,408
    )

    (214,478
    )
"""
RD = re.compile(r"research and development", re.I)
NL = re.compile(r"net (income|loss)", re.I)
REV = re.compile(r"revenues?", re.I)


def test_table_row_in_thousands():
    assert value_after_label(TABLE, RD, 240_103_000)
    assert value_after_label(TABLE, RD, 163_950_000)  # prior year is still "in the row"; the period check is separate
    assert value_after_label(TABLE, NL, -298_408_000)
    assert value_after_label(TABLE, REV, 1_039_000)


def test_wrong_value_or_wrong_label_fails():
    assert not value_after_label(TABLE, RD, 1_039_000)
    assert not value_after_label(TABLE, NL, 240_103_000)
    assert not value_after_label(TABLE, RD, 240_104_000)


def test_prose_with_scale_word_rounds():
    t = "Total revenue for 2024 was $56.3 billion, an increase of 4%."
    assert value_after_label(t, re.compile("revenue", re.I), 56_334_000_000)
    assert not value_after_label(t, re.compile("revenue", re.I), 57_334_000_000)


def test_years_are_not_amounts():
    assert find_value("For the year 2024 we", 2024) == []


def test_bare_number_found_anywhere():
    assert find_value(TABLE, 163_950_000)


@pytest.mark.parametrize("s,v", [
    ("$205.0M", 205e6), ("-83,000,000", -83e6), ("(83.0) million", -83e6), ("1.2 billion", 1.2e9),
    ("$ 1,039 thousand", 1_039_000), ("17000000", 17e6), ("US$4.3bn", 4.3e9), ("−5", -5), ("$-5.25 million", -5.25e6),
])
def test_parse_agent_number(s, v):
    assert parse_agent_number(s) == pytest.approx(v)


@pytest.mark.parametrize("s", ["", "about 5 million", "5-6 million", "1,23,4", "12 and 13", "(5", "n/a", "5e9", "-$-5"])
def test_parse_agent_number_rejects(s):
    assert parse_agent_number(s) is None


def test_number_correct_tolerance_and_sign():
    assert number_correct("$205.0M", 205_000_000)
    assert number_correct("206.3 million", 206_300_000)
    assert number_correct("$83.0M", 83_000_000)
    assert not number_correct("$83.0M", -83_000_000)  # a loss must be negative
    assert not number_correct("205000", 205_000_000)  # thousands, unlabelled
    assert number_correct("208 million", 206_300_000)  # within 1%
    assert not number_correct("210 million", 206_300_000)


def test_text_correct():
    assert text_correct("Ernst & Young LLP", "Ernst and Young")
    assert text_correct("PwC", "PricewaterhouseCoopers LLP")
    assert text_correct("ACTON", "Acton")
    assert text_correct("The Nasdaq Global Select Market", "Nasdaq")
    assert not text_correct("KPMG", "Deloitte & Touche LLP")
    assert not text_correct("", "Acton")
