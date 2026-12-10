"""Reading numbers the way filings write them, for the grounding gate and the grader.

Filings print one value many ways: `24,103` in a table headed "(In thousands)", `(952,110)` for a loss, `$56.3 billion`
in prose, `$ 1,039` with the dollar sign on its own line. `find_value` locates a gold value in chunk text under every
such rendering; `value_after_label` additionally requires the value to sit in the same table row or sentence as its
line-item label, because a bare number is weak evidence (one R&D figure matched 46 chunks of its own 10-K).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

SCALES = {"thousand": 1e3, "thousands": 1e3, "million": 1e6, "millions": 1e6, "billion": 1e9, "billions": 1e9,
          "trillion": 1e12, "k": 1e3, "m": 1e6, "mm": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9}

_NUM = re.compile(
    r"(?<![\w.,])(\()?\s*(-|−|–)?\s*\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(\))?"
    r"(?:\s*(thousands?|millions?|billions?|trillion)\b)?",
    re.I,
)


@dataclass(frozen=True)
class Num:
    start: int
    end: int
    magnitude: float  # absolute value as printed, before any scale word
    decimals: int
    scale: float  # 1 when no scale word follows
    negative: bool

    @property
    def value(self) -> float:
        v = self.magnitude * self.scale
        return -v if self.negative else v


def normalize_text(text: str) -> str:
    """Collapse the line breaks and padding that flattened tables leave inside one number: `(952,110\\n    )` and
    `$\\n 1,039` become `(952,110)` and `$ 1,039`."""
    t = re.sub(r"[ \t\r\f\v]+", " ", text)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"\$\s*\n\s*", "$ ", t)
    return t


def numbers(text: str) -> list[Num]:
    out = []
    for m in _NUM.finditer(text):
        whole = m.group(3).replace(",", "")
        dec = m.group(4) or ""
        try:
            mag = float(whole + dec)
        except ValueError:
            continue
        # a 4-digit integer with no comma is usually a year (2024), not an amount
        if not dec and "," not in m.group(3) and len(whole) == 4 and 1900 <= int(whole) <= 2100 and not m.group(6):
            continue
        scale = SCALES.get((m.group(6) or "").lower(), 1.0)
        neg = bool(m.group(1) and m.group(5)) or bool(m.group(2))
        out.append(Num(m.start(), m.end(), mag, len(dec) - 1 if dec else 0, scale, neg))
    return out


def matches(num: Num, gold: float, *, rel_tol: float = 0.0, kind: str = "money") -> bool:
    """Does the printed number render `gold` (sign ignored: filings print losses both as (x) and as x under a "loss"
    label)? With a scale word, the print may round: `$56.3 billion` renders 56,334,000,000. Without one, the table
    unit is unknown (often stated in another chunk), so x, x thousand and x million are all tried, exactly."""
    g = abs(gold)
    if g == 0:
        return num.magnitude == 0 and num.scale == 1.0
    if kind == "per_share":  # per-share amounts print as is ("$1.23"): no unit scaling, cent precision
        return num.scale == 1.0 and abs(num.magnitude - g) < 0.005 + 1e-9
    if num.scale != 1.0:
        unit = num.scale * 10 ** (-num.decimals)
        return abs(num.magnitude * num.scale - g) <= unit / 2 + 1e-9 * g or (
            rel_tol and abs(num.magnitude * num.scale - g) <= rel_tol * g)
    for k in (1.0, 1e3, 1e6):
        if num.decimals == 0 or k > 1:
            if abs(num.magnitude * k - g) < 0.5 * min(k * 10 ** (-num.decimals), 1.0) + 1e-9 * g:
                return True
    # tables "in millions" with one decimal: 1,234.5 renders 1,234,500,000 exactly, or rounds it
    if num.decimals >= 1:
        k = 1e6
        if abs(num.magnitude * k - g) <= 0.5 * k * 10 ** (-num.decimals):
            return True
    return False


def find_value(text: str, gold: float, kind: str = "money") -> list[Num]:
    return [n for n in numbers(normalize_text(text)) if matches(n, gold, kind=kind)]


_GAP_CHARS = re.compile(r"[\s$()\-—–%*,.\d]*")
_FOOTNOTE = re.compile(r"\(\d\)|\[\d\]")


def _row_gap(gap: str) -> bool:
    """What may sit between a label and its numbers in a flattened table: the rest of the label line (short), then
    lines holding only numbers, dollar signs, dashes, parentheses and footnote marks. Linear time."""
    lines = gap.split("\n")
    if len(lines[0]) > 60:
        return False
    return all(_GAP_CHARS.fullmatch(_FOOTNOTE.sub("", x)) for x in lines[1:])


def label_adjacent(t: str, nums: list[Num], label: re.Pattern, gold: float, *, max_between: int = 4,
                   max_chars: int = 320, prose_chars: int = 120, kind: str = "money") -> bool:
    """`value_after_label` on text already normalised and parsed (`t`, `nums` = numbers(t)): look back from every
    number that renders `gold` for the nearest label within `max_chars`."""
    for i, n in enumerate(nums):
        if not matches(n, gold, kind=kind):
            continue
        lo = max(0, n.start - max_chars)
        last = None
        for lm in label.finditer(t, lo, n.start):
            last = lm
        if last is None:
            continue
        gap = t[last.end() : n.start]
        between = sum(1 for m in nums[max(0, i - max_between - 2) : i] if m.start >= last.end())
        if between > max_between:
            continue
        if _row_gap(gap) or (n.scale != 1.0 and len(gap) <= prose_chars):
            return True
    return False


def value_after_label(text: str, label: re.Pattern, gold: float, **kw) -> bool:
    """True if `gold` is printed right after a match of `label`: in a table row (only numbers, $, parentheses and
    footnote marks between them, at most `max_between` other numbers, within `max_chars`) or in a sentence (a scaled
    number such as "$56.3 billion" within `prose_chars` after the label)."""
    t = normalize_text(text)
    return label_adjacent(t, numbers(t), label, gold, **kw)


# ---------- the grader's side: values as an agent writes them ----------

_AGENT = re.compile(
    r"^\s*(\()?\s*([-−–+])?\s*(?:US\$|USD|\$)?\s*([-−–+])?\s*([\d,]*\.?\d+)\s*(\))?\s*"
    r"(thousands?|millions?|billions?|trillion|k|mm|mn|m|bn|b)?\s*(?:usd|dollars)?\s*$",
    re.I,
)


def parse_agent_number(s: str) -> float | None:
    """Parse a cell value an agent wrote: `$205.0M`, `-83,000,000`, `(83.0) million`, `1.2 billion`. Exactly one
    number per cell; anything else (ranges, two numbers, words) is None, so it scores as wrong."""
    if s is None:
        return None
    s = str(s).strip().replace("−", "-")
    m = _AGENT.match(s)
    if not m:
        return None
    if m.group(2) and m.group(3):  # two signs
        return None
    digits = m.group(4)
    if digits.count(".") > 1 or (("," in digits) and not re.fullmatch(r"\d{1,3}(,\d{3})*(\.\d+)?", digits)):
        return None
    v = float(digits.replace(",", "")) * SCALES.get((m.group(6) or "").lower(), 1.0)
    sign = m.group(2) or m.group(3)
    neg = (m.group(1) and m.group(5)) or sign in ("-", "−", "–")
    if bool(m.group(1)) != bool(m.group(5)):
        return None
    return -v if neg else v


def number_correct(agent: str, gold: float, rel_tol: float = 0.01) -> bool:
    v = parse_agent_number(agent)
    if v is None or not math.isfinite(v):
        return False
    if gold == 0:
        return v == 0
    return (v >= 0) == (gold >= 0) and abs(v - gold) <= rel_tol * abs(gold)


_SUFFIX = re.compile(r"\b(llp|llc|l\.l\.p|inc|incorporated|corp|corporation|co|company|ltd|limited|pc|p\.c|plc|lp|"
                     r"the|n\.a|sa|ag|nv)\b\.?", re.I)
ALIASES = {
    "pwc": "pricewaterhousecoopers", "pricewaterhouse coopers": "pricewaterhousecoopers",
    "ey": "ernst and young", "ernst young": "ernst and young",
    "deloitte": "deloitte and touche", "deloitte touche": "deloitte and touche",
    "kpmg us": "kpmg", "bdo usa": "bdo", "grant thornton us": "grant thornton",
    "new york city": "new york", "nyc": "new york",
    "nasdaq global select market": "nasdaq", "nasdaq global market": "nasdaq", "nasdaq capital market": "nasdaq",
    "nasdaq stock market": "nasdaq", "the nasdaq stock market": "nasdaq", "new york stock exchange": "nyse",
    "nyse american": "nyse american", "nyse mkt": "nyse american",
}


def norm_text(s: str) -> str:
    s = str(s or "").lower().replace("&", " and ")
    s = _SUFFIX.sub(" ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\band and\b", "and", s)
    return ALIASES.get(s, s)


def text_correct(agent: str, gold: str | list[str]) -> bool:
    golds = gold if isinstance(gold, list) else [gold]
    a = norm_text(agent)
    return bool(a) and any(a == norm_text(g) for g in golds)
