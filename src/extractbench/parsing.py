"""Deterministic date and money parsing, used by the regex baseline."""

import re
from datetime import date

_MONTH_NAMES = [
    "january february march april may june july august september october november december",  # English
    "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",  # Portuguese
]
MONTHS = {name: i for names in _MONTH_NAMES for i, name in enumerate(names.split(), start=1)}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"), "dmy"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), "slash"),
    (re.compile(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I), "mdy_name"),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:de\s+)?({_MONTH_RE})\s+(?:de\s+)?(\d{{4}})\b", re.I), "dmy_name"),
]


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[int, date]]:
    """All dates in `text` as (position, date), in order of appearance."""
    found: list[tuple[int, date]] = []
    for pattern, kind in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            g = m.groups()
            if kind == "ymd":
                d = _safe_date(int(g[0]), int(g[1]), int(g[2]))
            elif kind == "dmy":
                d = _safe_date(int(g[2]), int(g[1]), int(g[0]))
            elif kind == "slash":  # dd/mm unless that is impossible
                a, b, y = int(g[0]), int(g[1]), int(g[2])
                d = _safe_date(y, a, b) if b > 12 else _safe_date(y, b, a)
            elif kind == "mdy_name":
                d = _safe_date(int(g[2]), MONTHS[g[0].lower()], int(g[1]))
            else:
                d = _safe_date(int(g[2]), MONTHS[g[1].lower()], int(g[0]))
            if d:
                found.append((m.start(), d))
    return sorted(found)


_CURRENCY_SYMBOLS = {"R$": "BRL", "US$": "USD", "$": "USD", "€": "EUR", "£": "GBP"}
_CUR = r"(?P<cur>USD|EUR|GBP|BRL|R\$|US\$|\$|€|£)"
_NUM = r"(?P<num>\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)"
_SCALE = r"(?:\s*(?P<scale>million|milhões|milhão|mil|thousand)\b)?"
_MONEY = re.compile(rf"{_CUR}\s*{_NUM}{_SCALE}", re.I)
_SCALES = {"million": 1e6, "milhões": 1e6, "milhão": 1e6, "mil": 1e3, "thousand": 1e3}


def parse_number(raw: str) -> float:
    """Parse '3.250.000,00', '12,400,000', '1.9' and similar into a float."""
    if "," in raw and "." in raw:
        decimal = "," if raw.rfind(",") > raw.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        return float(raw.replace(thousands, "").replace(decimal, "."))
    for sep in (",", "."):
        if sep in raw:
            if re.fullmatch(rf"\d{{1,3}}(?:\{sep}\d{{3}})+", raw):
                return float(raw.replace(sep, ""))
            return float(raw.replace(sep, "."))
    return float(raw)


def find_money(text: str) -> list[tuple[float, str]]:
    """All currency amounts in `text` as (amount, ISO currency), in order of appearance."""
    out = []
    for m in _MONEY.finditer(text):
        cur = m.group("cur")
        code = _CURRENCY_SYMBOLS.get(cur, cur.upper())
        amount = parse_number(m.group("num"))
        if m.group("scale"):
            amount *= _SCALES[m.group("scale").lower()]
        out.append((amount, code))
    return out
