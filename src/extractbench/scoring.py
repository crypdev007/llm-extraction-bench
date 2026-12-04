"""Field-level scoring against gold labels.

Exact fields (deadline, category, email, budget) must match after normalisation. Free-text fields (title, issuer,
location) count as correct when their token F1 with the gold value is >= 0.6, because "City of Riverton" and
"City of Riverton Department of Transportation" name the same buyer. Requirements are scored as a fuzzy set F1.
"""

import re
import unicodedata

from .schema import Tender

FIELDS = ["title", "issuer", "reference", "deadline", "budget", "category", "location", "contact_email", "requirements"]
TEXT_THRESHOLD = 0.6
REQUIREMENT_THRESHOLD = 0.5
BUDGET_TOLERANCE = 0.005  # 0.5 %


def _tokens(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", s)


def token_f1(a: str, b: str) -> float:
    ta, tb = set(_tokens(a)), set(_tokens(b))
    if not ta or not tb:
        return float(ta == tb)
    common = len(ta & tb)
    if not common:
        return 0.0
    precision, recall = common / len(tb), common / len(ta)
    return 2 * precision * recall / (precision + recall)


def _alnum(s: str) -> str:
    return "".join(_tokens(s))


def requirements_f1(gold: list[str], pred: list[str]) -> float:
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    unmatched = list(pred)
    hits = 0
    for g in gold:
        best = max(unmatched, key=lambda p: token_f1(g, p), default=None)
        if best is not None and token_f1(g, best) >= REQUIREMENT_THRESHOLD:
            hits += 1
            unmatched.remove(best)
    precision, recall = hits / len(pred), hits / len(gold)
    return 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)


def score_field(name: str, gold: Tender, pred: Tender) -> float:
    g, p = getattr(gold, name), getattr(pred, name)
    if name == "requirements":
        return requirements_f1(g, p)
    if g is None or p is None:
        return float(g is None and p is None)
    if name in ("title", "issuer", "location"):
        return float(token_f1(g, p) >= TEXT_THRESHOLD)
    if name == "reference":  # "045/2027" matches "Pregão Eletrônico Nº 045/2027"
        ga, pa = _alnum(g), _alnum(p)
        return float(bool(ga) and bool(pa) and (ga in pa or pa in ga))
    if name == "budget":
        return float(g.currency == p.currency and abs(g.amount - p.amount) <= BUDGET_TOLERANCE * g.amount)
    return float(g == p)


def score(gold: Tender, pred: Tender | None) -> dict[str, float]:
    if pred is None:
        return dict.fromkeys(FIELDS, 0.0)
    return {name: score_field(name, gold, pred) for name in FIELDS}
