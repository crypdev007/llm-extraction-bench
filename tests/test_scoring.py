from datetime import date

from extractbench.schema import Budget, Tender
from extractbench.scoring import FIELDS, requirements_f1, score, token_f1

GOLD = Tender(
    title="Real-Time Bus Tracking Platform",
    issuer="City of Riverton Department of Transportation",
    reference="RFP-2027-014",
    deadline=date(2027, 3, 3),
    budget=Budget(amount=480_000, currency="USD"),
    category="software",
    location="Riverton, Oregon, USA",
    requirements=["SOC 2 Type II hosting", "WCAG 2.1 AA compliance"],
    contact_email="procurement@riverton.example",
)


def test_perfect_prediction_scores_one_everywhere():
    assert score(GOLD, GOLD) == dict.fromkeys(FIELDS, 1.0)


def test_failed_extraction_scores_zero():
    assert set(score(GOLD, None).values()) == {0.0}


def test_text_fields_tolerate_wording_differences():
    pred = GOLD.model_copy(
        update={"issuer": "City of Riverton", "title": "Real-time bus tracking platform for Riverton"}
    )
    s = score(GOLD, pred)
    assert s["issuer"] == 1.0 and s["title"] == 1.0
    assert token_f1("Port of Valmara Authority", "Kestrel University") == 0.0


def test_reference_matches_on_containment():
    gold = GOLD.model_copy(update={"reference": "Pregão Eletrônico nº 045/2027"})
    assert score(gold, gold.model_copy(update={"reference": "045/2027"}))["reference"] == 1.0
    assert score(gold, gold.model_copy(update={"reference": "2027.00.1187"}))["reference"] == 0.0


def test_budget_needs_same_currency_and_close_amount():
    assert score(GOLD, GOLD.model_copy(update={"budget": Budget(amount=480_100, currency="USD")}))["budget"] == 1.0
    assert score(GOLD, GOLD.model_copy(update={"budget": Budget(amount=9_600, currency="USD")}))["budget"] == 0.0
    assert score(GOLD, GOLD.model_copy(update={"budget": Budget(amount=480_000, currency="EUR")}))["budget"] == 0.0
    assert score(GOLD, GOLD.model_copy(update={"budget": None}))["budget"] == 0.0


def test_null_gold_rewards_null_prediction():
    gold = GOLD.model_copy(update={"budget": None})
    assert score(gold, gold)["budget"] == 1.0
    assert score(gold, GOLD)["budget"] == 0.0  # inventing a budget is wrong


def test_requirements_f1():
    gold = ["SOC 2 Type II hosting", "WCAG 2.1 AA compliance"]
    assert requirements_f1(gold, ["Hosting in a SOC 2 Type II data center", "WCAG 2.1 AA accessibility"]) == 1.0
    assert requirements_f1(gold, ["SOC 2 Type II hosting"]) == 2 / 3
    assert requirements_f1([], []) == 1.0
    assert requirements_f1(gold, []) == 0.0
