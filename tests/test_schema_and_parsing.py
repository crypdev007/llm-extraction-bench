from datetime import date

import pytest
from pydantic import ValidationError

from extractbench.dataset import load_dataset
from extractbench.parsing import find_dates, find_money, parse_number
from extractbench.schema import Budget, Tender


def test_currency_is_normalised_and_validated():
    assert Budget(amount=10, currency="eur").currency == "EUR"
    with pytest.raises(ValidationError):
        Budget(amount=10, currency="euros")
    with pytest.raises(ValidationError):
        Budget(amount=0, currency="EUR")


def test_email_is_validated():
    t = Tender(title="x", issuer="y", category="other", contact_email=" Bids@Example.ORG ")
    assert t.contact_email == "bids@example.org"
    with pytest.raises(ValidationError):
        Tender(title="x", issuer="y", category="other", contact_email="not an email")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("3.250.000,00", 3_250_000), ("12,400,000", 12_400_000), ("1.9", 1.9), ("480,000", 480_000), ("890", 890)],
)
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


def test_find_money_handles_symbols_and_scales():
    assert find_money("Orçamento máximo: R$ 890 mil.") == [(890_000, "BRL")]
    assert find_money("EUR 1.9 million for the full term") == [(1_900_000, "EUR")]
    assert find_money("Budget up to £18,000.") == [(18_000, "GBP")]
    assert find_money("$2,300,000 total") == [(2_300_000, "USD")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("no later than March 3, 2027", date(2027, 3, 3)),
        ("Closing date: 2027-02-19", date(2027, 2, 19)),
        ("30.04.2027, 16:00", date(2027, 4, 30)),
        ("prazo 22/03/2027", date(2027, 3, 22)),
        ("Quotes due: 04/16/2027", date(2027, 4, 16)),
        ("até 07 de maio de 2027", date(2027, 5, 7)),
        ("by 2 June 2027", date(2027, 6, 2)),
    ],
)
def test_find_dates(text, expected):
    assert find_dates(text)[-1][1] == expected


def test_dataset_loads_and_labels_validate():
    examples = load_dataset()
    assert len(examples) == 12
    assert len({e.id for e in examples}) == 12
    assert all(e.text.strip() and e.traps for e in examples)
