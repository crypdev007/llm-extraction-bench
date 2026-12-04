"""The target schema. Field descriptions double as extraction instructions for the LLM, and validators reject
bad output so instructor can retry with the validation error as feedback."""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Category = Literal[
    "software",  # building or licensing software
    "hardware",  # supplying equipment or devices
    "it_services",  # operating or supporting IT: hosting, managed platforms, help desks
    "construction",  # building, civil and repair works
    "consulting",  # advisory, studies, technical assistance
    "facility_services",  # cleaning, security, maintenance of premises
    "other",
]

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$")


class Budget(BaseModel):
    amount: float = Field(
        gt=0, description="Plain number, e.g. 3250000 for 'R$ 3.250.000,00' or 1900000 for '1.9 million'"
    )
    currency: str = Field(description="ISO 4217 code: USD, EUR, GBP, BRL, ...")

    @field_validator("currency")
    @classmethod
    def _iso_code(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError("currency must be a 3-letter ISO 4217 code such as USD or EUR")
        return v


class Tender(BaseModel):
    title: str = Field(description="Short name of what is being procured")
    issuer: str = Field(description="Organisation issuing the tender (the buyer)")
    reference: str | None = Field(None, description="Tender / notice / solicitation number")
    deadline: date | None = Field(
        None,
        description="Date bids or proposals must be submitted by. Not publication, clarification or start dates. "
        "If an amendment changes it, use the new date.",
    )
    budget: Budget | None = Field(
        None,
        description="Estimated contract value or maximum budget for the whole contract. Never a bid bond, guarantee, "
        "fee or a single lot when a total is given. Null if not stated.",
    )
    category: Category
    location: str | None = Field(None, description="Where the work is performed or delivered (city, region, country)")
    requirements: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Mandatory eligibility or technical requirements as short phrases, in the document's language",
    )
    contact_email: str | None = Field(None, description="Email for bids or questions about the tender")

    @field_validator("contact_email")
    @classmethod
    def _email(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().lower()
        if not _EMAIL.match(v):
            raise ValueError(f"'{v}' is not a valid email address")
        return v
