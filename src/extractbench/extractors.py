"""Extractors turn document text into a validated `Tender`.

- RegexExtractor: hand-written rules, no model. The "before LLMs" baseline every model must beat.
- InstructorExtractor: any LLM supported by instructor ("openai/...", "anthropic/...", "google/..."), with
  Pydantic validation and automatic retries that feed validation errors back to the model.
"""

import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from .parsing import find_dates, find_money
from .schema import Budget, Tender

SYSTEM_PROMPT = """You extract procurement tenders into a strict schema.
Rules:
- deadline: the date bids or proposals must be submitted by. Ignore publication, clarification and contract-start
  dates. If an amendment changes the deadline, use the new one.
- budget: the estimated or maximum value of the whole contract. Never a bid bond, guarantee, tender fee or a single lot
  when a total is given. Convert written or abbreviated amounts to a plain number ("R$ 890 mil" -> 890000).
- currency: ISO 4217 code. R$ -> BRL, € -> EUR, £ -> GBP, $ -> USD unless the document says otherwise.
- requirements: mandatory eligibility or technical requirements as short phrases, in the document's language.
- contact_email: the address for bids or questions, not the sender of a forwarded message.
- Use null for anything the document does not state. Never guess."""


@dataclass
class Extraction:
    tender: Tender | None
    latency_s: float
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class Extractor(Protocol):
    name: str

    def extract(self, text: str) -> Extraction: ...


# --- Baseline ------------------------------------------------------------------------------------------------

_FIELD_LINE = re.compile(r"^\s*\|?\s*(?P<key>[^:|]{2,40}?)\s*[:|]\s*(?P<val>.+?)\s*\|?\s*$")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_REFERENCE = re.compile(
    r"(?:reference|ref\.|notice number|solicitation\s*#|itt no\.|n[ºo°]\.?)\s*:?\s*([A-Z0-9][A-Z0-9/\-.]{3,}[A-Z0-9])",
    re.I,
)
_DEADLINE_KW = re.compile(r"deadline|closing|due|submi|must reach|close|limite|propostas até|until|by \d", re.I)
_BUDGET_KW = re.compile(r"budget|value|amount|ceiling|valor|orçamento", re.I)
_BULLET = re.compile(r"^\s*(?:[-•*]|\d+\.)\s+(.+)$")
_REQ_HEADER = re.compile(r"requir|eligib|criteria|must|demonstrate|exigências|requisitos", re.I)

_CATEGORY_KEYWORDS = {
    "facility_services": ["limpeza", "cleaning", "security guard"],
    "construction": ["works", "construction", "repaint", "quay", "dredging", "obras"],
    "hardware": ["workstations", "equipment", "devices", "freezers", "hardware"],
    "it_services": ["help desk", "managed", "operations", "hosting"],
    "consulting": ["consult", "technical assistance", "strategy", "advisory"],
    "software": ["software", "platform", "app", "aplicativo"],
}


def _labelled_values(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        if m := _FIELD_LINE.match(line):
            values.setdefault(m.group("key").strip().lower(), m.group("val").strip())
    return values


def _pick(values: dict[str, str], *keys: str) -> str | None:
    for key in keys:
        for k, v in values.items():
            if key in k:
                return v
    return None


class RegexExtractor:
    name = "baseline/regex"

    def extract(self, text: str) -> Extraction:
        start = time.perf_counter()
        values = _labelled_values(text)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        deadline = None
        for line in lines:
            if _DEADLINE_KW.search(line) and (dates := find_dates(line)):
                deadline = dates[-1][1]  # last matching line wins: amendments put the new date last

        budget = None
        for line in lines:
            if _BUDGET_KW.search(line) and (money := find_money(line)):
                budget = Budget(amount=money[0][0], currency=money[0][1])
                break

        requirements: list[str] = []
        in_block = False
        for line in text.splitlines():
            if _REQ_HEADER.search(line) and not _BULLET.match(line):
                in_block = True
                continue
            if in_block and (m := _BULLET.match(line)):
                requirements.append(m.group(1).strip())
            elif in_block and requirements and not line.strip():
                break

        lowered = text.lower()
        category = max(_CATEGORY_KEYWORDS, key=lambda c: sum(lowered.count(k) for k in _CATEGORY_KEYWORDS[c]))
        if not any(k in lowered for k in _CATEGORY_KEYWORDS[category]):
            category = "other"

        ref = _REFERENCE.search(text)
        email = _EMAIL.search(text)
        try:
            tender = Tender(
                title=_pick(values, "title", "subject", "objeto") or lines[0],
                issuer=_pick(values, "contracting authority", "issued by") or lines[0],
                reference=ref.group(1) if ref else None,
                deadline=deadline,
                budget=budget,
                category=category,
                location=_pick(values, "location", "place of", "local de execução", "delivery"),
                requirements=requirements[:8],
                contact_email=email.group(0) if email else None,
            )
            return Extraction(tender=tender, latency_s=time.perf_counter() - start)
        except ValidationError as e:
            return Extraction(tender=None, latency_s=time.perf_counter() - start, error=str(e)[:300])


# --- LLMs via instructor ---------------------------------------------------------------------------------------


def _usage(completion: Any) -> tuple[int | None, int | None]:
    """Token usage across provider response shapes (OpenAI, Anthropic, Gemini)."""
    if (u := getattr(completion, "usage", None)) is not None:
        return (
            getattr(u, "prompt_tokens", None) or getattr(u, "input_tokens", None),
            getattr(u, "completion_tokens", None) or getattr(u, "output_tokens", None),
        )
    if (u := getattr(completion, "usage_metadata", None)) is not None:
        return getattr(u, "prompt_token_count", None), getattr(u, "candidates_token_count", None)
    return None, None


class InstructorExtractor:
    def __init__(self, model: str, max_retries: int = 2, client: Any = None) -> None:
        """`model` is an instructor provider string, e.g. "openai/gpt-4o-mini" or "anthropic/claude-haiku-5-5"."""
        if client is None:
            import instructor

            client = instructor.from_provider(model)
        self.name, self.client, self.max_retries = model, client, max_retries

    def extract(self, text: str) -> Extraction:
        kwargs: dict[str, Any] = {}
        if self.name.startswith("anthropic/"):
            kwargs["max_tokens"] = 1024  # required by the Anthropic API
        start = time.perf_counter()
        try:
            tender, completion = self.client.chat.completions.create_with_completion(
                response_model=Tender,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"<document>\n{text}\n</document>"},
                ],
                max_retries=self.max_retries,
                **kwargs,
            )
        except Exception as e:  # provider errors and exhausted validation retries both count as failures
            return Extraction(
                tender=None, latency_s=time.perf_counter() - start, error=f"{type(e).__name__}: {e}"[:300]
            )
        tokens_in, tokens_out = _usage(completion)
        return Extraction(tender, time.perf_counter() - start, input_tokens=tokens_in, output_tokens=tokens_out)


def build_extractor(spec: str) -> Extractor:
    if spec in ("baseline", "baseline/regex", "regex"):
        return RegexExtractor()
    return InstructorExtractor(spec)
