# LLM Extraction Benchmark

Which model should you put in production to turn messy documents into structured data?
This project answers that with numbers: it runs several LLMs over a labelled set of procurement tenders,
validates every output against a Pydantic schema, and compares **field-level accuracy, latency and cost**.
A regex baseline shows what you would get without an LLM.

[![CI](https://github.com/crypdev007/llm-extraction-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/crypdev007/llm-extraction-bench/actions/workflows/ci.yml)

![A tender notice and the validated JSON extracted from it](docs/extract-example.png)

<sub>Real output of `extractbench extract` with the offline regex baseline. LLM models return the same
Pydantic-validated schema.</sub>

## Why tenders?

Public tenders are a realistic extraction problem: free-form notices, forwarded emails, tables, OCR noise,
Portuguese and English, and **traps** that break naive parsers. The 12 documents in `data/docs/` are written
from scratch (all organisations are fictional), and each label in `data/labels.jsonl` records the trap it tests:

| Trap | Example |
|---|---|
| Decoy dates | publication, clarification and start dates next to the real deadline |
| Decoy amounts | bid bonds, tender fees, per-lot prices before the total |
| Amendments | "Original due date" followed by "NEW due date" |
| Written-out numbers | "two hundred and ten thousand pounds", "R$ 890 mil", "EUR 1.9 million" |
| Local formats | `22/03/2027`, `04/16/2027`, `30.04.2027`, `3.250.000,00` |
| Wrong email | a forwarded message whose sender is not the bid address |
| Missing data | budget deliberately not disclosed: the right answer is `null` |

## How it works

```mermaid
flowchart LR
    D[Tender text] --> X{Extractor}
    X -->|instructor + Pydantic| L[OpenAI / Anthropic / Gemini]
    X -->|rules| R[Regex baseline]
    L -->|validation error → retry| L
    L --> T[Tender JSON]
    R --> T
    T --> S[Field scoring vs gold labels]
    S --> M[Report: accuracy · latency · cost]
```

- **Schema as contract** (`schema.py`): field descriptions double as instructions, and validators reject bad output
  (a currency that isn't an ISO code, an invalid email). instructor sends the validation error back to the model and
  retries, up to 2 times.
- **One interface for every provider**: `instructor.from_provider("openai/…" | "anthropic/…" | "google/…")`.
- **Field-level scoring** (`scoring.py`):
  - exact match after normalisation for deadline, category, email and budget (same currency, amount within 0.5 %)
  - containment for references (`045/2027` matches `Pregão Eletrônico nº 045/2027`)
  - token F1 ≥ 0.6 for title, issuer and location
  - fuzzy set F1 for the requirement list
  - predicting a value where the label is `null` counts as wrong: inventing a budget is an error
- **Report**: field accuracy, fully correct documents, failures, p50/p95 latency and cost per 1,000 documents,
  plus accuracy broken down by field.

## Results

Baseline, reproducible without API keys (`extractbench run --models baseline`):

<img src="docs/benchmark-run.png" alt="extractbench run output" width="720">

| Model | Field accuracy | Perfect docs | Failures | p50 latency | Cost / 1k docs |
|---|---|---|---|---|---|
| `baseline/regex` | 72.2% | 4/12 | 0 | 0 ms | $0.00 |

| Field | title | issuer | reference | deadline | budget | category | location | email | requirements |
|---|---|---|---|---|---|---|---|---|---|
| `baseline/regex` | 42% | 67% | 50% | 100% | 92% | 92% | 50% | 92% | 67% |

The baseline's rules were written while looking at these 12 documents, so 72 % is a **best case** for rules. They
still fail on anything without a label in front of it: the forwarded email, the prose-only call and the amendment.

<!-- Run the LLM benchmark (see below) and paste results/report.md here. -->
**LLM results:** run `extractbench run --models baseline openai/gpt-4o-mini anthropic/claude-haiku-5-5
google/gemini-2.5-flash` with your API keys and replace this section with `results/report.md`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all,dev]"
pytest                                                   # 27 tests, no API keys needed

extractbench run --models baseline                       # offline baseline
cp .env.example .env                                     # add the keys you have
extractbench run --models baseline openai/gpt-4o-mini anthropic/claude-haiku-5-5 google/gemini-2.5-flash
extractbench extract data/docs/t02-forwarded-email.txt --model openai/gpt-4o-mini
```

Add prices (USD per million tokens) for the models you test to `pricing.yaml` to fill the cost column. They are
left blank because prices change; check each provider's pricing page.

## Project structure

```
src/extractbench/
  schema.py      Tender / Budget Pydantic models with validators
  extractors.py  regex baseline and instructor-based LLM extractor
  parsing.py     date and money parsing for the baseline
  scoring.py     field-level scoring against gold labels
  benchmark.py   concurrent runner, metrics, cost and Markdown report
  cli.py         `extractbench run` and `extractbench extract`
data/
  docs/          12 tender documents (fictional)
  labels.jsonl   gold labels + the trap each document tests
tests/           parsing, scoring and benchmark tests (LLMs replaced by a fake client)
pricing.yaml     per-model token prices for the cost column
```

## Limitations

- 12 documents is enough to show the method and the failure modes, not to rank models with statistical confidence.
  Add documents to `data/` to grow it.
- Token counts come from the final API call, so requests that needed a validation retry are slightly under-costed.
- Free-text fields use a similarity threshold, which can accept a near miss or reject a valid paraphrase.

## License

MIT
