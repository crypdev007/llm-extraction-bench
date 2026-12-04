"""Run extractors over the dataset, aggregate metrics and render a Markdown report."""

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .dataset import Example
from .extractors import Extractor
from .scoring import FIELDS, score

PRICING_FILE = Path(__file__).resolve().parents[2] / "pricing.yaml"


@dataclass
class DocResult:
    model: str
    doc_id: str
    scores: dict[str, float]
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None
    error: str | None
    prediction: dict | None

    @property
    def accuracy(self) -> float:
        return sum(self.scores.values()) / len(self.scores)


@dataclass
class ModelSummary:
    model: str
    n_docs: int
    accuracy: float
    perfect_docs: int
    failures: int
    p50_latency_s: float
    p95_latency_s: float
    cost_per_1k_docs: float | None
    field_accuracy: dict[str, float] = field(default_factory=dict)


def run(extractor: Extractor, examples: list[Example], concurrency: int = 4) -> list[DocResult]:
    def one(ex: Example) -> DocResult:
        out = extractor.extract(ex.text)
        return DocResult(
            model=extractor.name,
            doc_id=ex.id,
            scores=score(ex.gold, out.tender),
            latency_s=out.latency_s,
            input_tokens=out.input_tokens,
            output_tokens=out.output_tokens,
            error=out.error,
            prediction=out.tender.model_dump(mode="json") if out.tender else None,
        )

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, examples))


def load_pricing(path: Path = PRICING_FILE) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def _cost_per_1k(results: list[DocResult], price: dict[str, float] | None) -> float | None:
    if not price or price.get("input_per_mtok") is None or price.get("output_per_mtok") is None:
        return None
    if any(r.input_tokens is None or r.output_tokens is None for r in results if r.error is None):
        return None
    total = sum(
        (r.input_tokens or 0) * price["input_per_mtok"] + (r.output_tokens or 0) * price["output_per_mtok"]
        for r in results
    )
    return total / 1e6 / len(results) * 1000


def summarize(results: list[DocResult], pricing: dict[str, dict[str, float]] | None = None) -> ModelSummary:
    pricing = pricing or {}
    model = results[0].model
    latencies = sorted(r.latency_s for r in results)
    return ModelSummary(
        model=model,
        n_docs=len(results),
        accuracy=statistics.fmean(r.accuracy for r in results),
        perfect_docs=sum(1 for r in results if all(v == 1.0 for v in r.scores.values())),
        failures=sum(1 for r in results if r.error),
        p50_latency_s=latencies[len(latencies) // 2],
        p95_latency_s=latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))],
        cost_per_1k_docs=0.0 if model.startswith("baseline") else _cost_per_1k(results, pricing.get(model)),
        field_accuracy={f: statistics.fmean(r.scores[f] for r in results) for f in FIELDS},
    )


def _latency(s: float) -> str:
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.1f} s"


def to_markdown(summaries: list[ModelSummary]) -> str:
    rows = sorted(summaries, key=lambda s: s.accuracy, reverse=True)
    out = [
        "| Model | Field accuracy | Perfect docs | Failures | p50 latency | p95 latency | Cost / 1k docs |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in rows:
        cost = "–" if s.cost_per_1k_docs is None else f"${s.cost_per_1k_docs:.2f}"
        out.append(
            f"| `{s.model}` | {s.accuracy:.1%} | {s.perfect_docs}/{s.n_docs} | {s.failures} | "
            f"{_latency(s.p50_latency_s)} | {_latency(s.p95_latency_s)} | {cost} |"
        )
    out += ["", "**Accuracy by field**", "", "| Field | " + " | ".join(f"`{s.model}`" for s in rows) + " |"]
    out.append("|---|" + "---|" * len(rows))
    for f in FIELDS:
        out.append(f"| {f} | " + " | ".join(f"{s.field_accuracy[f]:.0%}" for s in rows) + " |")
    return "\n".join(out) + "\n"


def save(results: list[DocResult], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{results[0].model.replace('/', '__')}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({**r.__dict__, "accuracy": r.accuracy}, ensure_ascii=False) + "\n")
    return path
