from types import SimpleNamespace

from extractbench.benchmark import run, save, summarize, to_markdown
from extractbench.dataset import load_dataset
from extractbench.extractors import InstructorExtractor, RegexExtractor


class FakeInstructorClient:
    """Mimics `instructor` + an OpenAI-shaped completion, returning the gold label for each document."""

    def __init__(self, examples, fail_ids=()):
        self._gold = {ex.text: ex.gold for ex in examples}
        self._fail = {ex.text for ex in examples if ex.id in fail_ids}
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create_with_completion=self._create))

    def _create(self, response_model, messages, max_retries, **kwargs):
        self.calls.append(kwargs)
        text = messages[-1]["content"].removeprefix("<document>\n").removesuffix("\n</document>")
        if text in self._fail:
            raise RuntimeError("validation failed after retries")
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200)
        return self._gold[text], SimpleNamespace(usage=usage)


def test_baseline_runs_without_any_api_key():
    examples = load_dataset()
    summary = summarize(run(RegexExtractor(), examples))
    assert summary.failures == 0
    assert 0.5 < summary.accuracy < 1.0  # useful, but clearly beatable
    assert summary.cost_per_1k_docs == 0.0


def test_llm_extractor_metrics_cost_and_failures(tmp_path):
    examples = load_dataset()
    client = FakeInstructorClient(examples, fail_ids={"t02-forwarded-email"})
    extractor = InstructorExtractor("openai/fake-model", client=client)
    results = run(extractor, examples, concurrency=3)

    pricing = {"openai/fake-model": {"input_per_mtok": 1.0, "output_per_mtok": 5.0}}
    summary = summarize(results, pricing)
    assert summary.failures == 1
    assert summary.perfect_docs == 11
    assert abs(summary.accuracy - 11 / 12) < 1e-9
    # 11 successful docs x (1000 x $1 + 200 x $5) / 1M tokens, averaged over 12 docs, x 1000 docs
    assert abs(summary.cost_per_1k_docs - 11 * 0.002 / 12 * 1000) < 1e-9

    report = to_markdown([summary, summarize(run(RegexExtractor(), examples))])
    assert report.index("openai/fake-model") < report.index("baseline/regex")  # sorted by accuracy
    assert save(results, tmp_path).exists()


def test_anthropic_gets_max_tokens():
    examples = load_dataset()[:1]
    client = FakeInstructorClient(examples)
    InstructorExtractor("anthropic/fake", client=client).extract(examples[0].text)
    InstructorExtractor("openai/fake", client=client).extract(examples[0].text)
    assert client.calls == [{"max_tokens": 1024}, {}]


def test_missing_price_shows_no_cost():
    examples = load_dataset()[:2]
    results = run(InstructorExtractor("google/unpriced", client=FakeInstructorClient(examples)), examples)
    assert summarize(results, {}).cost_per_1k_docs is None
    assert "–" in to_markdown([summarize(results, {})])
