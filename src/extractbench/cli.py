"""Command line interface.

extractbench run --models baseline openai/gpt-4o-mini anthropic/claude-haiku-5-5 google/gemini-2.5-flash
extractbench extract path/to/tender.txt --model openai/gpt-4o-mini
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .benchmark import load_pricing, run, save, summarize, to_markdown
from .dataset import load_dataset
from .extractors import Extractor, build_extractor


def _extractor(spec: str) -> Extractor:
    try:
        return build_extractor(spec)
    except Exception as e:  # missing SDK or API key
        sys.exit(f"Cannot create extractor '{spec}': {e}\nInstall the provider extra and set its API key in .env.")


def _run(args: argparse.Namespace) -> None:
    examples = load_dataset()[: args.limit] if args.limit else load_dataset()
    pricing = load_pricing()
    summaries = []
    for spec in args.models:
        extractor = _extractor(spec)
        print(f"Running {extractor.name} on {len(examples)} documents...", file=sys.stderr)
        results = run(extractor, examples, args.concurrency)
        save(results, args.out)
        for r in results:
            if r.error:
                print(f"  {r.doc_id}: {r.error}", file=sys.stderr)
        summaries.append(summarize(results, pricing))
    report = to_markdown(summaries)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    print(report)


def _extract(args: argparse.Namespace) -> None:
    out = _extractor(args.model).extract(args.file.read_text(encoding="utf-8"))
    if out.tender is None:
        sys.exit(f"Extraction failed: {out.error}")
    print(json.dumps(out.tender.model_dump(mode="json"), indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    load_dotenv()  # API keys from .env, if present
    parser = argparse.ArgumentParser(
        prog="extractbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="benchmark one or more models on the labelled dataset")
    p_run.add_argument("--models", nargs="+", default=["baseline"])
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--limit", type=int, help="only use the first N documents")
    p_run.add_argument("--out", type=Path, default=Path("results"))
    p_run.set_defaults(func=_run)

    p_ext = sub.add_parser("extract", help="extract a single document and print the JSON")
    p_ext.add_argument("file", type=Path)
    p_ext.add_argument("--model", default="baseline")
    p_ext.set_defaults(func=_extract)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
