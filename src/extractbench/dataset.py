import json
from dataclasses import dataclass
from pathlib import Path

from .schema import Tender

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    gold: Tender
    traps: str = ""


def load_dataset(data_dir: Path = DATA_DIR) -> list[Example]:
    examples = []
    for line in (data_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (data_dir / "docs" / f"{row['id']}.txt").read_text(encoding="utf-8")
        examples.append(
            Example(id=row["id"], text=text, gold=Tender.model_validate(row["label"]), traps=row.get("traps", ""))
        )
    return examples
