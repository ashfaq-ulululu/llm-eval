"""JSON and CSV dataset loaders for evaluation questions and sample corpora."""

import csv
import json
from pathlib import Path

from eval_harness.models import CorpusDocument, EvalExample


def _parse_pipe_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [item.strip() for item in str(value).split("|") if item.strip()]


def load_dataset(path: str | Path) -> list[EvalExample]:
    """Load evaluation examples from a .json or .csv file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("JSON dataset must be a list of question objects.")
        return [EvalExample.model_validate(item) for item in raw]

    if suffix == ".csv":
        examples: list[EvalExample] = []
        with file_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                examples.append(
                    EvalExample(
                        id=(row.get("id") or f"q{idx}").strip(),
                        question=(row.get("question") or "").strip(),
                        expected_answer=(row.get("expected_answer") or "").strip(),
                        relevant_doc_ids=_parse_pipe_list(row.get("relevant_doc_ids")),
                        required_keywords=_parse_pipe_list(row.get("required_keywords")),
                        forbidden_keywords=_parse_pipe_list(row.get("forbidden_keywords")),
                        category=(row.get("category") or "general").strip(),
                    )
                )
        return examples

    raise ValueError(f"Unsupported dataset format '{suffix}'. Use .json or .csv.")


def load_corpus(path: str | Path) -> list[CorpusDocument]:
    """Load corpus documents from a JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {file_path}")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Corpus JSON must be a list of document objects.")
    return [CorpusDocument.model_validate(item) for item in raw]
