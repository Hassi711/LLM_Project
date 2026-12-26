"""Validate a bilingual SFT JSONL dataset without fabricating records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            records.append(record)
    return records


def validate_record(record: dict, path: Path, line_number: int) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"{path}:{line_number}: messages must contain at least user and assistant messages")
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    if "user" not in roles or "assistant" not in roles:
        raise ValueError(f"{path}:{line_number}: messages must contain user and assistant roles")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(f"{path}:{line_number}: every message must be an object")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"{path}:{line_number}: unsupported message role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{path}:{line_number}: message content is empty")
    if record.get("language") not in {"ur", "en", "bilingual", "mixed"}:
        raise ValueError(f"{path}:{line_number}: language must be 'ur', 'en', 'bilingual', or 'mixed'")
    if record.get("prompt_language") not in {"ur", "en", "mixed", "unknown"}:
        raise ValueError(f"{path}:{line_number}: invalid prompt_language")
    if record.get("response_language") not in {"ur", "en", "mixed", "unknown"}:
        raise ValueError(f"{path}:{line_number}: invalid response_language")
    if not isinstance(record.get("task_type"), str) or not record["task_type"].strip():
        raise ValueError(f"{path}:{line_number}: task_type metadata is required")
    if not isinstance(record.get("source"), str) or not record["source"].strip():
        raise ValueError(f"{path}:{line_number}: source metadata is required")
    if not isinstance(record.get("source_id"), str) or not record["source_id"].strip():
        raise ValueError(f"{path}:{line_number}: source_id metadata is required")
    if not isinstance(record.get("license"), str) or not record["license"].strip():
        raise ValueError(f"{path}:{line_number}: license metadata is required")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.project_root.resolve()

    base = root / "data" / "processed" / "sft"
    split_records = {}
    split_text = {}
    for split in ("train", "validation", "test"):
        path = base / f"{split}.jsonl"
        records = read_jsonl(path)
        split_records[split] = records
        split_text[split] = set()
        for index, record in enumerate(records, 1):
            validate_record(record, path, index)
            canonical = json.dumps(record["messages"], ensure_ascii=False, sort_keys=True)
            split_text[split].add(canonical)

    leaked = {
        split: len(split_text[split] & set().union(*(split_text[other] for other in split_records if other != split)))
        for split in split_records
    }
    if any(leaked.values()):
        raise ValueError(f"Exact SFT train/validation/test leakage detected: {leaked}")

    print(json.dumps({
        "status": "valid_schema",
        "counts": {split: len(records) for split, records in split_records.items()},
        "leakage": leaked,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
