"""Validate an existing bilingual SFT file and copy it into the project schema."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def read_validated(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"SFT source is missing or empty: {path}")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_number}: invalid messages")
            if record.get("language") not in {"ur", "en"} or not str(record.get("source", "")).strip():
                raise ValueError(f"{path}:{line_number}: language/source metadata missing")
            for message in messages:
                if not isinstance(message, dict):
                    raise ValueError(f"{path}:{line_number}: invalid message")
                if message.get("role") not in {"system", "user", "assistant"}:
                    raise ValueError(f"{path}:{line_number}: invalid role")
                if not isinstance(message.get("content"), str) or not message["content"].strip():
                    raise ValueError(f"{path}:{line_number}: empty message content")
            records.append(record)
    if not records:
        raise ValueError(f"No usable SFT records in {path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--train-fraction", type=float, default=0.90)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=4172026)
    args = parser.parse_args()

    root = args.project_root.resolve()
    records = read_validated(args.input.resolve())
    random.Random(args.seed).shuffle(records)
    train_end = int(len(records) * args.train_fraction)
    validation_end = train_end + int(len(records) * args.validation_fraction)
    splits = {
        "train": records[:train_end],
        "validation": records[train_end:validation_end],
        "test": records[validation_end:],
    }
    output = root / "data" / "processed" / "sft"
    output.mkdir(parents=True, exist_ok=True)
    for name, records_in_split in splits.items():
        with (output / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for record in records_in_split:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"counts": {name: len(items) for name, items in splits.items()}, "seed": args.seed}, indent=2))


if __name__ == "__main__":
    main()
