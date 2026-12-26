"""Prepare Assignment 1 Urdu corpus splits for Qwen/CPT consumption.

This script only converts the already-cleaned train.txt, val.txt, and test.txt
files. It does not clean, normalize, deduplicate, or retrain a tokenizer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


EOT = "<|endoftext|>"


def iter_documents(path: Path):
    buffer = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split(EOT)
            for index, part in enumerate(parts):
                if index < len(parts) - 1:
                    buffer.append(part)
                    document = "".join(buffer).strip()
                    if document:
                        yield document
                    buffer = []
                else:
                    buffer.append(part)
    document = "".join(buffer).strip()
    if document:
        yield document


def write_jsonl(source: Path, destination: Path, language: str, seed: int) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = words = bytes_written = 0
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        for document_index, text in enumerate(iter_documents(source)):
            record = {
                "text": text,
                "language": language,
                "source": "assignment1_urdu_cleaned_corpus",
                "document_id": f"urdu-{source.stem}-{document_index}",
                "end_of_document": EOT,
            }
            line = json.dumps(record, ensure_ascii=False)
            out.write(line + "\n")
            count += 1
            words += len(text.split())
            bytes_written += len((line + "\n").encode("utf-8"))
    return {
        "documents": count,
        "words": words,
        "dataset_size_bytes": bytes_written,
        "source": str(source),
        "fixed_seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--seed", type=int, default=4172026)
    args = parser.parse_args()

    root = args.project_root.resolve()
    processed = root / "data" / "processed"
    output = processed / "cpt"
    summary = {}
    for split in ("train", "val", "test"):
        source = processed / f"{split}.txt"
        source.decode("utf-8") if False else None
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty Assignment 1 split: {source}")
        text = source.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Assignment 1 split contains no text: {source}")
        destination = output / {
            "train": "urdu_train.jsonl",
            "val": "urdu_validation.jsonl",
            "test": "urdu_test.jsonl",
        }[split]
        summary[split] = write_jsonl(source, destination, "ur", args.seed)

    report = output / "urdu_cpt_source_summary.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": summary, "report": str(report)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
