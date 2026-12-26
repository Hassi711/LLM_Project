"""Validate CPT/SFT datasets, proportions, and metadata for the semester project."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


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
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_number}: empty usable text")
            records.append(record)
    return records


def corpus_stats(path: Path, tokenizer) -> dict:
    if not path.is_file():
        return {"exists": False, "size_bytes": 0, "documents": 0, "words": 0, "qwen_tokens": 0}
    documents = 0
    words = 0
    qwen_tokens = 0
    carry = ""
    batch = []
    separator = "<|endoftext|>"
    with path.open("r", encoding="utf-8") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            combined = carry + chunk
            pieces = combined.split(separator)
            carry = pieces.pop()
            for piece in pieces:
                document = piece.strip()
                if not document:
                    continue
                documents += 1
                words += len(document.split())
                batch.append(document)
                if len(batch) >= 128:
                    encoded = tokenizer(batch, add_special_tokens=False, truncation=False)
                    qwen_tokens += sum(len(ids) for ids in encoded["input_ids"])
                    batch.clear()
    final_document = carry.strip()
    if final_document:
        documents += 1
        words += len(final_document.split())
        batch.append(final_document)
    if batch:
        encoded = tokenizer(batch, add_special_tokens=False, truncation=False)
        qwen_tokens += sum(len(ids) for ids in encoded["input_ids"])
    return {
        "exists": True,
        "size_bytes": path.stat().st_size,
        "documents": documents,
        "words": words,
        "qwen_tokens": qwen_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    args = parser.parse_args()
    root = args.project_root.resolve()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    existing_splits = {}
    for split in ("train", "val", "test"):
        path = root / "data" / "processed" / f"{split}.txt"
        existing_splits[split] = corpus_stats(path, tokenizer)
        if existing_splits[split]["exists"] and existing_splits[split]["documents"] == 0:
            raise ValueError(f"No documents found in {path}")

    mixed_path = root / "data" / "processed" / "cpt" / "train.jsonl"
    mixed_records = read_jsonl(mixed_path)
    mixed_languages = Counter()
    mixed_tokens = Counter()
    mixed_sources = Counter()
    hashes = set()
    for record in mixed_records:
        language = record.get("language")
        source = record.get("source")
        if language not in {"ur", "en"}:
            raise ValueError("Mixed CPT record has invalid or missing language metadata")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Mixed CPT record has missing source metadata")
        text = record["text"]
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in hashes:
            raise ValueError("Duplicate exact text found within mixed CPT training JSONL")
        hashes.add(digest)
        mixed_languages[language] += 1
        mixed_tokens[language] += len(tokenizer(text, add_special_tokens=False)["input_ids"])
        mixed_sources[source] += 1

    sft_base = root / "data" / "processed" / "sft"
    sft_counts = {}
    for split in ("train", "validation", "test"):
        path = sft_base / f"{split}.jsonl"
        records = read_jsonl(path)
        sft_counts[split] = len(records)
        if records:
            from scripts.sft.validate_sft import validate_record
            for index, record in enumerate(records, 1):
                validate_record(record, path, index)

    total_mixed_tokens = sum(mixed_tokens.values())
    distribution = (
        {language: tokens / total_mixed_tokens for language, tokens in mixed_tokens.items()}
        if total_mixed_tokens else {}
    )
    summary = {
        "model": args.model,
        "urdu_assignment_splits": existing_splits,
        "cpt_mixed": {
            "exists": mixed_path.is_file(),
            "documents": len(mixed_records),
            "language_document_counts": dict(mixed_languages),
            "qwen_tokens": dict(mixed_tokens),
            "language_token_distribution": distribution,
            "source_metadata": dict(mixed_sources),
            "dataset_size_bytes": mixed_path.stat().st_size if mixed_path.is_file() else 0,
        },
        "sft": {
            "counts": sft_counts,
            "status": "empty_ready_for_real_data" if sum(sft_counts.values()) == 0 else "records_present",
        },
    }
    report = root / "reports" / "dataset_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report written to {report}")


if __name__ == "__main__":
    main()
