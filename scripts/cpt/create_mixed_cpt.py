"""Create a reproducible Urdu-English CPT mixture using the Qwen tokenizer."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import tempfile

from transformers import AutoTokenizer


EOT = "<|endoftext|>"


def iter_documents(path: Path):
    buffer = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            pieces = line.split(EOT)
            for index, piece in enumerate(pieces):
                if index < len(pieces) - 1:
                    buffer.append(piece)
                    document = "".join(buffer).strip()
                    if document:
                        yield document
                    buffer = []
                else:
                    buffer.append(piece)
    document = "".join(buffer).strip()
    if document:
        yield document


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--urdu-proportion", type=float, default=0.75)
    parser.add_argument("--english-proportion", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=4172026)
    args = parser.parse_args()

    if abs(args.urdu_proportion + args.english_proportion - 1.0) > 1e-9:
        raise ValueError("Urdu and English proportions must sum to 1.")

    root = args.project_root.resolve()
    urdu_train = root / "data" / "processed" / "train.txt"
    english_train = root / "data" / "raw" / "english" / "train.txt"
    english_val = root / "data" / "raw" / "english" / "val.txt"
    for path in (urdu_train, english_train):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required CPT source is missing or empty: {path}")
    if not english_val.is_file() or english_val.stat().st_size == 0:
        raise FileNotFoundError(f"English validation data is missing or empty: {english_val}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    urdu_tokens = 0
    urdu_documents = 0
    for document in iter_documents(urdu_train):
        urdu_documents += 1
        urdu_tokens += count_tokens(tokenizer, document)

    target_english_tokens = round(urdu_tokens * args.english_proportion / args.urdu_proportion)
    english_tokens = 0
    english_documents = 0
    temp_directory = tempfile.TemporaryDirectory(dir=str(root / "outputs"))
    english_temp = Path(temp_directory.name) / "english_replay.jsonl"
    with english_temp.open("w", encoding="utf-8", newline="\n") as handle:
        for document in iter_documents(english_train):
            tokens = count_tokens(tokenizer, document)
            if english_tokens + tokens > target_english_tokens:
                break
            record = {"text": document, "language": "en", "source": "english_replay_buffer"}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            english_documents += 1
            english_tokens += tokens
    if english_documents == 0:
        raise ValueError("No English replay documents were selected.")
    rng = random.Random(args.seed)

    output = root / "data" / "processed" / "cpt" / "train.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    urdu_iterator = iter_documents(urdu_train)
    english_iterator = (
        json.loads(line)["text"]
        for line in english_temp.open("r", encoding="utf-8")
    )
    urdu_remaining = urdu_documents
    english_remaining = english_documents
    next_urdu = next(urdu_iterator, None)
    next_english = next(english_iterator, None)
    document_index = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        while next_urdu is not None or next_english is not None:
            use_urdu = next_english is None
            if next_urdu is not None and next_english is not None:
                urdu_weight = urdu_remaining / (urdu_remaining + english_remaining)
                use_urdu = rng.random() < urdu_weight
            if use_urdu:
                record = {"text": next_urdu, "language": "ur", "source": "assignment1_urdu_cleaned_corpus"}
                next_urdu = next(urdu_iterator, None)
                urdu_remaining -= 1
            else:
                record = {"text": next_english, "language": "en", "source": "english_replay_buffer"}
                next_english = next(english_iterator, None)
                english_remaining -= 1
            record.update({
                "document_id": f"cpt-mixed-{document_index}",
                "end_of_document": EOT,
            })
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            document_index += 1
    temp_directory.cleanup()

    urdu_val_output = root / "data" / "processed" / "cpt" / "urdu_validation.jsonl"
    english_val_output = root / "data" / "processed" / "cpt" / "english_validation.jsonl"
    for destination, source, language in (
        (urdu_val_output, root / "data" / "processed" / "val.txt", "ur"),
        (english_val_output, english_val, "en"),
    ):
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for index, document in enumerate(iter_documents(source)):
                record = {
                    "text": document,
                    "language": language,
                    "source": "assignment1_urdu_cleaned_corpus" if language == "ur" else "english_replay_buffer",
                    "document_id": f"{language}-validation-{index}",
                    "end_of_document": EOT,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "model": args.model,
        "seed": args.seed,
        "urdu_proportion_target": args.urdu_proportion,
        "english_proportion_target": args.english_proportion,
        "qwen_token_counts": {"ur": urdu_tokens, "en": english_tokens},
        "qwen_token_language_distribution": {
            "ur": urdu_tokens / (urdu_tokens + english_tokens),
            "en": english_tokens / (urdu_tokens + english_tokens),
        },
        "documents": {"ur": urdu_documents, "en": english_documents},
        "end_of_document_separator": EOT,
    }
    (root / "data" / "processed" / "cpt" / "mixture_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
