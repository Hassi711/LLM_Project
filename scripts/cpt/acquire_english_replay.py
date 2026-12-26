"""Configurable acquisition of an English replay dataset.

No dataset is downloaded by this script unless --download is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def iter_records(dataset_name: str, config: str | None, split: str, text_field: str, max_documents: int):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install 'datasets' before downloading the English replay corpus.") from exc
    dataset = load_dataset(dataset_name, config, split=split, streaming=True)
    seen = 0
    for record in dataset:
        text = clean_text(str(record.get(text_field, "")))
        if text:
            yield text
            seen += 1
            if max_documents and seen >= max_documents:
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    parser.add_argument("--config", default="CC-MAIN-2024-10")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--license", default="ODC-BY-1.0")
    parser.add_argument("--source-url", default="https://huggingface.co/datasets/HuggingFaceFW/fineweb")
    parser.add_argument("--max-documents", type=int, default=100000)
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=4172026)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    root = args.project_root.resolve()
    output = root / "data" / "raw" / "english"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": args.dataset,
        "config": args.config,
        "revision": args.revision,
        "license": args.license,
        "source_url": args.source_url,
        "text_field": args.text_field,
        "requested_max_documents": args.max_documents,
        "validation_fraction": args.validation_fraction,
        "fixed_seed": args.seed,
        "download_requested": args.download,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output / "source_manifest.json"

    if not args.download:
        manifest["status"] = "not_downloaded"
        manifest["instructions"] = "Run again with --download after verifying dataset access and license."
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "not_downloaded", "manifest": str(manifest_path)}, indent=2))
        return

    import random
    rng = random.Random(args.seed)
    train_path = output / "train.txt"
    val_path = output / "val.txt"
    seen_hashes = set()
    counts = {"train": 0, "val": 0}

    with train_path.open("w", encoding="utf-8", newline="\n") as train_out, val_path.open("w", encoding="utf-8", newline="\n") as val_out:
        for text in iter_records(args.dataset, args.config, "train", args.text_field, args.max_documents):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            split = "val" if rng.random() < args.validation_fraction else "train"
            destination = val_out if split == "val" else train_out
            destination.write(text + "\n<|endoftext|>\n")
            counts[split] += 1

    manifest.update({
        "status": "downloaded_and_cleaned",
        "train_file": str(train_path),
        "validation_file": str(val_path),
        "documents": counts,
        "deduplication": "exact SHA-256 after NFC and whitespace cleaning",
        "end_of_document_separator": "<|endoftext|>",
    })
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
