"""Clean, standardize, deduplicate and split genuine downloaded SFT datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path


SEED = 4172026
URDU_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

LICENSES = {
    "nassimjp/urdu-instruct": "CC-BY-SA-4.0",
    "Almanships/Urdu-Training-for-NLP": "Apache-2.0",
    "databricks/databricks-dolly-15k": "CC-BY-SA-3.0",
}

URLS = {
    "nassimjp/urdu-instruct": "https://huggingface.co/datasets/nassimjp/urdu-instruct",
    "Almanships/Urdu-Training-for-NLP": "https://huggingface.co/datasets/Almanships/Urdu-Training-for-NLP",
    "databricks/databricks-dolly-15k": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
}


def clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def script_language(text: str) -> str:
    urdu = len(URDU_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    if urdu and latin:
        return "mixed"
    if urdu:
        return "ur"
    if latin:
        return "en"
    return "unknown"


def record_language(prompt: str, response: str) -> tuple[str, str, str]:
    prompt_language = script_language(prompt)
    response_language = script_language(response)
    if prompt_language in {"ur", "mixed"} or response_language in {"ur", "mixed"}:
        if prompt_language == "en" and response_language == "ur":
            language = "ur"
        elif prompt_language == "ur" and response_language == "en":
            language = "bilingual"
        elif prompt_language == "mixed" or response_language == "mixed":
            language = "bilingual"
        else:
            language = "ur"
    else:
        language = "en"
    return language, prompt_language, response_language


def canonical_messages(messages: list[dict]) -> str:
    parts = []
    for message in messages:
        parts.append(str(message.get("role", "")) + ":" + clean_text(message.get("content")))
    return " ".join(parts).casefold()


def simhash(text: str) -> int:
    normalized = re.sub(r"\W+", " ", clean_text(text).casefold(), flags=re.UNICODE)
    words = normalized.split()
    shingles = []
    if len(words) <= 3:
        shingles = [" ".join(words)]
    else:
        shingles = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    if not shingles:
        return 0
    vector = [0] * 64
    for shingle in shingles:
        digest = int(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).hexdigest(), 16)
        for bit in range(64):
            vector[bit] += 1 if digest & (1 << bit) else -1
    result = 0
    for bit, value in enumerate(vector):
        if value > 0:
            result |= 1 << bit
    return result


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def standardized(record: dict, source: str) -> dict | None:
    source_id = str(record.get("__source_id", "")).strip()
    revision = str(record.get("__source_revision", "")).strip()
    if source == "nassimjp/urdu-instruct":
        instruction = clean_text(record.get("instruction"))
        response = clean_text(record.get("output"))
        category = clean_text(record.get("category"))
        task_type = {
            "qa": "question_answering",
            "reasoning": "reasoning",
            "generation": "generation",
            "ethics": "ethics",
            "translation": "translation",
            "classification": "classification",
            "sentiment": "sentiment",
        }.get(category.lower(), "instruction_following")
    elif source == "Almanships/Urdu-Training-for-NLP":
        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            return None
        instruction = clean_text(messages[0].get("content")) if isinstance(messages[0], dict) else ""
        response = clean_text(messages[1].get("content")) if isinstance(messages[1], dict) else ""
        lowered = instruction.casefold()
        if "ترجمہ" in lowered or "translation" in lowered:
            task_type = "translation"
        elif "خلاصہ" in lowered or "summar" in lowered:
            task_type = "summarization"
        elif "درست" in lowered or "grammar" in lowered:
            task_type = "grammar_correction"
        elif "مکمل" in lowered:
            task_type = "text_completion"
        elif "رسمی" in lowered or "informal" in lowered or "formal" in lowered:
            task_type = "formal_informal_conversion"
        elif "سوال" in lowered or "جواب" in lowered:
            task_type = "question_answering"
        else:
            task_type = "instruction_following"
    else:
        instruction = clean_text(record.get("instruction"))
        context = clean_text(record.get("context"))
        answer = clean_text(record.get("response"))
        if context:
            instruction = f"Reference context:\n{context}\n\nInstruction:\n{instruction}"
        response = answer
        task_type = clean_text(record.get("category")).replace("-", "_").replace(" ", "_").lower()
        task_type = task_type or "instruction_following"

    if not instruction or not response:
        return None
    language, prompt_language, response_language = record_language(instruction, response)
    return {
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ],
        "language": language,
        "prompt_language": prompt_language,
        "response_language": response_language,
        "task_type": task_type,
        "source": source,
        "source_id": source_id,
        "source_revision": revision,
        "license": LICENSES[source],
    }


def near_duplicate(record: dict, kept_hashes: set[int]) -> bool:
    text = canonical_messages(record["messages"])
    return hamming(simhash(text), 0) < 0 if False else False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    root = args.project_root.resolve()
    raw = root / "data" / "raw" / "sft"

    source_specs = [
        ("nassimjp/urdu-instruct", raw / "nassimjp--urdu-instruct"),
        ("Almanships/Urdu-Training-for-NLP", raw / "Almanships--Urdu-Training-for-NLP"),
        ("databricks/databricks-dolly-15k", raw / "databricks--databricks-dolly-15k"),
    ]

    removal_reasons = Counter()
    source_stats = {}
    official_test = []
    remaining = []
    exact_seen = set()
    test_simhashes = []

    for source, source_dir in source_specs:
        original = 0
        retained = 0
        for split_file in sorted(source_dir.glob("*.jsonl")):
            if split_file.name == "source_manifest.json":
                continue
            split_name = split_file.stem
            for record in read_jsonl(split_file):
                original += 1
                item = standardized(record, source)
                if item is None:
                    instruction = ""
                    if source == "nassimjp/urdu-instruct":
                        instruction = clean_text(record.get("instruction"))
                        if not instruction:
                            removal_reasons["empty_instruction"] += 1
                        elif not clean_text(record.get("output")):
                            removal_reasons["empty_response"] += 1
                    elif source == "Almanships/Urdu-Training-for-NLP":
                        removal_reasons["malformed_messages"] += 1
                    else:
                        if not clean_text(record.get("instruction")):
                            removal_reasons["empty_instruction"] += 1
                        else:
                            removal_reasons["empty_response"] += 1
                    continue
                canonical = canonical_messages(item["messages"])
                exact = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                if exact in exact_seen:
                    removal_reasons["exact_duplicate"] += 1
                    continue

                record_hash = simhash(canonical)
                if split_name == "test" and source == "nassimjp/urdu-instruct":
                    if any(hamming(record_hash, old) <= 4 for old in test_simhashes):
                        removal_reasons["near_duplicate"] += 1
                        continue
                    exact_seen.add(exact)
                    test_simhashes.append(record_hash)
                    official_test.append(item)
                else:
                    remaining.append((item, exact, record_hash))
                retained += 1
        source_stats[source] = {"original": original}

    test_exact = {hashlib.sha256(canonical_messages(r["messages"]).encode("utf-8")).hexdigest() for r in official_test}
    test_hashes = [simhash(canonical_messages(r["messages"])) for r in official_test]

    pool = []
    exact_pool = set(test_exact)
    pool_hashes = test_hashes[:]
    for item, exact, record_hash in remaining:
        if exact in exact_pool:
            removal_reasons["exact_duplicate"] += 1
            continue
        if any(hamming(record_hash, old) <= 4 for old in pool_hashes):
            removal_reasons["near_duplicate"] += 1
            continue
        exact_pool.add(exact)
        pool_hashes.append(record_hash)
        pool.append(item)

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    test_extra_end = int(len(pool) * 0.05)
    val_extra_end = test_extra_end + int(len(pool) * 0.05)
    extra_test = pool[:test_extra_end]
    extra_validation = pool[test_extra_end:val_extra_end]
    train = pool[val_extra_end:]
    test = official_test + extra_test
    validation = extra_validation

    output = root / "data" / "processed" / "sft"
    output.mkdir(parents=True, exist_ok=True)
    split_items = {"train": train, "validation": validation, "test": test}
    split_hashes = {
        name: {
            hashlib.sha256(canonical_messages(record["messages"]).encode("utf-8")).hexdigest()
            for record in records
        }
        for name, records in split_items.items()
    }
    leakage = {}
    for name, hashes in split_hashes.items():
        others = set().union(*(other for other_name, other in split_hashes.items() if other_name != name))
        leakage[name] = len(hashes & others)
    if any(leakage.values()):
        raise RuntimeError(f"Exact SFT split leakage: {leakage}")

    for name, records in split_items.items():
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    language_counts = Counter(record["language"] for records in split_items.values() for record in records)
    prompt_counts = Counter(record["prompt_language"] for records in split_items.values() for record in records)
    response_counts = Counter(record["response_language"] for records in split_items.values() for record in records)
    source_counts = Counter(record["source"] for records in split_items.values() for record in records)
    task_counts = Counter(record["task_type"] for records in split_items.values() for record in records)
    all_records = [record for records in split_items.values() for record in records]
    instruction_lengths = [len(record["messages"][0]["content"]) for record in all_records]
    response_lengths = [len(record["messages"][1]["content"]) for record in all_records]
    file_sizes = {
        name: (output / f"{name}.jsonl").stat().st_size
        for name in ("train", "validation", "test")
    }
    chat_manifest_path = output / "qwen_preprocessed" / "chat_template_manifest.json"
    qwen_stats = {}
    if chat_manifest_path.is_file():
        qwen_stats = json.loads(chat_manifest_path.read_text(encoding="utf-8")).get("splits", {})
    translation_count = sum(record["task_type"] == "translation" for records in split_items.values() for record in records)
    code_switch_count = sum(
        record["language"] == "bilingual" or record["prompt_language"] == "mixed" or record["response_language"] == "mixed"
        for records in split_items.values()
        for record in records
    )

    summary = {
        "seed": args.seed,
        "sources": {},
        "totals": {
            "original_records": sum(stats["original"] for stats in source_stats.values()),
            "retained_records": sum(len(records) for records in split_items.values()),
            "removed_records": sum(removal_reasons.values()),
            "removal_reasons": dict(sorted(removal_reasons.items())),
        },
        "splits": {name: len(records) for name, records in split_items.items()},
        "language_distribution": dict(language_counts),
        "prompt_language_distribution": dict(prompt_counts),
        "response_language_distribution": dict(response_counts),
        "translation_records": translation_count,
        "code_switching_or_bilingual_records": code_switch_count,
        "task_type_distribution": dict(sorted(task_counts.items())),
        "source_retained_records": dict(source_counts),
        "average_instruction_length_chars": (
            sum(instruction_lengths) / len(instruction_lengths) if instruction_lengths else 0
        ),
        "average_response_length_chars": (
            sum(response_lengths) / len(response_lengths) if response_lengths else 0
        ),
        "file_sizes_bytes": file_sizes,
        "qwen_token_statistics": qwen_stats,
        "exact_split_leakage": leakage,
    }
    for source, stats in source_stats.items():
        summary["sources"][source] = {
            **stats,
            "retained": source_counts[source],
            "url": URLS[source],
            "license": LICENSES[source],
        }

    manifest = {
        "seed": args.seed,
        "files": {
            name: str(output / f"{name}.jsonl")
            for name in ("train", "validation", "test")
        },
        "sources": summary["sources"],
        "schema": [
            "messages",
            "language",
            "prompt_language",
            "response_language",
            "task_type",
            "source",
            "source_id",
            "source_revision",
            "license",
        ],
        "split_policy": "Nassim test split preserved when available; remaining deduplicated records split 90/5/5.",
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
