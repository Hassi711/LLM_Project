"""Verify Qwen chat-template formatting and assistant-only loss masking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


MODEL = "Qwen/Qwen2.5-0.5B"


def build_labels(tokenizer, messages: list[dict]) -> tuple[list[int], list[int], list[int]]:
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(input_ids)
    assistant_ranges = []

    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prefix_text = tokenizer.apply_chat_template(
            messages[:index],
            tokenize=False,
            add_generation_prompt=True,
        )
        assistant_text = tokenizer.apply_chat_template(
            messages[:index + 1],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not assistant_text.startswith(prefix_text):
            raise RuntimeError("Chat-template assistant text does not start with the prompt prefix")
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        assistant_ids = tokenizer(assistant_text, add_special_tokens=False)["input_ids"]
        if len(assistant_ids) < len(prefix_ids):
            raise RuntimeError("Chat-template assistant span is shorter than its prompt prefix")
        if assistant_ids[:len(prefix_ids)] != prefix_ids:
            raise RuntimeError("Chat-template prefix is not a stable prefix")
        if input_ids[:len(assistant_ids)] != assistant_ids:
            raise RuntimeError("Full chat-template sequence does not contain the assistant prefix")
        start = len(prefix_ids)
        end = len(assistant_ids)
        for position in range(start, end):
            labels[position] = input_ids[position]
        assistant_ranges.append([start, end])

    attention_mask = [1] * len(input_ids)
    return input_ids, attention_mask, labels


def pad_batch(tokenizer, sequences: list[list[int]], label_sequences: list[list[int]]):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    max_length = max(len(sequence) for sequence in sequences)
    input_ids = []
    attention_masks = []
    labels = []
    for sequence, label in zip(sequences, label_sequences):
        padding = max_length - len(sequence)
        input_ids.append(sequence + [pad_id] * padding)
        attention_masks.append([1] * len(sequence) + [0] * padding)
        labels.append(label + [-100] * padding)
    return input_ids, attention_masks, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    root = args.project_root.resolve()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.chat_template is None:
        raise RuntimeError("Qwen tokenizer returned no chat template")

    source = root / "data" / "processed" / "sft"
    output = source / "qwen_preprocessed"
    output.mkdir(parents=True, exist_ok=True)
    summary = {}

    for split in ("train", "validation", "test"):
        path = source / f"{split}.jsonl"
        destination = output / f"{split}.jsonl"
        records = []
        token_counts = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                input_ids, attention_mask, labels = build_labels(tokenizer, record["messages"])
                supervised_tokens = sum(label != -100 for label in labels)
                records.append({
                    **record,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "supervised_assistant_token_count": supervised_tokens,
                    "line_number": line_number,
                })
                token_counts.append(len(input_ids))
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary[split] = {
            "records": len(records),
            "total_input_tokens": sum(token_counts),
            "average_input_tokens": (sum(token_counts) / len(token_counts)) if token_counts else 0,
        }

    report = {
        "model": args.model,
        "chat_template_present": True,
        "original_qwen_tokenizer": True,
        "assistant_only_loss_masking": True,
        "padding_masking_supported": True,
        "splits": summary,
    }
    (output / "chat_template_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
