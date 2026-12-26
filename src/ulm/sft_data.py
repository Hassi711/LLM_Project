"""SFT data: Qwen chat template + assistant-only loss masks + dynamic padding.

Masking reuses ``build_labels`` from ``scripts/sft/prepare_chat_data.py`` (covered by
``scripts/sft/test_chat_masking.py``), so training uses exactly the verified masks.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .common import PROJECT_ROOT, SEED, read_jsonl

sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "sft"))
from prepare_chat_data import build_labels  # noqa: E402


def encode_records(tokenizer, path: str | Path, max_len: int, limit: int | None = None,
                   languages: set[str] | None = None, seed: int = SEED) -> tuple[list[dict], dict]:
    import random

    records = list(read_jsonl(path))
    if languages:
        records = [r for r in records if r.get("language") in languages]
    if limit is not None and len(records) > limit:
        records = random.Random(seed).sample(records, limit)

    encoded, truncated, dropped = [], 0, 0
    for record in records:
        input_ids, _, labels = build_labels(tokenizer, record["messages"])
        if len(input_ids) > max_len:
            truncated += 1
            input_ids, labels = input_ids[:max_len], labels[:max_len]
        if not any(label != -100 for label in labels):
            dropped += 1  # nothing left to learn after truncation
            continue
        encoded.append({"input_ids": input_ids, "labels": labels, "length": len(input_ids),
                        "language": record.get("language"), "source": record.get("source")})
    stats = {"records": len(records), "kept": len(encoded), "truncated": truncated,
             "dropped_no_supervised_tokens": dropped,
             "tokens": sum(e["length"] for e in encoded),
             "supervised_tokens": sum(sum(l != -100 for l in e["labels"]) for e in encoded)}
    return encoded, stats


class SFTCollator:
    """Right-pads input_ids with the pad token and labels with -100."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.multiple = pad_to_multiple_of

    def __call__(self, features: list[dict]) -> dict:
        import torch

        longest = max(len(f["input_ids"]) for f in features)
        if self.multiple:
            longest = ((longest + self.multiple - 1) // self.multiple) * self.multiple
        ids, labels, mask = [], [], []
        for f in features:
            pad = longest - len(f["input_ids"])
            ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            labels.append(list(f["labels"]) + [-100] * pad)
            mask.append([1] * len(f["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}
