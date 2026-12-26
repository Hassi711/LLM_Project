"""Token-budgeted Urdu/English mixtures for continual pre-training.

Pipeline:
1. ``build_pool``: shuffle documents (fixed seed), tokenize with the original Qwen
   tokenizer, append ``<|endoftext|>`` after every document, and save the flat token
   stream as a uint32 ``.npy`` file. One pool per language, built once and cached.
2. ``build_mix``: take a prefix of each pool (``total_tokens * urdu_fraction`` Urdu
   tokens, the rest English), cut each into ``seq_len`` blocks, and shuffle the blocks.
   Because every mixture takes a *prefix* of the same shuffled pools, the mixtures are
   nested: the 95% Urdu run sees all the Urdu text the 75% run saw, and so on.
   Only the mixing ratio changes between ablation runs; the total token budget is fixed.
3. ``BlockDataset``: serve the blocks to the HF ``Trainer`` (labels = input_ids).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .common import ENDOFTEXT, SEED, read_jsonl


def iter_txt_documents(path: str | Path) -> Iterator[str]:
    """Yield documents from a text file whose documents are separated by <|endoftext|>."""
    buffer: list[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            pieces = line.split(ENDOFTEXT)
            for index, piece in enumerate(pieces):
                buffer.append(piece)
                if index < len(pieces) - 1:
                    document = "".join(buffer).strip()
                    if document:
                        yield document
                    buffer = []
    document = "".join(buffer).strip()
    if document:
        yield document


def iter_documents(path: str | Path) -> Iterator[str]:
    path = Path(path)
    if path.suffix == ".jsonl":
        for record in read_jsonl(path):
            text = (record.get("text") or "").strip()
            if text:
                yield text
    else:
        yield from iter_txt_documents(path)


def tokenize_documents(
    tokenizer,
    documents: Iterable[str],
    max_tokens: int | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, int]:
    """Tokenize documents into one flat uint32 stream with EOS after each document."""
    eos_id = tokenizer.convert_tokens_to_ids(ENDOFTEXT)
    chunks: list[np.ndarray] = []
    total = 0
    used_docs = 0
    batch: list[str] = []

    def flush(texts: list[str]) -> bool:
        nonlocal total, used_docs
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids in encoded:
            ids.append(eos_id)
            chunks.append(np.asarray(ids, dtype=np.uint32))
            total += len(ids)
            used_docs += 1
            if max_tokens is not None and total >= max_tokens:
                return True
        return False

    done = False
    for document in documents:
        batch.append(document)
        if len(batch) >= batch_size:
            done = flush(batch)
            batch = []
            if done:
                break
    if batch and not done:
        flush(batch)

    stream = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint32)
    if max_tokens is not None:
        stream = stream[:max_tokens]
    return stream, used_docs


def build_pool(
    tokenizer,
    source: str | Path,
    out_path: str | Path,
    max_tokens: int | None,
    seed: int = SEED,
) -> dict:
    """Shuffle documents of ``source`` and save the first ``max_tokens`` tokens."""
    documents = list(iter_documents(source))
    random.Random(seed).shuffle(documents)
    stream, used_docs = tokenize_documents(tokenizer, documents, max_tokens=max_tokens)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, stream)
    info = {
        "source": str(source),
        "documents_available": len(documents),
        "documents_used": used_docs,
        "tokens": int(stream.size),
        "max_tokens_requested": max_tokens,
        "seed": seed,
    }
    Path(str(out_path) + ".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def to_blocks(stream: np.ndarray, seq_len: int) -> np.ndarray:
    n_blocks = stream.size // seq_len
    return stream[: n_blocks * seq_len].reshape(n_blocks, seq_len)


def build_mix(
    urdu_pool: np.ndarray,
    english_pool: np.ndarray,
    total_tokens: int,
    urdu_fraction: float,
    seq_len: int,
    seed: int = SEED,
) -> tuple[np.ndarray, dict]:
    """Return shuffled [n_blocks, seq_len] training blocks with the requested token mix."""
    if not 0.0 <= urdu_fraction <= 1.0:
        raise ValueError("urdu_fraction must be in [0, 1]")
    urdu_tokens = int(round(total_tokens * urdu_fraction))
    english_tokens = total_tokens - urdu_tokens
    if urdu_tokens > urdu_pool.size:
        raise ValueError(f"Urdu pool has {urdu_pool.size:,} tokens; {urdu_tokens:,} requested")
    if english_tokens > english_pool.size:
        raise ValueError(f"English pool has {english_pool.size:,} tokens; {english_tokens:,} requested")

    urdu_blocks = to_blocks(urdu_pool[:urdu_tokens], seq_len)
    english_blocks = to_blocks(english_pool[:english_tokens], seq_len)
    blocks = np.concatenate([urdu_blocks, english_blocks], axis=0)
    is_urdu = np.concatenate([np.ones(len(urdu_blocks), bool), np.zeros(len(english_blocks), bool)])
    order = np.random.default_rng(seed).permutation(len(blocks))
    blocks, is_urdu = blocks[order], is_urdu[order]
    info = {
        "total_tokens_requested": total_tokens,
        "urdu_fraction_requested": urdu_fraction,
        "seq_len": seq_len,
        "urdu_blocks": int(len(urdu_blocks)),
        "english_blocks": int(len(english_blocks)),
        "urdu_tokens": int(urdu_blocks.size),
        "english_tokens": int(english_blocks.size),
        "urdu_fraction_actual": float(urdu_blocks.size / max(1, blocks.size)),
        "seed": seed,
    }
    return blocks, info


def load_eval_blocks(tokenizer, source: str | Path, seq_len: int, max_blocks: int | None = None) -> np.ndarray:
    """Tokenize a held-out file (document order kept) into non-overlapping blocks."""
    stream, _ = tokenize_documents(tokenizer, iter_documents(source))
    blocks = to_blocks(stream, seq_len)
    if max_blocks is not None and len(blocks) > max_blocks:
        idx = np.random.default_rng(SEED).choice(len(blocks), size=max_blocks, replace=False)
        blocks = blocks[np.sort(idx)]
    return blocks


class BlockDataset:
    """Torch-style dataset over a [n_blocks, seq_len] token array (labels = inputs)."""

    def __init__(self, blocks: np.ndarray):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict:
        import torch

        ids = torch.from_numpy(self.blocks[index].astype(np.int64))
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}
