"""Small helpers shared by data, training, and evaluation scripts."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED = 4172026
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Qwen2.5 special tokens
ENDOFTEXT = "<|endoftext|>"  # document separator / pad
IM_END = "<|im_end|>"  # end of chat turn

_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN = re.compile(r"[A-Za-z]")


def set_seed(seed: int = SEED) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def urdu_script_ratio(text: str) -> float:
    """Share of Arabic-script letters among Arabic-script + Latin letters (0 if neither)."""
    arabic = len(_ARABIC_SCRIPT.findall(text))
    latin = len(_LATIN.findall(text))
    total = arabic + latin
    return arabic / total if total else 0.0


def detect_language(text: str, threshold: float = 0.5) -> str:
    """Coarse script-based language id: 'ur', 'en', or 'unknown' (no letters)."""
    arabic = len(_ARABIC_SCRIPT.findall(text))
    latin = len(_LATIN.findall(text))
    if arabic + latin == 0:
        return "unknown"
    return "ur" if arabic / (arabic + latin) >= threshold else "en"


def stop_token_ids(tokenizer) -> list[int]:
    ids = []
    for token in (IM_END, ENDOFTEXT):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            ids.append(token_id)
    return ids


END_CONFIDENCE = 0.02  # top-token probability below which a turn is ended (see end_of_turn_processor)


def end_of_turn_processor(end_id: int, threshold: float = END_CONFIDENCE):
    """Logits processor that ends the turn when the next-token distribution collapses.

    Qwen2.5-0.5B (base) ties input and output embeddings, and its <|im_end|> row is effectively
    untrained. LoRA SFT keeps embeddings frozen, so the fine-tuned models cannot raise
    p(<|im_end|>): where an answer should end they instead spread probability almost uniformly
    over thousands of tokens and greedy decoding emits junk such as "_Parms". Teacher-forced on
    60 validation conversations (sft_from_cpt), the top-token probability is < 0.02 at 78% of
    answer ends and never below 0.033 at the 4,139 positions inside answers. Mapping such a
    collapse to <|im_end|> therefore ends turns without cutting answers short. It is applied to
    every model, so decoding stays identical across the comparison."""
    import torch
    from transformers import LogitsProcessor

    class EndOfTurn(LogitsProcessor):
        def __call__(self, input_ids, scores):
            collapsed = torch.softmax(scores.float(), dim=-1).max(dim=-1).values < threshold
            if collapsed.any():
                scores[collapsed] = torch.finfo(scores.dtype).min
                scores[collapsed, end_id] = 0
            return scores

    return EndOfTurn()


def native_bf16() -> bool:
    """True only on GPUs with native bf16 (compute capability >= 8.0: A100, L4, ...).
    torch.cuda.is_bf16_supported() can return True on a T4, where bf16 is emulated and slow."""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def pick_dtype():
    """bf16 on Ampere+ GPUs, fp16 on older GPUs (T4), fp32 on CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.bfloat16 if native_bf16() else torch.float16
    return torch.float32


def load_yaml(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
