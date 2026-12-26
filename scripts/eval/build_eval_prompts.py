"""Build the fixed bilingual evaluation prompt set (QA, summarization, translation).

Prompts come only from held-out data that no model is trained or validated on:
* ``data/processed/sft/test.jsonl``: real instruction/reference pairs
  (nassimjp/urdu-instruct, Almanships/Urdu-Training-for-NLP, databricks-dolly-15k)
* ``data/processed/cpt/urdu_test.jsonl``: held-out Urdu news/wiki passages, wrapped in a
  fixed Urdu summarization instruction (no reference; the judge compares to the passage).

    python scripts/eval/build_eval_prompts.py
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ulm.common import SEED, read_jsonl, write_jsonl  # noqa: E402

# (bucket, category, expected response language, how many, record filter)
BUCKETS = [
    ("qa_ur", "qa", "ur", 12, lambda r: r["task_type"] == "question_answering"
        and r["prompt_language"] == "ur" and r["response_language"] == "ur"),
    ("qa_en", "qa", "en", 12, lambda r: r["task_type"] in {"open_qa", "general_qa", "closed_qa"}
        and r["prompt_language"] == "en" and r["response_language"] == "en"),
    ("sum_en", "summarization", "en", 8, lambda r: r["task_type"] == "summarization"
        and r["prompt_language"] == "en" and r["response_language"] == "en"),
    ("sum_ur", "summarization", "ur", 5, lambda r: r["task_type"] == "summarization"
        and r["prompt_language"] == "ur" and r["response_language"] == "ur"),
    ("tr_ur_en", "translation", "en", 10, lambda r: r["task_type"] == "translation"
        and r["prompt_language"] == "ur" and r["response_language"] == "en"),
    ("tr_en_ur", "translation", "ur", 10, lambda r: r["task_type"] == "translation"
        and r["prompt_language"] == "en" and r["response_language"] == "ur"),
]
URDU_SUMMARY_INSTRUCTION = "درج ذیل متن کا دو سے تین جملوں میں اردو میں خلاصہ لکھیں:\n\n"
N_PASSAGE_SUMMARIES = 6


def passage(text: str, min_words: int = 90, max_words: int = 170) -> str | None:
    """First few complete sentences of a document, within a word budget."""
    sentences = [s.strip() for s in re.split(r"(?<=[۔؟!])\s+", text) if s.strip()]
    out, words = [], 0
    for sentence in sentences:
        n = len(sentence.split())
        if words + n > max_words:
            break
        out.append(sentence)
        words += n
    return " ".join(out) if words >= min_words else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sft-test", default=str(ROOT / "data/processed/sft/test.jsonl"))
    p.add_argument("--urdu-test", default=str(ROOT / "data/processed/cpt/urdu_test.jsonl"))
    p.add_argument("--out", default=str(ROOT / "data/processed/evaluation/eval_prompts.jsonl"))
    p.add_argument("--max-prompt-chars", type=int, default=2500)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    rng = random.Random(args.seed)

    records = [r for r in read_jsonl(args.sft_test)
               if len(r["messages"]) == 2 and len(r["messages"][0]["content"]) <= args.max_prompt_chars]
    prompts = []
    for bucket, category, expected, n, keep in BUCKETS:
        pool = [r for r in records if keep(r)]
        rng.shuffle(pool)
        seen, chosen = set(), []
        for r in pool:
            key = r["messages"][0]["content"][:60]
            if key in seen:
                continue
            seen.add(key)
            chosen.append(r)
            if len(chosen) == n:
                break
        if len(chosen) < n:
            print(f"[warn] {bucket}: only {len(chosen)} of {n} available")
        for i, r in enumerate(chosen):
            prompts.append({
                "id": f"{bucket}_{i:02d}", "bucket": bucket, "category": category,
                "prompt_language": r["prompt_language"], "expected_language": expected,
                "prompt": r["messages"][0]["content"], "reference": r["messages"][1]["content"],
                "source": r["source"], "source_id": r.get("source_id"), "task_type": r["task_type"],
            })

    documents = list(read_jsonl(args.urdu_test))
    rng.shuffle(documents)
    made = 0
    for doc in documents:
        text = passage(doc["text"])
        if text is None:
            continue
        prompts.append({
            "id": f"sum_ur_passage_{made:02d}", "bucket": "sum_ur", "category": "summarization",
            "prompt_language": "ur", "expected_language": "ur",
            "prompt": URDU_SUMMARY_INSTRUCTION + text, "reference": None,
            "source": "assignment1_urdu_test_split", "source_id": doc.get("document_id"),
            "task_type": "summarization",
        })
        made += 1
        if made == N_PASSAGE_SUMMARIES:
            break

    write_jsonl(args.out, prompts)
    print(f"wrote {len(prompts)} prompts to {args.out}")
    print(Counter(p["bucket"] for p in prompts))
    print(Counter(p["expected_language"] for p in prompts))


if __name__ == "__main__":
    main()
