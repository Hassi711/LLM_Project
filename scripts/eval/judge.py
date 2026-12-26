"""LLM-as-a-Judge: score every generated response with Claude against a fixed rubric.

Blind, pointwise grading: the judge never sees which model wrote a response; each
(prompt, response) pair is scored on its own against the reference (when available).
Results are appended to a JSONL file, and finished (model, prompt) pairs are skipped,
so an interrupted run can simply be restarted.

Setup (runs on any machine, no GPU):
    pip install anthropic
    ant auth login            # or: set ANTHROPIC_API_KEY

    python scripts/eval/judge.py                       # all files in outputs/evaluation/generations
    python scripts/eval/judge.py --models cpt_sft sft_only --limit 5   # quick check first
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ulm.common import SEED, read_jsonl  # noqa: E402

JUDGE_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You are an expert bilingual (Urdu and English) evaluator grading the answers of small \
language models for a university research project. You are fluent in Urdu (Nastaliq/Arabic script) and English.

You will receive a task category, the user's prompt, the language the answer is expected to be written in, \
an optional reference answer, and the model's response. Grade only the response.

Scoring rubric (integers):
- correctness (1-5): factual accuracy and task success. For translation: meaning preserved. For summarization: \
faithful to the source with the key points. 1 = wrong / unrelated, 3 = partly correct, 5 = fully correct.
- fluency (1-5): grammaticality and naturalness in the language the response is written in. \
1 = broken or garbled text, 3 = understandable with errors, 5 = native-like.
- instruction_following (1-5): does it do what was asked (format, length, task) without rambling, \
repeating itself, or continuing the conversation with invented user turns?
- language_consistency (0 or 1): 1 if the response is written in the expected language (English words \
inside an otherwise-Urdu answer for names or technical terms are fine), else 0.
- hallucination (true/false): true if the response states invented facts not supported by the prompt, \
the reference, or well-known knowledge.
- overall (1-10): holistic quality as an assistant answer.

The reference answer is one acceptable answer, not the only one: do not penalise correct answers that are \
worded differently. Empty, truncated, or degenerate (repetitive) responses should score low. \
Keep `rationale` to one or two sentences, in English."""

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "correctness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "fluency": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "instruction_following": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "language_consistency": {"type": "integer", "enum": [0, 1]},
        "hallucination": {"type": "boolean"},
        "overall": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
    },
    "required": ["rationale", "correctness", "fluency", "instruction_following",
                 "language_consistency", "hallucination", "overall"],
    "additionalProperties": False,
}
LANG_NAME = {"ur": "Urdu", "en": "English"}


def build_user_message(row: dict, max_response_chars: int) -> str:
    response = row["response"]
    if len(response) > max_response_chars:
        response = response[:max_response_chars] + "\n[... response truncated for grading ...]"
    reference = row.get("reference") or "(none: judge against the prompt / source text)"
    return (
        f"<category>{row['category']}</category>\n"
        f"<expected_language>{LANG_NAME.get(row['expected_language'], row['expected_language'])}</expected_language>\n"
        f"<prompt>\n{row['prompt']}\n</prompt>\n"
        f"<reference_answer>\n{reference}\n</reference_answer>\n"
        f"<model_response>\n{response if response else '(empty response)'}\n</model_response>"
    )


def judge_one(client, row: dict, args) -> dict:
    import anthropic

    base = {"model": row["model"], "id": row["id"], "judge_model": args.judge_model}
    try:
        response = client.beta.messages.create(
            model=args.judge_model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_message(row, args.max_response_chars)}],
            output_config={"effort": args.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # re-run on a fallback model if a safety classifier declines
        )
    except anthropic.RateLimitError as e:
        return {**base, "error": f"rate_limited: {e}"}
    except anthropic.APIStatusError as e:
        return {**base, "error": f"api_status_{e.status_code}: {e.message}"}
    except anthropic.APIConnectionError as e:
        return {**base, "error": f"connection: {e}"}

    if response.stop_reason == "refusal":
        return {**base, "error": "refusal"}
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        return {**base, "error": f"no_text (stop_reason={response.stop_reason})"}
    scores = json.loads(text)
    return {**base, **scores, "served_by": response.model,
            "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generations-dir", default=str(ROOT / "outputs/evaluation/generations"))
    p.add_argument("--models", nargs="*", help="model names (file stems) to judge; default: all")
    p.add_argument("--out", default=str(ROOT / "outputs/evaluation/judgments.jsonl"))
    p.add_argument("--judge-model", default=JUDGE_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None, help="judge at most N prompts per model")
    p.add_argument("--max-response-chars", type=int, default=6000)
    args = p.parse_args()

    import anthropic

    rows = []
    for path in sorted(Path(args.generations_dir).glob("*.jsonl")):
        if args.models and path.stem not in args.models:
            continue
        rows.extend(list(read_jsonl(path))[: args.limit])
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {(r["model"], r["id"]) for r in read_jsonl(out) if "error" not in r}
    todo = [r for r in rows if (r["model"], r["id"]) not in done]
    random.Random(SEED).shuffle(todo)  # interleave models so no model is graded in one burst
    print(f"{len(rows)} responses, {len(done)} already judged, {len(todo)} to judge with {args.judge_model}")
    if not todo:
        return

    client = anthropic.Anthropic()
    lock = threading.Lock()
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(judge_one, client, row, args) for row in todo]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            errors += "error" in result
            with lock:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} judged ({errors} errors)")
    if errors:
        print(f"{errors} judgments failed; re-run the same command to retry them.")


if __name__ == "__main__":
    main()
