"""LLM-as-a-Judge: score every generated response against a fixed rubric.

Blind, pointwise grading: the judge never sees which model wrote a response; each
(prompt, response) pair is scored on its own against the reference (when available).
Results are appended to a JSONL file, and finished (model, prompt) pairs are skipped,
so an interrupted run can simply be restarted.

Two backends:
  local  (default, free): an open-weights instruct model run on the local GPU with transformers.
         python scripts/eval/judge.py --judge-model Qwen/Qwen2.5-7B-Instruct
         python scripts/eval/judge.py --judge-model Qwen/Qwen2.5-7B-Instruct --load-4bit   # 16 GB GPUs (T4)
  claude (paid API, no GPU):
         pip install anthropic; ant auth login   # or set ANTHROPIC_API_KEY
         python scripts/eval/judge.py --backend claude

    python scripts/eval/judge.py --models cpt_sft sft_only --limit 5   # quick check first
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ulm.common import SEED, read_jsonl  # noqa: E402

CLAUDE_JUDGE = "claude-opus-5-5"
LOCAL_JUDGE = "Qwen/Qwen2.5-7B-Instruct"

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

# Local models get no schema-constrained decoding, so the output format is spelled out in the prompt.
LOCAL_FORMAT = """

Reply with ONLY a JSON object, no other text, in exactly this form:
{"rationale": "<one or two sentences>", "correctness": <1-5>, "fluency": <1-5>, "instruction_following": <1-5>, \
"language_consistency": <0 or 1>, "hallucination": <true or false>, "overall": <1-10>}"""

RANGES = {"correctness": (1, 5), "fluency": (1, 5), "instruction_following": (1, 5),
          "language_consistency": (0, 1), "overall": (1, 10)}


def parse_scores(text: str) -> dict | None:
    """Extract and validate the scores from a free-form model reply; None if unusable.

    Accepts a JSON object, or (fallback) "Key (range): value" lines, which small models sometimes write instead."""
    obj = None
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict):
        obj = {}
        for key in (*RANGES, "hallucination"):
            m = re.search(key.replace("_", r"[\s_-]") + r"[^:\n]*:\s*\**\s*(true|false|yes|no|\d+(?:\.\d+)?)",
                          text, flags=re.I)
            if m:
                obj[key] = m.group(1)
        m = re.search(r"rationale[^:\n]*:\s*(.+)", text, flags=re.I)
        obj["rationale"] = m.group(1).strip() if m else ""
    out = {"rationale": str(obj.get("rationale", ""))[:1000]}
    for key, (lo, hi) in RANGES.items():
        try:
            value = int(round(float(obj[key])))
        except (KeyError, TypeError, ValueError):
            return None
        if not lo <= value <= hi:
            return None
        out[key] = value
    hall = obj.get("hallucination")
    if isinstance(hall, str):
        hall = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}.get(hall.strip().lower())
    elif isinstance(hall, int) and not isinstance(hall, bool) and hall in (0, 1):
        hall = bool(hall)
    if not isinstance(hall, bool):
        return None
    out["hallucination"] = hall
    return out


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


def judge_one_claude(client, row: dict, args) -> dict:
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


class LocalJudge:
    """Batched greedy judging with a Hugging Face chat model; unparseable replies are retried with sampling."""

    def __init__(self, model_id: str, load_4bit: bool):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"device_map": "auto"}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else (
                torch.float16 if torch.cuda.is_available() else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()

    def generate(self, prompts: list[str], sample: bool) -> list[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        gen = {"max_new_tokens": 300, "pad_token_id": self.tok.pad_token_id}
        gen.update({"do_sample": True, "temperature": 0.7, "top_p": 0.95} if sample else {"do_sample": False})
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **gen)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def prompt(self, row: dict, max_chars: int) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT + LOCAL_FORMAT},
                    {"role": "user", "content": build_user_message(row, max_chars)}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def judge(self, rows: list[dict], args) -> list[dict]:
        prompts = [self.prompt(r, args.max_response_chars) for r in rows]
        results: list[dict | None] = [None] * len(rows)
        raw = [""] * len(rows)
        pending = list(range(len(rows)))
        for attempt in range(3):  # greedy first, then two sampled retries for unparseable replies
            if not pending:
                break
            texts = self.generate([prompts[i] for i in pending], sample=attempt > 0)
            still = []
            for i, text in zip(pending, texts):
                raw[i] = text
                scores = parse_scores(text)
                if scores is None:
                    still.append(i)
                else:
                    results[i] = scores
            pending = still
        base = lambda r: {"model": r["model"], "id": r["id"], "judge_model": args.judge_model}
        return [{**base(r), **res} if res else {**base(r), "error": "unparseable", "raw": raw[i][:500]}
                for i, (r, res) in enumerate(zip(rows, results))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generations-dir", default=str(ROOT / "outputs/evaluation/generations"))
    p.add_argument("--models", nargs="*", help="model names (file stems) to judge; default: all")
    p.add_argument("--out", default=str(ROOT / "outputs/evaluation/judgments.jsonl"))
    p.add_argument("--backend", default="local", choices=["local", "claude"])
    p.add_argument("--judge-model", default=None,
                   help=f"default: {LOCAL_JUDGE} (local) or {CLAUDE_JUDGE} (claude)")
    p.add_argument("--load-4bit", action="store_true", help="local: load the judge in 4-bit (needs bitsandbytes)")
    p.add_argument("--batch-size", type=int, default=8, help="local: prompts per generate() call")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                   help="claude: effort level")
    p.add_argument("--workers", type=int, default=6, help="claude: parallel requests")
    p.add_argument("--limit", type=int, default=None, help="judge at most N prompts per model")
    p.add_argument("--max-response-chars", type=int, default=6000)
    args = p.parse_args()
    if args.judge_model is None:
        args.judge_model = LOCAL_JUDGE if args.backend == "local" else CLAUDE_JUDGE

    rows = []
    for path in sorted(Path(args.generations_dir).glob("*.jsonl")):
        if args.models and path.stem not in args.models:
            continue
        rows.extend(list(read_jsonl(path))[: args.limit])
    out = Path(args.out)
    done = set()
    if out.exists():
        # one judge per results file: a different judge model starts from scratch (keep its scores apart)
        prior = [r for r in read_jsonl(out) if "error" not in r]
        others = {r.get("judge_model") for r in prior} - {args.judge_model}
        if others:
            raise SystemExit(f"{out} already holds judgments by {sorted(others)}; pass --out for a new file.")
        done = {(r["model"], r["id"]) for r in prior}
    todo = [r for r in rows if (r["model"], r["id"]) not in done]
    random.Random(SEED).shuffle(todo)  # interleave models so no model is graded in one burst
    print(f"{len(rows)} responses, {len(done)} already judged, {len(todo)} to judge with {args.judge_model}")
    if not todo:
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with out.open("a", encoding="utf-8") as handle:
        def write(result: dict) -> None:
            nonlocal errors
            errors += "error" in result
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()

        if args.backend == "local":
            judge = LocalJudge(args.judge_model, args.load_4bit)
            todo.sort(key=lambda r: len(r["prompt"]) + len(r["response"]))  # similar lengths per batch
            for start in range(0, len(todo), args.batch_size):
                for result in judge.judge(todo[start:start + args.batch_size], args):
                    write(result)
                print(f"  {min(start + args.batch_size, len(todo))}/{len(todo)} judged ({errors} errors)")
        else:
            import anthropic

            client = anthropic.Anthropic()
            with ThreadPoolExecutor(args.workers) as pool:
                futures = [pool.submit(judge_one_claude, client, row, args) for row in todo]
                for n, future in enumerate(as_completed(futures), 1):
                    write(future.result())
                    if n % 20 == 0 or n == len(todo):
                        print(f"  {n}/{len(todo)} judged ({errors} errors)")
    if errors:
        print(f"{errors} judgments failed; re-run the same command to retry them.")

if __name__ == "__main__":
    main()
