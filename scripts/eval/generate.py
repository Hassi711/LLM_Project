"""Generate responses to the evaluation prompts with one or more models.

    python scripts/eval/generate.py \
        --model base=Qwen/Qwen2.5-0.5B \
        --model instruct=Qwen/Qwen2.5-0.5B-Instruct \
        --model sft_only=outputs/sft/sft_from_base/final \
        --model cpt_sft=outputs/sft/sft_from_cpt/final

Every model gets the same Qwen chat-template prompt (default system prompt) and greedy
decoding with a mild repetition penalty, so differences come from the weights only.
A turn also ends when the next-token distribution collapses (top probability < 0.02); the
LoRA-SFT models cannot emit <|im_end|> themselves (see ulm.common.end_of_turn_processor).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ulm.common import END_CONFIDENCE, end_of_turn_processor, pick_dtype, read_jsonl, stop_token_ids, write_jsonl  # noqa: E402


def load(model_path: str, tokenizer_path: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=pick_dtype(), attn_implementation="sdpa")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return model, tokenizer


def generate_all(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int,
                 repetition_penalty: float, end_confidence: float = END_CONFIDENCE) -> list[dict]:
    import torch
    from transformers import LogitsProcessorList

    stops = stop_token_ids(tokenizer)
    processors = LogitsProcessorList([end_of_turn_processor(stops[0], end_confidence)] if end_confidence > 0 else [])
    rendered = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True) for p in prompts]
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))  # less padding
    outputs: dict[int, dict] = {}
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([rendered[i] for i in idx], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        with torch.no_grad():
            generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                       repetition_penalty=repetition_penalty, eos_token_id=stops,
                                       pad_token_id=tokenizer.pad_token_id, logits_processor=processors)
        new_tokens = generated[:, batch["input_ids"].shape[1]:]
        for row, i in zip(new_tokens.tolist(), idx):
            hit_stop = any(t in stops for t in row)
            if hit_stop:
                row = row[:min(row.index(t) for t in stops if t in row)]
            outputs[i] = {"response": tokenizer.decode(row, skip_special_tokens=True).strip(),
                          "new_tokens": len(row), "hit_max_tokens": not hit_stop}
        print(f"  {min(start + batch_size, len(order))}/{len(order)}")
    return [outputs[i] for i in range(len(prompts))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, help="name=path_or_hub_id (repeatable)")
    p.add_argument("--tokenizer", default=None, help="override tokenizer (default: the model's own)")
    p.add_argument("--prompts", default=str(ROOT / "data/processed/evaluation/eval_prompts.jsonl"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs/evaluation/generations"))
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--end-confidence", type=float, default=END_CONFIDENCE,
                   help="end the turn when the top-token probability falls below this (0 = off)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    prompts = list(read_jsonl(args.prompts))[: args.limit]
    for spec in args.model:
        name, path = spec.split("=", 1)
        out_path = Path(args.out_dir) / f"{name}.jsonl"
        if args.skip_existing and out_path.exists():
            print(f"[skip] {out_path}")
            continue
        print(f"== {name}: {path}")
        t0 = time.time()
        model, tokenizer = load(path, args.tokenizer)
        results = generate_all(model, tokenizer, [r["prompt"] for r in prompts], args.max_new_tokens,
                               args.batch_size, args.repetition_penalty, args.end_confidence)
        rows = [{**r, "model": name, "model_path": path, "end_confidence": args.end_confidence, **res}
                for r, res in zip(prompts, results)]
        write_jsonl(out_path, rows)
        print(f"   wrote {out_path} in {time.time() - t0:.0f}s")
        del model
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
