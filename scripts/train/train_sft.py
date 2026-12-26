"""Supervised fine-tuning (assistant-only loss, Qwen chat template).

Same recipe for both arms of research question 2:

    # CPT -> SFT
    python scripts/train/train_sft.py --config configs/sft/sft_full_bf16.yaml \
        --init-model outputs/cpt/cpt_ur75/final --run-name sft_from_cpt
    # SFT only (base model)
    python scripts/train/train_sft.py --config configs/sft/sft_full_bf16.yaml \
        --init-model Qwen/Qwen2.5-0.5B --run-name sft_from_base

Re-running resumes from the last checkpoint. Outputs <run>/final (merged bf16 model).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ulm.common import BASE_MODEL, SEED, load_yaml, set_seed, write_json  # noqa: E402
from ulm.sft_data import SFTCollator, encode_records  # noqa: E402
from ulm.train_utils import (  # noqa: E402
    count_parameters, export_final, last_checkpoint, load_model_for_training,
    make_training_args, save_run_info,
)

DEFAULTS = dict(
    init_model=BASE_MODEL, tokenizer=BASE_MODEL, method="full", max_len=1024, epochs=2.0, lr=2e-5,
    per_device_batch=8, grad_accum=8, warmup_fraction=0.03, weight_decay=0.0, eval_steps=200,
    save_steps=200, logging_steps=20, eval_per_language=400, lora_r=64, lora_alpha=128,
    gradient_checkpointing=True, max_steps=-1, checkpoint_dir=None, keep_checkpoints=False, force=False, train_limit=None, seed=SEED, report_to="none",
    train_file=str(ROOT / "data/processed/sft/train.jsonl"),
    validation_file=str(ROOT / "data/processed/sft/validation.jsonl"),
    output_root=str(ROOT / "outputs/sft"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--run-name", required=True)
    p.add_argument("--init-model", help="base model id or path to a CPT 'final' directory")
    p.add_argument("--tokenizer", help="tokenizer (always the original Qwen tokenizer)")
    p.add_argument("--method", choices=["full", "lora"])
    p.add_argument("--max-len", type=int)
    p.add_argument("--epochs", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--per-device-batch", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--warmup-fraction", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--eval-steps", type=int)
    p.add_argument("--save-steps", type=int)
    p.add_argument("--logging-steps", type=int)
    p.add_argument("--eval-per-language", type=int)
    p.add_argument("--lora-r", type=int)
    p.add_argument("--lora-alpha", type=int)
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false", default=None)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--train-limit", type=int, help="use only N training records (smoke tests)")
    p.add_argument("--seed", type=int)
    p.add_argument("--report-to")
    p.add_argument("--train-file")
    p.add_argument("--validation-file")
    p.add_argument("--output-root")
    p.add_argument("--checkpoint-dir", help="where Trainer checkpoints go (default: <run>/checkpoints)")
    p.add_argument("--force", action="store_true", default=None, help="retrain even if <run>/final exists")
    p.add_argument("--keep-checkpoints", action="store_true", default=None,
                   help="keep intermediate checkpoints after the final export (default: delete them)")
    args = p.parse_args()
    merged = dict(DEFAULTS)
    if args.config:
        merged.update({k.replace("-", "_"): v for k, v in load_yaml(args.config).items()})
    merged.update({k: v for k, v in vars(args).items() if v is not None and k != "config"})
    merged["config"] = args.config
    return argparse.Namespace(**merged)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    import math

    from datasets import Dataset
    from transformers import AutoTokenizer, Trainer

    run_dir = Path(args.output_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir / "checkpoints"
    if (run_dir / "final" / "config.json").exists() and not args.force:
        print(f"[done] {run_dir / 'final'} already exists; pass --force to retrain.")
        return
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.chat_template is None:
        raise RuntimeError("tokenizer has no chat template")

    train, train_stats = encode_records(tokenizer, args.train_file, int(args.max_len), limit=args.train_limit,
                                        seed=args.seed)
    print("train:", train_stats)
    eval_sets, eval_stats = {}, {}
    for lang in ("ur", "en", "bilingual"):
        records, stats = encode_records(tokenizer, args.validation_file, int(args.max_len),
                                        limit=int(args.eval_per_language), languages={lang}, seed=args.seed)
        if records:
            eval_sets[lang] = Dataset.from_list(records)
            eval_stats[lang] = stats
    print("validation:", eval_stats)

    model = load_model_for_training(args.init_model, args.method, args.lora_r, args.lora_alpha,
                                    gradient_checkpointing=args.gradient_checkpointing)
    params = count_parameters(model)
    seqs_per_step = int(args.per_device_batch) * int(args.grad_accum)
    planned_steps = (int(args.max_steps) if int(args.max_steps) > 0
                     else math.ceil(len(train) / seqs_per_step) * math.ceil(float(args.epochs)))
    training_args = make_training_args(
        ckpt_dir, lr=float(args.lr), per_device_batch=int(args.per_device_batch),
        grad_accum=int(args.grad_accum), num_train_epochs=float(args.epochs), max_steps=int(args.max_steps),
        warmup_steps=max(1, int(planned_steps * float(args.warmup_fraction))), eval_steps=int(args.eval_steps),
        save_steps=int(args.save_steps), logging_steps=int(args.logging_steps),
        weight_decay=float(args.weight_decay), gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed, group_by_length=True, report_to=args.report_to, run_name=args.run_name,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    trainer = Trainer(model=model, args=training_args, train_dataset=Dataset.from_list(train),
                      eval_dataset=eval_sets, data_collator=SFTCollator(pad_id))

    resume = last_checkpoint(ckpt_dir)
    if resume:
        print(f"Resuming from {resume}")
    else:
        trainer.evaluate()  # step-0 point for the validation curves
    write_json(run_dir / "config_resolved.json", {**vars(args), "train_stats": train_stats,
                                                   "eval_stats": eval_stats, "parameters": params,
                                                   "planned_steps": planned_steps})
    trainer.train(resume_from_checkpoint=resume)
    trainer.evaluate()
    save_run_info(run_dir, trainer, {"run_name": args.run_name, "args": vars(args), "train_stats": train_stats,
                                     "eval_stats": eval_stats, "parameters": params})
    export_final(trainer.model, tokenizer, run_dir / "final", args.method)
    print(f"Saved final model to {run_dir / 'final'}")
    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)  # checkpoints hold optimizer state (GBs)


if __name__ == "__main__":
    main()
