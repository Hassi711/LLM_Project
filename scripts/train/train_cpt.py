"""Continual pre-training of Qwen2.5-0.5B on a token-budgeted Urdu/English mixture.

    python scripts/train/train_cpt.py --config configs/cpt/cpt_full_bf16.yaml \
        --urdu-fraction 0.75 --run-name cpt_ur75 --output-root outputs/cpt

Re-running the same command resumes from the last checkpoint in <output-root>/<run-name>.
Outputs: <run>/final (merged bf16 model + tokenizer), run_info.json, log_history.json.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ulm.common import BASE_MODEL, SEED, load_yaml, set_seed, write_json  # noqa: E402
from ulm.cpt_data import BlockDataset, build_mix  # noqa: E402
from ulm.train_utils import (  # noqa: E402
    ThroughputCallback, count_parameters, export_final, last_checkpoint,
    load_model_for_training, make_training_args, save_run_info,
)

DEFAULTS = dict(
    model=BASE_MODEL, method="full", total_tokens=50_000_000, urdu_fraction=0.75, seq_len=1024,
    lr=3e-5, per_device_batch=4, grad_accum=16, warmup_fraction=0.02, weight_decay=0.01,
    eval_steps=50, save_steps=100, logging_steps=10, eval_blocks=256, lora_r=64, lora_alpha=128,
    gradient_checkpointing=True, max_steps=-1, checkpoint_dir=None, keep_checkpoints=False, force=False, seed=SEED, report_to="none",
    pools_dir=str(ROOT / "work/cpt_pools"), output_root=str(ROOT / "outputs/cpt"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file with defaults (CLI flags override it)")
    p.add_argument("--run-name", required=True)
    p.add_argument("--model")
    p.add_argument("--method", choices=["full", "lora"])
    p.add_argument("--total-tokens", type=int)
    p.add_argument("--urdu-fraction", type=float)
    p.add_argument("--seq-len", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--per-device-batch", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--warmup-fraction", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--eval-steps", type=int)
    p.add_argument("--save-steps", type=int)
    p.add_argument("--logging-steps", type=int)
    p.add_argument("--eval-blocks", type=int, help="held-out blocks per language for in-training eval")
    p.add_argument("--lora-r", type=int)
    p.add_argument("--lora-alpha", type=int)
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false", default=None)
    p.add_argument("--max-steps", type=int, help="override the step count (smoke tests)")
    p.add_argument("--seed", type=int)
    p.add_argument("--report-to")
    p.add_argument("--pools-dir")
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
    from transformers import AutoTokenizer, Trainer, default_data_collator

    run_dir = Path(args.output_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir / "checkpoints"
    if (run_dir / "final" / "config.json").exists() and not args.force:
        print(f"[done] {run_dir / 'final'} already exists; pass --force to retrain.")
        return
    pools = Path(args.pools_dir)
    seq = int(args.seq_len)

    urdu_pool = np.load(pools / "urdu_pool.npy", mmap_mode="r")
    english_pool = np.load(pools / "english_pool.npy", mmap_mode="r")
    blocks, mix_info = build_mix(urdu_pool, english_pool, int(args.total_tokens), float(args.urdu_fraction),
                                 seq, seed=args.seed)
    print("mixture:", mix_info)

    def eval_set(name: str) -> BlockDataset:
        arr = np.load(pools / f"{name}_blocks_{seq}.npy")
        n = min(len(arr), int(args.eval_blocks))
        idx = np.sort(np.random.default_rng(args.seed).choice(len(arr), size=n, replace=False))
        return BlockDataset(arr[idx])

    eval_sets = {"urdu": eval_set("urdu_validation"), "english": eval_set("english_validation")}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model_for_training(args.model, args.method, args.lora_r, args.lora_alpha,
                                    gradient_checkpointing=args.gradient_checkpointing)
    params = count_parameters(model)
    print("parameters:", params)

    tokens_per_step = seq * int(args.per_device_batch) * int(args.grad_accum)
    planned_steps = int(args.max_steps) if int(args.max_steps) > 0 else max(1, len(blocks) * seq // tokens_per_step)
    warmup = max(1, int(planned_steps * float(args.warmup_fraction)))
    training_args = make_training_args(
        ckpt_dir, lr=float(args.lr), per_device_batch=int(args.per_device_batch),
        grad_accum=int(args.grad_accum), num_train_epochs=1.0, max_steps=int(args.max_steps),
        warmup_steps=warmup, eval_steps=int(args.eval_steps), save_steps=int(args.save_steps),
        logging_steps=int(args.logging_steps), weight_decay=float(args.weight_decay),
        gradient_checkpointing=args.gradient_checkpointing, seed=args.seed,
        report_to=args.report_to, eval_batch_size=int(args.per_device_batch) * 2, run_name=args.run_name,
    )
    throughput = ThroughputCallback(tokens_per_step)
    trainer = Trainer(model=model, args=training_args, train_dataset=BlockDataset(blocks),
                      eval_dataset=eval_sets, data_collator=default_data_collator,
                      callbacks=[throughput.callback])

    resume = last_checkpoint(ckpt_dir)
    if resume:
        print(f"Resuming from {resume}")
    else:
        print("Step-0 evaluation (base model before CPT):")
        trainer.evaluate()  # puts the step-0 point on the validation curves
    write_json(run_dir / "config_resolved.json", {**vars(args), "mixture": mix_info, "parameters": params,
                                                   "tokens_per_step": tokens_per_step, "planned_steps": planned_steps})
    trainer.train(resume_from_checkpoint=resume)
    trainer.evaluate()

    save_run_info(run_dir, trainer, {"run_name": args.run_name, "args": vars(args), "mixture": mix_info,
                                     "parameters": params, "tokens_per_step": tokens_per_step})
    export_final(trainer.model, tokenizer, run_dir / "final", args.method)
    print(f"Saved final model to {run_dir / 'final'}")
    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)  # checkpoints hold optimizer state (GBs)


if __name__ == "__main__":
    main()
