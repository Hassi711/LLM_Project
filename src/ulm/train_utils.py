"""Model loading, LoRA wrapping, Trainer arguments, and final-checkpoint export."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from .common import write_json

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def precision_flags() -> dict:
    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    if torch.cuda.is_bf16_supported():
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": True}


def load_model_for_training(model_path: str, method: str, lora_r: int = 64, lora_alpha: int = 128,
                            lora_dropout: float = 0.05, gradient_checkpointing: bool = True):
    """Full fine-tuning loads fp32 master weights (mixed precision via autocast).
    LoRA loads the frozen base in half precision and trains fp32 adapters."""
    from transformers import AutoModelForCausalLM

    flags = precision_flags()
    if method == "full":
        dtype = torch.float32
    elif method == "lora":
        dtype = torch.bfloat16 if flags["bf16"] else (torch.float16 if flags["fp16"] else torch.float32)
    else:
        raise ValueError(f"unknown method {method!r}; use 'full' or 'lora'")

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False

    if method == "lora":
        from peft import LoraConfig, get_peft_model

        if gradient_checkpointing:
            model.enable_input_require_grads()
        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=LORA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
    return model


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": 100.0 * trainable / max(1, total)}


def make_training_args(output_dir: Path, *, lr: float, per_device_batch: int, grad_accum: int,
                       num_train_epochs: float = 1.0, max_steps: int = -1, warmup_steps: int = 0,
                       eval_steps: int = 100, save_steps: int = 100, logging_steps: int = 10,
                       weight_decay: float = 0.01, gradient_checkpointing: bool = True,
                       seed: int = 4172026, group_by_length: bool = False,
                       report_to: str = "none", eval_batch_size: int | None = None,
                       lr_scheduler_type: str = "cosine", run_name: str | None = None):
    from transformers import TrainingArguments

    kwargs = dict(
        output_dir=str(output_dir),
        run_name=run_name,
        learning_rate=lr,
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=eval_batch_size or per_device_batch,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        lr_scheduler_type=lr_scheduler_type,
        weight_decay=weight_decay,
        max_grad_norm=1.0,
        adam_beta2=0.95,
        logging_steps=logging_steps,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        prediction_loss_only=True,  # never accumulate [N, seq, 152k] eval logits in memory
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=1,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None,
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
        report_to=report_to,
        remove_unused_columns=False,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        **precision_flags(),
    )
    import inspect

    supported = inspect.signature(TrainingArguments.__init__).parameters
    if group_by_length:  # transformers 5 renamed group_by_length -> train_sampling_strategy
        if "train_sampling_strategy" in supported:
            kwargs["train_sampling_strategy"] = "group_by_length"
        else:
            kwargs["group_by_length"] = True
    dropped = [k for k in kwargs if k not in supported]
    if dropped:
        print(f"[make_training_args] ignoring unsupported TrainingArguments: {dropped}")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in supported})


def last_checkpoint(output_dir: Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint

    if not output_dir.is_dir():
        return None
    return get_last_checkpoint(str(output_dir))


def export_final(model, tokenizer, final_dir: Path, method: str) -> None:
    """Save a standalone (merged) bf16 checkpoint that loads with AutoModelForCausalLM."""
    final_dir.mkdir(parents=True, exist_ok=True)
    if method == "lora":
        model.save_pretrained(str(final_dir / "adapter"))  # keep the adapter too
        model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    model.save_pretrained(str(final_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(final_dir))


class ThroughputCallback:
    """Prints tokens/sec and an ETA every logging step (helps size Colab runs)."""

    def __init__(self, tokens_per_step: int):
        from transformers import TrainerCallback

        self.tokens_per_step = tokens_per_step
        self.start_time = None
        self.start_step = 0
        callback = self

        class _CB(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                callback.start_time = time.time()
                callback.start_step = state.global_step

            def on_log(self, args, state, control, logs=None, **kwargs):
                if callback.start_time is None or state.global_step <= callback.start_step:
                    return
                elapsed = time.time() - callback.start_time
                steps = state.global_step - callback.start_step
                tps = steps * callback.tokens_per_step / elapsed
                remaining = (state.max_steps - state.global_step) * elapsed / steps
                if logs is not None:
                    logs["tokens_per_sec"] = round(tps, 1)
                print(f"[throughput] step {state.global_step}/{state.max_steps} "
                      f"{tps:,.0f} tok/s, ETA {remaining / 60:.1f} min")

        self.callback = _CB()


def save_run_info(output_dir: Path, trainer, extra: dict) -> None:
    history = trainer.state.log_history
    write_json(output_dir / "log_history.json", history)
    info = dict(extra)
    info["global_step"] = trainer.state.global_step
    final_eval: dict = {}
    for entry in history:  # each eval set logs its own entry; keep the latest value of each loss
        for key, value in entry.items():
            if key.startswith("eval_") and key.endswith("_loss"):
                final_eval[key] = value
                final_eval[key.replace("_loss", "_step")] = entry.get("step")
    info["final_eval"] = final_eval
    for key, value in list(final_eval.items()):
        if key.endswith("_loss"):
            info[key.replace("_loss", "_ppl")] = math.exp(value) if value < 50 else float("inf")
    write_json(output_dir / "run_info.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, indent=2, default=str))
