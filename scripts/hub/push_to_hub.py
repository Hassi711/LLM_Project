"""Upload a final checkpoint (merged weights, plus the LoRA adapter if any) to the Hugging Face Hub
with a generated model card.

    huggingface-cli login        # or set HF_TOKEN
    python scripts/hub/push_to_hub.py --model-dir outputs/sft/sft_from_cpt/final \
        --repo-id <user>/qwen2.5-0.5b-urdu-cpt-sft --stage cpt+sft --private
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STAGE_TEXT = {
    "cpt": "continual pre-training (CPT) on a mixed Urdu/English corpus. It is a **base (non-chat) model**.",
    "cpt+sft": "continual pre-training on a mixed Urdu/English corpus, then supervised fine-tuning (SFT) "
               "on bilingual Urdu/English instruction data with the Qwen (ChatML) chat template.",
    "sft": "supervised fine-tuning (SFT) on bilingual Urdu/English instruction data, starting directly "
           "from the base model (no CPT). This is the ablation baseline for research question 2.",
}

CARD = """---
language:
- ur
- en
base_model: Qwen/Qwen2.5-0.5B
library_name: transformers
pipeline_tag: text-generation
license: {license}
tags:
- urdu
- bilingual
- continual-pretraining
- qwen2
datasets:
- HuggingFaceFW/fineweb
- nassimjp/urdu-instruct
- Almanships/Urdu-Training-for-NLP
- databricks/databricks-dolly-15k
---

# {title}

University semester project: adapting **Qwen/Qwen2.5-0.5B** into a bilingual Urdu-English assistant.
This checkpoint was produced by {stage_text}

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}", dtype="auto")
msgs = [{{"role": "user", "content": "پاکستان کا سب سے بڑا شہر کون سا ہے؟"}}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=256, eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

**Ending a turn.** LoRA training kept the embeddings frozen, so the model rarely emits `<|im_end|>` itself. Without a stop rule
it keeps generating until `max_new_tokens`. Our evaluation and demo end the turn when the next-token distribution collapses
(top probability < 0.02); add this logits processor to `generate(..., logits_processor=LogitsProcessorList([EndOfTurn(end_id)]))`:

```python
import torch
from transformers import LogitsProcessor, LogitsProcessorList
class EndOfTurn(LogitsProcessor):
    def __init__(self, end_id, threshold=0.02):
        self.end_id, self.threshold = end_id, threshold
    def __call__(self, input_ids, scores):
        collapsed = torch.softmax(scores.float(), dim=-1).max(dim=-1).values < self.threshold
        if collapsed.any():
            scores[collapsed] = torch.finfo(scores.dtype).min
            scores[collapsed, self.end_id] = 0
        return scores
end_id = tok.convert_tokens_to_ids("<|im_end|>")
```

The LoRA adapter (apply it to the CPT checkpoint, not to the original base model) is in the `adapter/` folder.

## Training

{training}

## Evaluation

{evaluation}

## Data and attribution

* Urdu CPT text: cleaned Urdu corpus from Assignment 1 (Urdu Wikipedia, an Urdu news dataset and UFAL UrMonoCorp; see the project repository's `sources.csv`).
* English replay: `HuggingFaceFW/fineweb` (CC-MAIN-2024-10 sample), ODC-BY 1.0.
* SFT: `nassimjp/urdu-instruct` (CC BY-SA 4.0, Traversaal.AI; synthetic, GPT-4o generated), `Almanships/Urdu-Training-for-NLP` (Apache-2.0), `databricks/databricks-dolly-15k` (CC BY-SA 3.0, Databricks, Inc.).
* Base model: Qwen2.5-0.5B (Apache-2.0, Alibaba Cloud).

ShareAlike terms of the CC BY-SA data may apply to derivatives; check the licenses before redistribution.

## Limitations

A 0.5B model: expect factual errors, hallucinations, occasional code-switching and repetition.
The Urdu CPT corpus was normalised (Arabic yeh/kaf mapped to Urdu forms, ZWNJ removed, digits mapped to ASCII),
so generated Urdu follows those conventions. Not for production or factual use.
"""


def describe_training(model_dir: Path) -> str:
    cfg_path = model_dir.parent / "config_resolved.json"
    if not cfg_path.exists():
        return "See the project repository for configs."
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    keys = ["init_model", "model", "method", "total_tokens", "urdu_fraction", "seq_len", "max_len", "epochs", "lr",
            "per_device_batch", "grad_accum", "lora_r", "lora_alpha", "warmup_fraction", "seed"]
    lines = [f"| {k} | {cfg[k]} |" for k in keys if cfg.get(k) is not None]
    if "mixture" in cfg:
        mix = cfg["mixture"]
        lines.append(f"| Urdu / English tokens | {mix['urdu_tokens']:,} / {mix['english_tokens']:,} |")
    return "| setting | value |\n|---|---|\n" + "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--stage", choices=list(STAGE_TEXT), required=True)
    p.add_argument("--title", default=None)
    p.add_argument("--license", default="other",
                   help="HF license id; set after the team checks the data licenses (e.g. cc-by-sa-4.0)")
    p.add_argument("--eval-summary", default=str(ROOT / "outputs/evaluation/summary.md"))
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    from huggingface_hub import HfApi

    model_dir = Path(args.model_dir)
    if not (model_dir / "config.json").exists():
        sys.exit(f"{model_dir} does not look like a saved model")
    summary = Path(args.eval_summary)
    evaluation = summary.read_text(encoding="utf-8").replace("# Evaluation summary", "").strip() \
        if summary.exists() else "See the project report."
    card = CARD.format(license=args.license, title=args.title or args.repo_id.split("/")[-1],
                       stage_text=STAGE_TEXT[args.stage], repo_id=args.repo_id,
                       training=describe_training(model_dir), evaluation=evaluation)
    (model_dir / "README.md").write_text(card, encoding="utf-8")

    api = HfApi()
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo_id, folder_path=str(model_dir),
                      commit_message=f"Upload {args.stage} checkpoint")
    print(f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
