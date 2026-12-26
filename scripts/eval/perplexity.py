"""Token-level perplexity on held-out Urdu and English text.

All compared models share the original Qwen tokenizer, so perplexities are directly
comparable. Blocks are the non-overlapping 1024-token windows written by
``scripts/train/build_cpt_pools.py``:
* ``urdu_test``: Assignment 1 Urdu test split (never used for training or model selection)
* ``urdu_validation``: Urdu validation split (used for in-training curves)
* ``english_validation``: FineWeb English replay validation split (forgetting check)

    python scripts/eval/perplexity.py --model base=Qwen/Qwen2.5-0.5B --model cpt_ur75=outputs/cpt/cpt_ur75/final
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ulm.common import pick_dtype, write_json  # noqa: E402


def block_nll(model, blocks: np.ndarray, batch_size: int) -> tuple[float, int]:
    """Sum of next-token NLL and number of predicted tokens over all blocks."""
    import torch
    import torch.nn.functional as F

    total_nll, total_tokens = 0.0, 0
    for start in range(0, len(blocks), batch_size):
        ids = torch.from_numpy(blocks[start:start + batch_size].astype(np.int64)).to(model.device)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[:, :-1].float()
        targets = ids[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_tokens += targets.numel()
    return total_nll, total_tokens


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, help="name=path_or_hub_id (repeatable)")
    p.add_argument("--pools-dir", default=str(ROOT / "work/cpt_pools"))
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--sets", default="urdu_test,english_validation")
    p.add_argument("--max-blocks", type=int, default=None, help="cap blocks per set (default: all)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", default=str(ROOT / "outputs/evaluation/perplexity.json"))
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    sets = {}
    for name in args.sets.split(","):
        blocks = np.load(Path(args.pools_dir) / f"{name}_blocks_{args.seq_len}.npy")
        if args.max_blocks and len(blocks) > args.max_blocks:
            blocks = blocks[np.sort(np.random.default_rng(0).choice(len(blocks), args.max_blocks, replace=False))]
        sets[name] = blocks

    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=pick_dtype(), attn_implementation="sdpa")
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        entry = {"model_path": path}
        for set_name, blocks in sets.items():
            t0 = time.time()
            nll, n = block_nll(model, blocks, args.batch_size)
            entry[set_name] = {"ppl": math.exp(nll / n), "nll_per_token": nll / n, "tokens": n,
                               "blocks": int(len(blocks)), "seconds": round(time.time() - t0, 1)}
            print(f"{name:>16} {set_name:>20}: ppl {entry[set_name]['ppl']:.3f}")
        results[name] = entry
        write_json(out_path, results)  # save after every model (Colab can disconnect)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(json.dumps({k: {s: round(v[s]["ppl"], 3) for s in sets if s in v} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
