"""Tokenize the Urdu and English CPT sources once into shuffled token pools + eval blocks.

Every ablation mixture is a prefix of these pools, so they only need building once
(cache them on Google Drive in Colab).

    python scripts/train/build_cpt_pools.py --urdu-max-tokens 60000000 --english-max-tokens 40000000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from ulm.common import BASE_MODEL, SEED, write_json  # noqa: E402
from ulm.cpt_data import build_pool, load_eval_blocks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--urdu-train", default=str(ROOT / "data/processed/cpt/urdu_train.jsonl"))
    p.add_argument("--english-train", default=str(ROOT / "data/raw/english/train.txt"))
    p.add_argument("--urdu-validation", default=str(ROOT / "data/processed/cpt/urdu_validation.jsonl"))
    p.add_argument("--english-validation", default=str(ROOT / "data/processed/cpt/english_validation.jsonl"))
    p.add_argument("--urdu-test", default=str(ROOT / "data/processed/cpt/urdu_test.jsonl"))
    p.add_argument("--urdu-max-tokens", type=int, default=None, help="cap on Urdu pool size (default: all)")
    p.add_argument("--english-max-tokens", type=int, default=None, help="cap on English pool size (default: all)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--out-dir", default=str(ROOT / "work/cpt_pools"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    summary = {"model": args.model, "seq_len": args.seq_len, "seed": args.seed}

    for name, source, cap in (("urdu_pool", args.urdu_train, args.urdu_max_tokens),
                              ("english_pool", args.english_train, args.english_max_tokens)):
        path = out / f"{name}.npy"
        if path.exists() and not args.force:
            print(f"[skip] {path} exists ({np.load(path, mmap_mode='r').size:,} tokens)")
            continue
        t0 = time.time()
        info = build_pool(tokenizer, source, path, cap, seed=args.seed)
        info["seconds"] = round(time.time() - t0, 1)
        summary[name] = info
        print(name, info)

    for name, source in (("urdu_validation", args.urdu_validation),
                         ("english_validation", args.english_validation),
                         ("urdu_test", args.urdu_test)):
        path = out / f"{name}_blocks_{args.seq_len}.npy"
        if path.exists() and not args.force:
            print(f"[skip] {path} exists")
            continue
        blocks = load_eval_blocks(tokenizer, source, args.seq_len)
        np.save(path, blocks)
        summary[name] = {"source": source, "blocks": int(len(blocks)), "tokens": int(blocks.size)}
        print(name, summary[name])

    write_json(out / f"pools_summary_{int(time.time())}.json", summary)


if __name__ == "__main__":
    main()
