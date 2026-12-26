"""Pack the project for Google Colab: ``colab_bundle/code.zip`` (small, re-upload whenever the code
changes) and ``colab_bundle/data.zip`` (large, upload once). Put both in ``MyDrive/urdu_llm/``.

    python scripts/colab/make_bundle.py            # both
    python scripts/colab/make_bundle.py --code-only
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE_DIRS = ["src", "scripts", "configs", "demo", "notebooks"]
CODE_FILES = ["requirements.txt", "requirements-train.txt", "README.md", "docs/project_brief.md"]
DATA_FILES = [
    "data/processed/cpt/urdu_train.jsonl",
    "data/processed/cpt/urdu_validation.jsonl",
    "data/processed/cpt/urdu_test.jsonl",
    "data/processed/cpt/english_validation.jsonl",
    "data/processed/cpt/mixture_summary.json",
    "data/processed/cpt/urdu_cpt_source_summary.json",
    "data/raw/english/train.txt",
    "data/raw/english/source_manifest.json",
    "data/processed/sft/train.jsonl",
    "data/processed/sft/validation.jsonl",
    "data/processed/sft/test.jsonl",
    "data/processed/sft/dataset_summary.json",
    "data/processed/evaluation/eval_prompts.jsonl",
]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def write_zip(path: Path, files: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            zf.write(f, f.relative_to(ROOT).as_posix())
    print(f"{path}  {path.stat().st_size / 2**20:,.1f} MiB  ({len(files)} files)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(ROOT / "colab_bundle"))
    p.add_argument("--code-only", action="store_true")
    args = p.parse_args()
    out = Path(args.out_dir)

    code = [ROOT / f for f in CODE_FILES if (ROOT / f).exists()]
    for d in CODE_DIRS:
        code += [f for f in (ROOT / d).rglob("*")
                 if f.is_file() and not SKIP_PARTS & set(f.parts) and f.suffix != ".pyc"]
    write_zip(out / "code.zip", code)

    if not args.code_only:
        missing = [f for f in DATA_FILES if not (ROOT / f).exists()]
        if missing:
            raise SystemExit(f"missing data files: {missing}")
        write_zip(out / "data.zip", [ROOT / f for f in DATA_FILES])


if __name__ == "__main__":
    main()
