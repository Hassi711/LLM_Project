"""Download and preserve verified Hugging Face SFT sources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi


DEFAULT_SOURCES = (
    "nassimjp/urdu-instruct",
    "Almanships/Urdu-Training-for-NLP",
    "databricks/databricks-dolly-15k",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source", action="append", dest="sources")
    args = parser.parse_args()

    root = args.project_root.resolve()
    destination = root / "data" / "raw" / "sft"
    destination.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    manifests = {}
    for name in args.sources or DEFAULT_SOURCES:
        info = api.dataset_info(name)
        revision = info.sha or "main"
        dataset = load_dataset(name)
        source_dir = destination / name.replace("/", "--")
        source_dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        files = []
        for split, rows in dataset.items():
            split_name = str(split)
            counts[split_name] = len(rows)
            output = source_dir / f"{split_name}.jsonl"
            with output.open("w", encoding="utf-8", newline="\n") as handle:
                for index, row in enumerate(rows):
                    record = dict(row)
                    record["__source_id"] = f"{split_name}-{index}"
                    record["__source_revision"] = revision
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            files.append(str(output))
        manifest = {
            "source": name,
            "revision": revision,
            "splits": counts,
            "files": files,
        }
        (source_dir / "source_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifests[name] = manifest

    print(json.dumps(manifests, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
