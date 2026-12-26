"""Generate human-readable SFT data and license reports."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "sft"


def main() -> None:
    summary = json.loads((DATA / "dataset_summary.json").read_text(encoding="utf-8"))

    source_lines = []
    for source, details in summary["sources"].items():
        source_lines.append(
            f"| `{source}` | {details['original']} | {summary['source_retained_records'].get(source, 0)} | "
            f"{details['license']} | {details['url']} |"
        )

    report = [
        "# SFT Dataset Report",
        "",
        "## Scope",
        "",
        "This report covers the three genuinely downloaded instruction datasets below. No synthetic instruction-response examples were added.",
        "",
        "## Sources",
        "",
        "| Source | Original records | Retained records | License | URL |",
        "|---|---:|---:|---|---|",
        *source_lines,
        "",
        "## Totals",
        "",
        f"- Original records: {summary['totals']['original_records']}",
        f"- Retained records: {summary['totals']['retained_records']}",
        f"- Removed records: {summary['totals']['removed_records']}",
        f"- Exact duplicates removed: {summary['totals']['removal_reasons'].get('exact_duplicate', 0)}",
        f"- Near duplicates removed: {summary['totals']['removal_reasons'].get('near_duplicate', 0)}",
        "",
        "## Splits",
        "",
        "| Split | Records | File bytes |",
        "|---|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        report.append(f"| {split} | {summary['splits'][split]} | {summary['file_sizes_bytes'].get(split, 0)} |")

    report.extend([
        "",
        "## Language Distribution",
        "",
        "| Label | Records |",
        "|---|---:|",
    ])
    for label, count in sorted(summary["language_distribution"].items()):
        report.append(f"| {label} | {count} |")

    report.extend([
        "",
        "## Instruction Coverage",
        "",
        f"- Translation records: {summary['translation_records']}",
        f"- Code-switching or bilingual records: {summary['code_switching_or_bilingual_records']}",
        f"- Average instruction length: {summary['average_instruction_length_chars']:.2f} characters",
        f"- Average response length: {summary['average_response_length_chars']:.2f} characters",
        "",
        "## Task Distribution",
        "",
        "| Task type | Records |",
        "|---|---:|",
    ])
    for task, count in sorted(summary["task_type_distribution"].items()):
        report.append(f"| {task} | {count} |")

    report.extend([
        "",
        "## Leakage and Qwen Tokenization",
        "",
        f"- Exact train-validation-test leakage: {summary['exact_split_leakage']}",
        "- Qwen preprocessing: `Qwen/Qwen2.5-0.5B`",
        "- The official cached Qwen chat template is used.",
        "- Assistant-only loss masks and padding masks are implemented and unit tested.",
        "",
    ])
    (ROOT / "reports" / "SFT_DATASET_REPORT.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    licenses = [
        "# SFT Dataset Licenses",
        "",
        "| Source | License | Revision | URL | Attribution |",
        "|---|---|---|---|---|",
        "| `nassimjp/urdu-instruct` | CC BY-SA 4.0 | 65cc74084eb7fa4ef6f85ac10058e336672f7b60 | https://huggingface.co/datasets/nassimjp/urdu-instruct | Attribute the Traversaal.AI / Urdu-Instruct source and dataset authors; preserve ShareAlike obligations. |",
        "| `Almanships/Urdu-Training-for-NLP` | Apache-2.0 | 1768be8454719df483977d17610519e4869b2e72 | https://huggingface.co/datasets/Almanships/Urdu-Training-for-NLP | Preserve the dataset attribution and Apache 2.0 notice. |",
        "| `databricks/databricks-dolly-15k` | CC BY-SA 3.0 | bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a | https://huggingface.co/datasets/databricks/databricks-dolly-15k | Attribute Databricks, Inc. and Wikipedia for applicable closed-QA/context portions; preserve ShareAlike obligations. |",
        "",
        "## Redistribution Note",
        "",
        "Original downloaded JSONL source records are retained under `data/raw/sft/`. Redistribution, derivative releases, and model publication must follow each source license and retain the attribution terms above.",
        "",
    ]
    (ROOT / "reports" / "SFT_DATASET_LICENSES.md").write_text(
        "\n".join(licenses) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
