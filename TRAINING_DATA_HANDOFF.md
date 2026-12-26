# SFT Training Data Handoff

## Purpose

This document describes the verified bilingual Urdu-English SFT dataset prepared for the
`Qwen/Qwen2.5-0.5B` instruction-tuning stage. It is intended for the person and/or agent
responsible for implementing or running SFT training.

This handoff contains data-preparation facts only. CPT data, model training, model checkpoints,
and model evaluation are outside this document.

## Project Root

```text
C:\Users\HP\Desktop\Project\LLM+assignment_1
```

## Training Model

- Base model: `Qwen/Qwen2.5-0.5B`
- Tokenizer: original `Qwen/Qwen2.5-0.5B` tokenizer
- Chat template: official template from the cached Qwen tokenizer
- Do not use the Assignment 1 custom `tokenizer.json`
- Do not use `data/processed/train.bin` or `data/processed/val.bin`
- Do not use the custom Assignment 1 BPE tokenizer for SFT

The original Qwen tokenizer configuration is available from the Hugging Face cache:

```text
C:\Users\HP\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B
```

## Source Datasets

All three source datasets were genuinely downloaded and preserved locally. No synthetic
instruction-response records were created.

| Source | Original records | Retained records | Available source split(s) | License | Revision |
|---|---:|---:|---|---|---|
| `nassimjp/urdu-instruct` | 52,770 | 52,767 | train: 51,686; test: 1,084 | CC BY-SA 4.0 | `65cc74084eb7fa4ef6f85ac10058e336672f7b60` |
| `Almanships/Urdu-Training-for-NLP` | 578 | 553 | train: 578 | Apache-2.0 | `1768be8454719df483977d17610519e4869b2e72` |
| `databricks/databricks-dolly-15k` | 15,011 | 14,962 | train: 15,011 | CC BY-SA 3.0 | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` |

Source URLs:

- https://huggingface.co/datasets/nassimjp/urdu-instruct
- https://huggingface.co/datasets/Almanships/Urdu-Training-for-NLP
- https://huggingface.co/datasets/databricks/databricks-dolly-15k

## Preserved Raw Records

Original downloaded records are preserved as JSONL:

```text
data/raw/sft/nassimjp--urdu-instruct/train.jsonl
data/raw/sft/nassimjp--urdu-instruct/test.jsonl
data/raw/sft/nassimjp--urdu-instruct/source_manifest.json
data/raw/sft/Almanships--Urdu-Training-for-NLP/train.jsonl
data/raw/sft/Almanships--Urdu-Training-for-NLP/source_manifest.json
data/raw/sft/databricks--databricks-dolly-15k/train.jsonl
data/raw/sft/databricks--databricks-dolly-15k/source_manifest.json
```

Each preserved record is augmented with:

- `__source_id`
- `__source_revision`

The original source fields remain unchanged in those raw files.

## Cleaning and Removal Rules

For every source:

1. Unicode text was normalized with NFC.
2. Leading/trailing whitespace was removed.
3. Excess repeated whitespace and repeated newline formatting were normalized.
4. Records with empty or non-string instructions/prompts were excluded.
5. Records with empty or non-string responses/answers were excluded.
6. Malformed `messages` arrays were excluded.
7. Exact duplicate conversations were removed.
8. Near-duplicates were detected using normalized conversation text and 64-bit SimHash
   with a Hamming-distance threshold of 4.
9. Dolly context was placed into the user prompt as:
   `Reference context:` followed by `Instruction:`.
10. No answers or instructions were rewritten.

Removed totals:

- Total removed: 77
- Exact duplicates: 19
- Near duplicates: 58

This count includes only records that failed usable-record validation or deduplication
checks. It does not include source records that were retained and later assigned to a split.

## Standardized Record Schema

Every final standardized record has this shape:

```json
{
  "messages": [
    {"role": "user", "content": "Question"},
    {"role": "assistant", "content": "Answer"}
  ],
  "language": "ur",
  "prompt_language": "ur",
  "response_language": "ur",
  "task_type": "question_answering",
  "source": "dataset_name",
  "source_id": "original_id",
  "source_revision": "dataset_revision",
  "license": "verified_license"
}
```

Language fields:

- `language`: `ur`, `en`, or `bilingual`
- `prompt_language`: `ur`, `en`, `mixed`, or `unknown`
- `response_language`: `ur`, `en`, `mixed`, or `unknown`

The `bilingual` label is used when the prompt or response contains both Urdu and Latin text,
or when the prompt and response are in opposite or mixed languages.

Task types include question answering, reasoning, generation, ethics, translation,
classification, sentiment, summarization, grammar correction, text completion,
formal/informal conversion, and source-specific open or closed QA categories.

## Final Dataset Counts

### Totals

- Original records: 68,359
- Retained records: 68,282
- Removed records: 77

### Split Counts

| Split | Records | File size |
|---|---:|---:|
| Train | 60,480 | 43,759,953 bytes |
| Validation | 3,359 | 2,465,667 bytes |
| Test | 4,443 | 3,073,185 bytes |

Final standardized files:

- `data/processed/sft/train.jsonl`
- `data/processed/sft/validation.jsonl`
- `data/processed/sft/test.jsonl`

### Language Distribution

| Label | Records |
|---|---:|
| Urdu | 34,234 |
| English | 14,964 |
| Bilingual/code-switching | 19,084 |

Other language details:

- Prompt: Urdu 42,432; English 17,695; mixed 8,141; unknown 14
- Response: Urdu 35,893; English 23,430; mixed 8,862; unknown 97
- Translation records: 10,263

The actual distribution should be used for reporting. It should not be artificially balanced
by copying or fabricating records.

### Per-Source Retained Distribution

| Source | Retained records |
|---|---:|
| `nassimjp/urdu-instruct` | 52,767 |
| `databricks/databricks-dolly-15k` | 14,962 |
| `Almanships/Urdu-Training-for-NLP` | 553 |

## Text-Length Statistics

- Average instruction length: 150.24 characters
- Average response length: 145.41 characters

These are character counts over the final standardized prompt and answer fields.

## Qwen Token Statistics

Qwen chat preprocessing was completed using `Qwen/Qwen2.5-0.5B`'s original tokenizer.

| Split | Records | Total input tokens | Average input tokens |
|---|---:|---:|---:|
| Train | 60,480 | 8,297,049 | 137.19 |
| Validation | 3,359 | 466,195 | 138.79 |
| Test | 4,443 | 581,444 | 130.87 |

The preprocessed directory is:

```text
data/processed/sft/qwen_preprocessed/
```

It contains:

- `train.jsonl`
- `validation.jsonl`
- `test.jsonl`
- `chat_template_manifest.json`

Each preprocessed record contains:

- `input_ids`
- `attention_mask`
- `labels`
- `supervised_assistant_token_count`

The preprocessed JSONL is suitable for token/masking verification. The training agent may use
the standardized JSONL plus the chat preparation script to regenerate tensors. Do not train
directly on the Assignment 1 `train.bin` or `val.bin`.

## Splitting Policy

Fixed seed: `4172026`

Splitting rules:

1. Preserve `nassimjp/urdu-instruct` test records as the basis of the final test split.
2. Deduplicate exact and near-duplicates before split assignment.
3. Shuffle the remaining deduplicated records with seed `4172026`.
4. Allocate 90% to train, 5% to validation, and 5% to test.
5. Preserve official test provenance where it is available.
6. Prevent exact canonical conversation text across all three final splits.

Exact train-validation-test leakage was verified as zero for all three split pairs:

```text
train: 0 overlaps
validation: 0 overlaps
test: 0 overlaps
```

## Qwen Chat Template

The tokenizer configuration contains an official Qwen chat template using
`<|im_start|>` / `<|im_end|>` message boundaries.

The preprocessing implementation:

1. Loads `Qwen/Qwen2.5-0.5B`.
2. Calls `tokenizer.apply_chat_template(messages, tokenize=False, ...)`.
3. Tokenizes the rendered chat text with the original Qwen tokenizer.
4. Creates stable user and assistant spans from rendered prefix/assistant sequences.
5. Sets assistant answer tokens to their normal token IDs in `labels`.
6. Sets user/system/prompt tokens to `-100`.
7. Sets padding labels to `-100`.

The implementation is in:

```text
scripts/sft/prepare_chat_data.py
```

It uses only:

- the original Qwen tokenizer
- Qwen's cached chat template
- the standardized SFT JSONL splits

Assistant-end-of-turn handling is included as part of the rendered assistant sequence.
The masking unit tests are in:

```text
scripts/sft/test_chat_masking.py
```

Verified tests:

- Urdu assistant tokens contribute to loss
- English/user tokens are masked
- Padding labels are `-100`
- 3 masking tests pass

## Validation Commands

Run from the project root:

```powershell
python scripts/sft/validate_sft.py

python scripts/sft/prepare_chat_data.py --model Qwen/Qwen2.5-0.5B

python -m unittest scripts/sft/test_chat_masking.py -v

python scripts/sft/generate_sft_reports.py
```

The final split preparation command is:

```powershell
python scripts/sft/prepare_sft_datasets.py --seed 4172026
```

The source acquisition command is:

```powershell
python scripts/sft/acquire_sft_datasets.py
```

Do not rerun acquisition unless intentionally refreshing source revisions.

## Main Data Reports

- `reports/SFT_DATASET_REPORT.md`
- `reports/SFT_DATASET_LICENSES.md`
- `data/processed/sft/dataset_summary.json`
- `data/processed/sft/dataset_manifest.json`

## License and Attribution Obligations

### nassimjp/urdu-instruct

- License: CC BY-SA 4.0
- Attribution: retain the Traversaal.AI / Urdu-Instruct source and dataset authors.
- Preserve ShareAlike obligations for redistributed derivative datasets and model artifacts
  according to the license.
- Source is synthetic and states that it was generated using GPT-4o/self-instruction methods.

### Almanships/Urdu-Training-for-NLP

- License: Apache-2.0
- Preserve the dataset attribution and Apache-2.0 notice.
- Source card states 578 manually curated examples written or verified by a native speaker.

### databricks/databricks-dolly-15k

- License: CC BY-SA 3.0
- Copyright: Databricks, Inc.
- Attribute Databricks and preserve ShareAlike obligations.
- Where applicable, retain attribution to Wikipedia for reference/context portions.
- Dataset contributors were instructed not to formulate responses with generative AI.

The license report is:

```text
reports/SFT_DATASET_LICENSES.md
```

Do not omit source attribution from model cards or derivative dataset documentation.

## Training Agent Instructions

A training agent should:

1. Use `data/processed/sft/train.jsonl` for training.
2. Use `data/processed/sft/validation.jsonl` for validation.
3. Keep `data/processed/sft/test.jsonl` out of training and validation.
4. Load `Qwen/Qwen2.5-0.5B` and its original tokenizer.
5. Apply the official Qwen chat template.
6. Mask every user/system token with `-100`.
7. Mask padding with `-100`.
8. Compute loss only on assistant content/end-of-turn sequence.
9. Preserve `source`, `license`, and revision metadata in dataset/manifold logs.
10. Use seed `4172026` for reproducible shuffling.
11. Report per-language and per-source metrics in addition to overall metrics.

Do not:

- add synthetic instruction-response pairs
- rewrite source answers
- merge test records into training
- use the custom Urdu BPE tokenizer
- use `train.bin` or `val.bin`
- remove source/license metadata
- claim the licenses permit redistribution if the CC BY-SA or Apache terms have not been checked

## Completion Status

SFT DATA PREPARATION: **COMPLETE**

Verified components:

- Real source datasets downloaded
- Source licenses and revisions recorded
- Original records preserved
- Empty/malformed records removed
- Exact and near duplicates removed
- Standardized conversation schema created
- Reproducible train/validation/test splits created
- No exact split leakage detected
- Real Urdu, English, and bilingual records available
- Qwen tokenizer and chat template applied
- Assistant-only loss masking implemented and tested

Not part of this data preparation stage:

- CPT/SFT model training
- CPT checkpoint creation
- SFT checkpoint creation
- Model-level Urdu-English evaluation
