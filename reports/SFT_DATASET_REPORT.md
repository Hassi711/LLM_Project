# SFT Dataset Report

## Scope

This report covers the three genuinely downloaded instruction datasets below. No synthetic instruction-response examples were added.

## Sources

| Source | Original records | Retained records | License | URL |
|---|---:|---:|---|---|
| `nassimjp/urdu-instruct` | 52770 | 52767 | CC-BY-SA-4.0 | https://huggingface.co/datasets/nassimjp/urdu-instruct |
| `Almanships/Urdu-Training-for-NLP` | 578 | 553 | Apache-2.0 | https://huggingface.co/datasets/Almanships/Urdu-Training-for-NLP |
| `databricks/databricks-dolly-15k` | 15011 | 14962 | CC-BY-SA-3.0 | https://huggingface.co/datasets/databricks/databricks-dolly-15k |

## Totals

- Original records: 68359
- Retained records: 68282
- Removed records: 77
- Exact duplicates removed: 19
- Near duplicates removed: 58

## Splits

| Split | Records | File bytes |
|---|---:|---:|
| train | 60480 | 43759953 |
| validation | 3359 | 2465667 |
| test | 4443 | 3073185 |

## Language Distribution

| Label | Records |
|---|---:|
| bilingual | 19084 |
| en | 14964 |
| ur | 34234 |

## Instruction Coverage

- Translation records: 10263
- Code-switching or bilingual records: 19084
- Average instruction length: 150.24 characters
- Average response length: 145.41 characters

## Task Distribution

| Task type | Records |
|---|---:|
| brainstorming | 1765 |
| classification | 6950 |
| closed_qa | 1756 |
| creative_writing | 708 |
| ethics | 9158 |
| formal_informal_conversion | 75 |
| general_qa | 2187 |
| generation | 6051 |
| grammar_correction | 79 |
| information_extraction | 1491 |
| open_qa | 3734 |
| question_answering | 8422 |
| reasoning | 9760 |
| sentiment | 4499 |
| summarization | 1292 |
| text_completion | 92 |
| translation | 10263 |

## Leakage and Qwen Tokenization

- Exact train-validation-test leakage: {'train': 0, 'validation': 0, 'test': 0}
- Qwen preprocessing: `Qwen/Qwen2.5-0.5B`
- The official cached Qwen chat template is used.
- Assistant-only loss masks and padding masks are implemented and unit tested.

