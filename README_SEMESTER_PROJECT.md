# Semester Project: Bilingual Urdu-English Compact Language Model

This project extends the existing Assignment 1 project without replacing or retraining its custom Urdu BPE tokenizer.

## Preserved Assignment 1 assets

Reused from Assignment 1:

- `data/processed/train.txt`
- `data/processed/val.txt`
- `data/processed/test.txt`
- `data/processed/cleaning_report.json`
- `data/processed/DATA_CARD.md`
- `normalize.py`
- `prepare_corpus.py`
- `bpe.py`
- `train_tokenizer.py`
- `tokenizer.json`
- `data/raw/urwiki_api.jsonl`
- `data/raw/urwiki_collection_manifest.json`
- `data/raw/urdu-news-dataset-1M.csv`
- `data/raw/ufal-urmonocorp.txt.gz`

The custom tokenizer files `train.bin` and `val.bin`, plus the custom `tokenizer.json`, are not used for Qwen CPT or SFT preparation. Qwen's original pretrained tokenizer (`Qwen/Qwen2.5-0.5B`) is used for all mixed-dataset token counts and chat-template preparation.

## Dataset status

The three cleaned Urdu splits are present. English replay data is not assumed to exist and must be acquired explicitly. No SFT records are invented; the SFT JSONL files are intentionally empty until a real licensed dataset or approved team-created data is supplied.

Current prepared status:

- Urdu CPT: ready as separate train, validation, and test JSONL files.
- English replay: acquired and cleaned locally under `data/raw/english/`.
- Mixed CPT: `data/processed/cpt/train.jsonl` is ready with a 75% Urdu / 25% English target measured by Qwen tokens.
- SFT: structure is ready, but all three JSONL files remain empty until real instruction-response data is provided.

## English replay acquisition

The acquisition script uses HuggingFaceFW/fineweb as a configurable default. The license and revision must be verified for the selected dataset/configuration before use.

Create or refresh the no-download provenance manifest:

```powershell
python scripts/cpt/acquire_english_replay.py
```

After verifying access and terms, download and clean a sample:

```powershell
python scripts/cpt/acquire_english_replay.py --download --dataset HuggingFaceFW/fineweb --config CC-MAIN-2024-10 --max-documents 100000 --validation-fraction 0.01 --seed 4172026
```

Use `--revision` to pin an exact revision when available. The script writes exact-deduplicated English `train.txt` and `val.txt` and records source/license/revision/download details in `data/raw/english/source_manifest.json`.

## Urdu CPT preparation

This does not rerun Assignment 1 cleaning:

```powershell
python scripts/cpt/prepare_urdu_cpt.py --seed 4172026
```

It creates separate validation/test JSONL representations and leaves all existing `.txt` splits unchanged.

## Mixed CPT dataset

The default 75/25 mixture uses Qwen token counts, not file sizes or words. The 70/30 and 80/20 alternatives are supported:

```powershell
python scripts/cpt/create_mixed_cpt.py --urdu-proportion 0.75 --english-proportion 0.25 --seed 4172026
python scripts/cpt/create_mixed_cpt.py --urdu-proportion 0.70 --english-proportion 0.30 --seed 4172026
python scripts/cpt/create_mixed_cpt.py --urdu-proportion 0.80 --english-proportion 0.20 --seed 4172026
```

The script requires downloaded English replay data and preserves `<|endoftext|>` document boundaries. Test data is not used. Urdu and English validation are written separately.

## SFT preparation

No arbitrary paragraphs are converted into fake instructions. Supply a real bilingual JSONL with one record per conversation:

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}],"language":"ur","source":"approved_dataset_or_team_source"}
```

Split a real source file:

```powershell
python scripts/sft/prepare_sft.py --input data/raw/sft/your_real_sft.jsonl --seed 4172026
```

Validate it:

```powershell
python scripts/sft/validate_sft.py
```

Do not use the chat template manually when it differs from `AutoTokenizer.apply_chat_template`; configuration declares Qwen's official template but the actual runtime should load it from the model tokenizer.

## Dataset validation

```powershell
python scripts/evaluation/validate_datasets.py --model Qwen/Qwen2.5-0.5B
```

This validates UTF-8 corpus files, JSONL structure, SFT message roles, exact leakage, Qwen token counts, source metadata and writes `reports/dataset_summary.json`.

## Configurations

- CPT defaults: `configs/cpt/cpt.yaml`
- CPT alternatives: `configs/cpt/cpt_70_30.yaml`, `configs/cpt/cpt_80_20.yaml`
- SFT: `configs/sft/sft.yaml`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No model training should be started until the team verifies the data, license, compute capacity, checkpoint, and validation results.
