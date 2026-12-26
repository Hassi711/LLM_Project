# Semester Project: Bilingual Urdu-English Compact Language Model

Adapting `Qwen/Qwen2.5-0.5B` into a bilingual Urdu-English assistant with continual pre-training (CPT) and
supervised fine-tuning (SFT). The project brief is in [docs/project_brief.md](docs/project_brief.md).
This project extends Assignment 1 without replacing or retraining its custom Urdu BPE tokenizer.

## Repository layout

```text
README.md                this file
requirements.txt         data-preparation dependencies
requirements-train.txt   pinned training / evaluation / demo dependencies
assignment1/             Assignment 1 (Urdu corpus + BPE tokenizer): code, tokenizer.json, its report and README
configs/                 CPT and SFT hyperparameter profiles
data/                    raw/ and processed/ datasets (git-ignored except small manifests)
demo/                    Gradio chat demo
docs/                    project brief, SFT data hand-off notes
notebooks/               run_all.ipynb: the whole pipeline in one Colab notebook (generated)
outputs/                 checkpoints, metrics, generations (git-ignored weights)
reports/                 dataset reports, technical report draft, figures
scripts/                 cpt/ sft/ (data prep), train/, eval/, report/, hub/, colab/
src/ulm/                 shared Python library used by the scripts
work/                    caches such as tokenized CPT pools (git-ignored)
```

## Preserved Assignment 1 assets

Reused from Assignment 1:

- `data/processed/train.txt`
- `data/processed/val.txt`
- `data/processed/test.txt`
- `data/processed/cleaning_report.json`
- `data/processed/DATA_CARD.md`
- `assignment1/normalize.py`
- `assignment1/prepare_corpus.py`
- `assignment1/bpe.py`
- `assignment1/train_tokenizer.py`
- `assignment1/tokenizer.json`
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


## Training and evaluation pipeline (Stages 2-4)

The training code is plain scripts (`transformers` Trainer + `peft`). The Colab notebooks in `notebooks/`
only call these scripts, so every step is reproducible from the command line.

### Layout

```text
src/ulm/                    shared library: data packing, SFT masking/collation, model loading, export
scripts/train/              build_cpt_pools.py, train_cpt.py, train_sft.py
scripts/eval/               build_eval_prompts.py, generate.py, perplexity.py, judge.py, summarize_eval.py
scripts/report/             make_figures.py (loss curves, RQ1 trade-off plot)
scripts/hub/                push_to_hub.py (upload + model card)
scripts/colab/              make_bundle.py (code.zip / data.zip), build_notebooks.py (generates notebooks/)
configs/cpt/                cpt_full_bf16.yaml (A100/L4), cpt_lora_t4.yaml (T4)
configs/sft/                sft_full_bf16.yaml, sft_lora_t4.yaml
notebooks/                  run_all.ipynb (Colab, generated)
demo/app.py                 Gradio bilingual chat demo
data/processed/evaluation/  eval_prompts.jsonl (63 held-out bilingual prompts)
```

### Running on Colab

1. `python scripts/colab/make_bundle.py`, then upload `colab_bundle/code.zip` and `colab_bundle/data.zip` to `MyDrive/urdu_llm/`.
2. Open `notebooks/run_all.ipynb` in Colab with a GPU runtime (A100 recommended) and use Runtime → Run all.
   The judge runs free on the Colab GPU (Qwen2.5-14B/7B-Instruct). Optional Colab secret: `HF_TOKEN` (Hub upload).
   Results, checkpoints and token pools are written to `MyDrive/urdu_llm/` and survive disconnects; after a disconnect,
   Run all again and finished steps are skipped. It writes `MyDrive/urdu_llm/results.zip` (metrics, logs, figures,
   generations; no weights).
3. After changing code: re-run `make_bundle.py --code-only` and re-upload `code.zip`.
   After editing `scripts/colab/build_notebooks.py`: re-run it to regenerate the notebook.

The **profile** (`full_bf16` = full fine-tuning on A100/L4, `lora_t4` = LoRA r=64 on a T4) is chosen from the first GPU
used and saved to `MyDrive/urdu_llm/profile.json`, so all ablation runs stay comparable.

### Experimental design

**RQ1 (Urdu share vs. English forgetting).** Three CPT runs (`cpt_ur50`, `cpt_ur75`, `cpt_ur95`) with the same token
budget (50M full / 15M LoRA), seed, schedule and hyperparameters; only the Urdu:English token ratio changes. Mixtures are
prefixes of the same shuffled token pools, so they are nested. Metrics: Urdu test perplexity (fluency) vs. English
validation perplexity and optional ARC-Easy / HellaSwag / PIQA accuracy (forgetting). `cpt_ur75` is the default
checkpoint carried into SFT: it is inside the brief's required 20-30% English replay range.

**RQ2 (CPT→SFT vs. SFT only).** `sft_from_cpt` and `sft_from_base` use the same SFT recipe (60,480 conversations, 2 epochs,
assistant-only loss, Qwen chat template, seed 4172026); only the initial weights differ. Compared on the 63-prompt bilingual
set (QA / summarization / translation; Urdu and English) with a blind LLM judge (Qwen2.5-14B-Instruct, run locally), chrF++, and automatic language-consistency
checks, against `Qwen2.5-0.5B` and `Qwen2.5-0.5B-Instruct`.

### Local command reference

```powershell
python -m pip install -r requirements-train.txt
python scripts/train/build_cpt_pools.py --urdu-max-tokens 50000000 --english-max-tokens 30000000
python scripts/train/train_cpt.py --config configs/cpt/cpt_full_bf16.yaml --urdu-fraction 0.75 --run-name cpt_ur75
python scripts/train/train_sft.py --config configs/sft/sft_full_bf16.yaml --init-model outputs/cpt/cpt_ur75/final --run-name sft_from_cpt
python scripts/train/train_sft.py --config configs/sft/sft_full_bf16.yaml --init-model Qwen/Qwen2.5-0.5B --run-name sft_from_base
python scripts/eval/perplexity.py --model base=Qwen/Qwen2.5-0.5B --model cpt_ur75=outputs/cpt/cpt_ur75/final
python scripts/eval/generate.py --model cpt_sft=outputs/sft/sft_from_cpt/final --model sft_only=outputs/sft/sft_from_base/final
python scripts/eval/judge.py --judge-model Qwen/Qwen2.5-14B-Instruct   # free, local GPU (7B / --load-4bit on smaller GPUs)
python scripts/eval/summarize_eval.py
python scripts/report/make_figures.py
python demo/app.py --model outputs/sft/sft_from_cpt/final
```

The judge runs an open model locally by default (free). `--backend claude` uses the paid Claude API instead.
The older `configs/cpt/cpt.yaml`, `cpt_70_30.yaml` and `cpt_80_20.yaml` describe the data-preparation mixtures and are not
read by the training scripts. Extra mixtures, such as 70/30 and 80/20, can be added with `--urdu-fraction 0.70` / `0.80`.
