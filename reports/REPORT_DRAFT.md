# Building a Bilingual (Urdu–English) Compact Language Model via Continual Pre-Training and Instruction Tuning

*CS 417 Large Language Models: Semester Project. Technical report draft (target 4–6 pages).*
*Sections marked **[RESULT]** are filled in from `outputs/evaluation/summary.md`, `reports/figures/`, and the run logs after the Colab runs.*

## 1. Introduction

Compact open models (<1B parameters) are cheap to deploy but weak in medium-resource languages such as Urdu.
We adapt **Qwen2.5-0.5B** (base) into a bilingual Urdu–English assistant with a two-stage post-pretraining pipeline:
(1) continual pre-training (CPT) on cleaned Urdu text mixed with an English replay buffer, then
(2) supervised fine-tuning (SFT) on bilingual instruction data. We answer two questions with controlled experiments:

* **RQ1:** Does a larger Urdu share in CPT improve Urdu fluency at the expense of English?
* **RQ2:** Does CPT→SFT beat direct SFT of the base model on bilingual instruction following?

## 2. Data

### 2.1 CPT corpus

| | Urdu (Assignment 1 corpus) | English replay (FineWeb CC-MAIN-2024-10) |
|---|---|---|
| Sources | Urdu Wikipedia (MediaWiki API), Urdu news dataset (1M articles), UFAL UrMonoCorp | `HuggingFaceFW/fineweb`, ODC-BY 1.0 |
| Train documents | 112,559 | 98,969 |
| Train words | 67.6M | – |
| Train Qwen tokens | 201.8M | ≈ 69M |
| Held-out | validation 1,148 docs (1.97M tokens), test 1,150 docs (2.12M tokens) | validation 1,031 docs (0.70M tokens) |
| Cleaning | NFC; Arabic yeh/kaf → Urdu forms; ZWNJ removed; digits → ASCII; boilerplate-line removal; Urdu-script ratio ≥ 0.35; exact dedup | NFC + whitespace cleaning; exact SHA-256 dedup |

Splits are by whole document (seed 4172026), and the Urdu test split is used only for the final perplexity numbers.
**Tokenizer fertility:** the original Qwen tokenizer needs **2.98 tokens per Urdu word**, against 1.27 per English word, so an
Urdu sentence costs about 2.3× more tokens than English text of the same length. (Our Assignment 1 Urdu BPE reached 1.08 tokens/word.
We kept the Qwen vocabulary so the pretrained embeddings stay usable; vocabulary extension is future work.)

### 2.2 CPT mixtures

Each mixture is built by tokenizing shuffled documents into one stream per language (`<|endoftext|>` after every document),
taking `B·p` Urdu tokens and `B·(1−p)` English tokens from the **front** of the two streams, cutting them into 1,024-token
blocks, and shuffling the blocks. The budget `B` is fixed across runs, so the mixtures differ only in `p` and are nested.

| Run | Urdu share `p` | English replay | Token budget `B` |
|---|---|---|---|
| `cpt_ur50` | 50% | 50% | **[RESULT: 50M full / 15M LoRA]** |
| `cpt_ur75` (main) | 75% | 25% (within the required 20–30%) | same |
| `cpt_ur95` | 95% | 5% | same |

### 2.3 SFT data

68,282 conversations after cleaning and near-duplicate removal (SimHash, Hamming ≤ 4) from `nassimjp/urdu-instruct`
(CC BY-SA 4.0, synthetic GPT-4o), `Almanships/Urdu-Training-for-NLP` (Apache-2.0, native-speaker curated) and
`databricks-dolly-15k` (CC BY-SA 3.0, human-written). Splits: train 60,480 / validation 3,359 / test 4,443, with no exact
overlap between splits. Language labels: Urdu 34,234; English 14,964; bilingual/code-switched 19,084 (10,263 translation pairs).
Mean prompt / response length: 150 / 145 characters; 137 Qwen tokens per conversation on average.

### 2.4 Evaluation prompt set

63 prompts drawn only from held-out data: 24 QA (12 Urdu, 12 English), 19 summarization (8 English Dolly, 5 Urdu Almanships,
6 Urdu passages from the CPT test split with a fixed Urdu instruction), 20 translation (10 Urdu→English, 10 English→Urdu).
The expected answer language is Urdu for 33 prompts and English for 30. Every prompt except the 6 passage summaries has a
reference answer. (`data/processed/evaluation/eval_prompts.jsonl`, built by `scripts/eval/build_eval_prompts.py`.)

## 3. Method

* **Model:** `Qwen/Qwen2.5-0.5B` (494M parameters, tied embeddings, 151,936-token vocabulary), original tokenizer and chat template.
* **CPT:** causal LM loss on packed 1,024-token blocks, AdamW (β₂ = 0.95), cosine schedule, 65,536 tokens per optimizer step.
  **[RESULT: profile used]** `full_bf16`: full fine-tuning, lr 3e-5, 2% warmup, wd 0.01, bf16 autocast with fp32 master weights.
  `lora_t4`: LoRA r = 64, α = 128 on all attention and MLP projections, lr 2e-4.
* **SFT:** Qwen ChatML template with the default system prompt; loss only on assistant tokens (user/system/padding = −100,
  unit-tested); max length 1,024; 2 epochs; 64 conversations per step; lr 2e-5 (full) or 2e-4 (LoRA); length-grouped batches.
* **Evaluation:** (i) token-level perplexity on the Urdu test split and English validation split (same tokenizer for all models,
  so values are comparable); (ii) optional zero-shot ARC-Easy / HellaSwag / PIQA (1,000 examples each, lm-evaluation-harness);
  (iii) greedy decoding (repetition penalty 1.1, ≤512 new tokens) on the 63 prompts, scored by a blind pointwise LLM judge
  (Qwen2.5-14B-Instruct, an open model run locally; **[RESULT: confirm the judge actually used, from `judge_model` in judgments.jsonl]**; rubric: correctness 1–5, fluency 1–5, instruction following 1–5, language consistency 0/1,
  hallucination yes/no, overall 1–10); (iv) chrF++ on translation; (v) script-based language consistency.

## 4. Results

### 4.1 CPT training curves

**[RESULT: Figure 1: `reports/figures/cpt_loss_curves.png`: training loss and Urdu / English validation loss vs. tokens for the three mixtures.]**

### 4.2 RQ1: Urdu share vs. English forgetting

**[RESULT: Table: `rq1_table.md`; Figure 2: `rq1_tradeoff.png`; optional benchmark table `lm_eval_summary.json`.]**

| Model | Urdu test PPL ↓ | English val PPL ↓ | ARC-E | HellaSwag | PIQA |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | | | | | |
| cpt_ur50 | | | | | |
| cpt_ur75 | | | | | |
| cpt_ur95 | | | | | |

*Answer to RQ1:* **[RESULT]** (Expected shape: Urdu PPL falls as the Urdu share grows, English PPL rises, and the
change in English is small at 25–50% replay. Report the actual sizes of both effects and whether they are monotonic.)

### 4.3 SFT curves

**[RESULT: Figure 3: `sft_loss_curves.png`: assistant-token loss, validation loss per language label, for both SFT arms.]**

### 4.4 RQ2 and the comparison with the official baselines

**[RESULT: tables from `outputs/evaluation/summary.md`: judge scores per model, by category and language; head-to-head win rates; chrF++; language consistency; Urdu / English PPL.]**

| Model | Judge overall /10 | Urdu prompts | English prompts | Lang. consistency | chrF++ ur→en | chrF++ en→ur |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | | | | | | |
| Qwen2.5-0.5B-Instruct | | | | | | |
| SFT only | | | | | | |
| CPT → SFT (ours) | | | | | | |

*Answer to RQ2:* **[RESULT]** (Use the head-to-head counts and the standard errors: with 63 prompts, differences under
about 0.5 points are within noise.)

## 5. Qualitative and failure-case analysis

**[RESULT: 4–6 short examples from `outputs/evaluation/generations/`, each with the judge rationale]**, covering:
* hallucination (confident wrong facts in Urdu QA)
* code-switching or wrong-language answers (e.g. replying in English to an Urdu prompt, or echoing the source in translation)
* degenerate repetition or not stopping (`hit_max_tokens`)
* English forgetting after CPT (perplexity / benchmark drop; examples of degraded English answers)
* normalisation artefacts (ASCII digits, missing ZWNJ) carried into generated Urdu

## 6. Limitations

0.5B capacity; a single seed per configuration (no variance estimate across seeds); a small evaluation set (63 prompts);
a largely synthetic SFT source (GPT-4o-generated `urdu-instruct`); an LLM judge used as a proxy for human evaluation, and one from the same model family (Qwen) as the systems it grades, which risks self-preference bias, with limited Urdu fluency of its own;
the Urdu-heavy tokenizer cost (2.3× English); a modest CPT budget compared with pre-training scale.

## 7. Reproducibility

Code: `src/`, `scripts/`, `configs/`, `notebooks/` (see `README.md`). Seed 4172026 everywhere.
Model weights on the Hugging Face Hub: **[RESULT: links]**. Demo: `demo/app.py` (Gradio).
