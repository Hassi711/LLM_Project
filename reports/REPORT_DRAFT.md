# Building a Bilingual (Urdu–English) Compact Language Model via Continual Pre-Training and Instruction Tuning

*CS 417 Large Language Models: Semester Project. Technical report draft (target 4–6 pages).*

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
| `cpt_ur50` | 50% | 50% | 15M tokens (229 steps × 65,536) |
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
  All runs used the **`lora_t4` profile** (free Colab / Kaggle T4 GPUs, fp16 mixed precision): LoRA r = 64, α = 128 on all
  attention and MLP projections, lr 2e-4; embeddings and the (tied) output layer stay frozen. Each CPT run took about
  1 h 45 min, each SFT run about 1 h 50 min (944 steps). (The code also has a `full_bf16` full-fine-tuning profile for A100/L4,
  lr 3e-5, which we did not have the GPU budget for.)
* **SFT:** Qwen ChatML template with the default system prompt; loss only on assistant tokens (user/system/padding = −100,
  unit-tested); max length 1,024; 1 epoch; 64 conversations per step; lr 2e-5 (full) or 2e-4 (LoRA); length-grouped batches.
* **Evaluation:** (i) token-level perplexity on the Urdu test split and English validation split (same tokenizer for all models,
  so values are comparable); (ii) optional zero-shot ARC-Easy / HellaSwag / PIQA (1,000 examples each, lm-evaluation-harness);
  (iii) greedy decoding (repetition penalty 1.1, ≤512 new tokens) on the 63 prompts, scored by a blind pointwise LLM judge
  (**Qwen2.5-7B-Instruct, 4-bit**, an open model run locally on the T4; rubric: correctness 1–5, fluency 1–5, instruction following 1–5, language consistency 0/1,
  hallucination yes/no, overall 1–10); (iv) chrF++ on translation; (v) script-based language consistency.
* **Ending a turn.** Qwen2.5-0.5B-base ties its input and output embeddings, and the `<|im_end|>` row is effectively untrained.
  Because LoRA leaves the embeddings frozen, neither SFT model learned to emit `<|im_end|>`. Teacher-forced on validation
  conversations, p(`<|im_end|>`) ≈ 0 at the end of an answer, and the distribution there collapses to near-uniform: greedy
  decoding then emitted junk tokens (e.g. `_Parms`) and ran to the 512-token limit on 63/63 prompts. We therefore end a turn
  when the top-token probability falls below 0.02 (`ulm.common.end_of_turn_processor`). On 60 validation conversations this
  threshold fires at 78% of answer ends and never inside an answer (minimum top-token probability there: 0.033). The rule is
  applied identically to all four models, and afterwards 4/63 (CPT→SFT) and 7/63 (SFT only) answers still reach the token
  limit. Training the embedding rows (`modules_to_save`) would fix this at the source and is the first item of future work.

## 4. Results

### 4.1 CPT training curves

![CPT loss curves](figures/cpt_loss_curves.png)

*Figure 1: CPT training loss (mixed batches) and Urdu / English validation loss vs. training tokens for the three mixtures
(validation on 128 held-out blocks every 25 steps).* Urdu validation loss falls steadily for all three runs and orders by
Urdu share throughout (final 2.04 / 1.99 / 1.95 for 50 / 75 / 95%). English validation loss barely moves (all within
2.865–2.905) and also orders by share, the other way round. The training-loss gap between runs mostly reflects the
different language mix of the batches, not model quality.

### 4.2 RQ1: Urdu share vs. English forgetting

![RQ1 trade-off](figures/rq1_tradeoff.png)

*Figure 2: Urdu test perplexity vs. English validation perplexity (full sets). The three CPT runs form a short, steep
curve far to the left of the base and Instruct models.*

| Model | Urdu test PPL ↓ | English val PPL ↓ | ARC-E | HellaSwag | PIQA |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 16.06 | 18.52 | 0.594 | 0.493 | 0.705 |
| cpt_ur50 | 7.77 | **18.01** | 0.609 | 0.494 | **0.708** |
| cpt_ur75 | 7.35 | 18.19 | 0.612 | 0.491 | **0.708** |
| cpt_ur95 | **7.09** | 18.68 | **0.618** | **0.501** | 0.704 |

Perplexity is over the full held-out Urdu test split and the English validation set (1,024-token blocks). Benchmarks are
zero-shot lm-eval 0.4.9, 1,000 examples per task, acc_norm (ARC-Easy, HellaSwag, PIQA). lm-eval 0.4.9 needed two small
patches to run with transformers 5 (`scripts/eval/patch_lm_eval.py`); they change no scoring code. The English validation
text comes from the same FineWeb source as the English replay data, so English PPL measures retention on in-domain web text;
the benchmarks are the out-of-domain check.

*Answer to RQ1:* Yes, and the trade-off is monotonic but lopsided. Any of the three mixtures more than halves Urdu
perplexity (16.06 → 7.09–7.77, −52 to −56%); raising the Urdu share from 50% to 95% buys a further 9% (7.77 → 7.09). English
perplexity moves the other way, but only slightly: with 50% replay it is *better* than the base model (18.01 vs 18.52),
at 75% it is still better (18.19), and only at 95% Urdu (5% replay) does it exceed the base model, by 0.9% (18.68).
The English benchmarks show no forgetting at any mixture: every CPT model is within 1.5 points of the base model on all
three tasks, which is inside the ±1.5-point standard error of a 1,000-example accuracy, and the 95% run is, if anything, the
highest on ARC-Easy and HellaSwag. So at this budget (15M tokens, LoRA on a frozen base), the English cost of more Urdu shows
up only as a small rise in English perplexity, not as lost reasoning ability. On this 15M-token budget, 75% Urdu is a good operating
point: it gets about 60% of the extra Urdu gain of the 95% run (7.35 vs 7.77 → 7.09) while keeping English at or above the base model.
(The SFT stage used cpt_ur75, chosen before these results.)

### 4.3 SFT curves

![SFT loss curves](figures/sft_loss_curves.png)

*Figure 3: SFT training loss on assistant tokens and validation loss per language label for both arms (944 steps, one
epoch).* CPT → SFT starts lower on Urdu (1.34 vs 1.50 at step 200) and stays lower; the gap narrows to 0.04 by the end.
On English, SFT only is slightly lower throughout (2.072 vs 2.083 at the end). The saw-tooth in training loss comes from the
order of the SFT data, which is identical for both arms.

### 4.4 RQ2 and the comparison with the official baselines

| Model | Judge overall /10 | Urdu prompts | English prompts | Lang. consistency | chrF++ ur→en | chrF++ en→ur |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 2.56 ± 0.24 | 1.91 | 3.27 | 0.62 | 1.4 | 0.9 |
| Qwen2.5-0.5B-Instruct | 3.63 ± 0.35 | 2.00 | 5.43 | 0.73 | 5.5 | 5.0 |
| SFT only | 4.86 ± 0.30 | 3.94 | 5.87 | 0.98 | **70.5** | **31.4** |
| CPT → SFT (ours) | **5.22 ± 0.33** | **4.30** | **6.23** | **1.00** | 62.7 | 26.7 |

(Judge overall ± standard error over 63 prompts; "Urdu / English prompts" are the overall score split by prompt language;
language consistency here is the automatic script check, not the judge's; chrF++ is on the 10 + 10 translation prompts.)

By task category (judge overall /10): QA base 3.21, Instruct 4.21, SFT only 4.08, CPT → SFT **4.71**; summarization 2.21,
4.32, 4.47, **4.79**; translation 2.10, 2.30, 6.15, **6.25**. Head-to-head on the same prompt, CPT → SFT beats SFT only on
22 prompts, ties on 28 and loses on 13; it beats the official Instruct model on 34 and loses on 16 (13 ties). The judge
flagged a hallucination in 32% of CPT → SFT answers against 44% for SFT only.

Judge means over all 63 prompts (Qwen2.5-7B-Instruct, 4-bit; correctness / fluency / instruction following 1–5,
language consistency 0–1, overall 1–10):

| Model | Correctness | Fluency | Instr. following | Lang. consistency | Overall |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 1.52 | 2.30 | 1.63 | 0.67 | 2.56 |
| Qwen2.5-0.5B-Instruct | 2.03 | 3.37 | 2.27 | 0.79 | 3.63 |
| SFT only | 2.46 | 4.05 | 3.32 | **0.98** | 4.86 |
| CPT → SFT (ours) | **2.67** | **4.32** | **3.44** | 0.97 | **5.22** |

Raw-text perplexity (same sets as in 4.2; SFT models are scored on plain text, not chat-formatted text):

| Model | Urdu test PPL ↓ | English val PPL ↓ |
|---|---|---|
| Qwen2.5-0.5B (base) | 16.06 | **18.52** |
| Qwen2.5-0.5B-Instruct | 17.06 | 19.68 |
| SFT only | 13.05 | 20.29 |
| CPT → SFT (ours) | **9.59** | 19.88 |

SFT on chat data costs some raw-text fit (cpt_ur75 7.35 → 9.59 on Urdu), but the CPT → SFT model keeps a 27% lower Urdu
perplexity than SFT only, and slightly lower English perplexity too.

Final SFT validation loss on assistant tokens (same 944-step recipe for both arms):

| | Urdu | English | Bilingual |
|---|---|---|---|
| SFT only | 0.977 (PPL 2.66) | **2.072** (PPL 7.94) | 1.026 (PPL 2.79) |
| CPT → SFT | **0.934** (PPL 2.54) | 2.083 (PPL 8.03) | **1.009** (PPL 2.74) |

*Answer to RQ2:* CPT → SFT scores higher than SFT only on every judge criterion except language consistency (a tie), with
the largest gains in fluency (+0.27) and overall (+0.36 on the 10-point scale), and it has lower Urdu and bilingual validation
loss at every checkpoint (step 200: Urdu 1.34 vs 1.50). English validation loss is essentially unchanged (+0.01). The
overall gap of 0.36 is below the ~0.5 points that 63 prompts can resolve reliably, so the judge evidence alone is suggestive;
the consistent direction across criteria and the validation-loss gap support it. The gain is not uniform: it is largest on
QA (+0.63) and on Urdu prompts (+0.36), and the CPT model hallucinates less (32% vs 44%), but SFT only scores higher on the
automatic translation metric (chrF++ 70.5 vs 62.7 Urdu→English, 31.4 vs 26.7 English→Urdu), even though the judge rates the
CPT model's translations slightly higher (6.25 vs 6.15). With only 10 prompts per direction, chrF++ differences of this size
are within noise, so we report translation as a draw. Both of our SFT models beat the official
Qwen2.5-0.5B-Instruct on these bilingual prompts (overall 4.86–5.22 vs 3.63), mainly through fluency, instruction following and
answering in the prompt's language.

## 5. Qualitative and failure-case analysis

Examples are from `outputs/evaluation/generations/` with the judge's score (overall /10) and rationale; Urdu is shortened.

**1. The official Instruct model answers Urdu tasks in English.** Asked to summarize an Urdu proverb passage in Urdu
(`sum_ur_01`, "صبر کا پھل میٹھا ہوتا ہے…"), Qwen2.5-0.5B-Instruct replies *"Here's the English translation… 'Embrace is a gift
that makes life easier…'"*: wrong language, wrong task and invented content (overall 2, hallucination). It answers 8 of the 11
Urdu summarization prompts in English, which is why its Urdu-prompt score (2.00) is barely above the base model's (1.91) while its
English-prompt score (5.43) is close to ours. Both of our SFT models answer in the prompt's language 97–100% of the time.

**2. Copying instead of summarizing (both SFT models).** On the same prompt, SFT only returns the input verbatim (overall 2,
"repeated the input text"), while CPT → SFT keeps the first sentence and rewrites the second ("…جلد بازی ہماری زندگی کو مشکلات سے بھرا کرتی ہے…",
overall 7). The reverse happens on a long news passage (`sum_ur_passage_01`): CPT → SFT echoes the opening of the article
(overall 1) and SFT only gives a shorter summary (overall 7). Copying is the main failure of both SFT models on Urdu
summarization: in 6 of the 11 Urdu summaries from each model, more than half of the answer is verbatim text from the
passage. The judge penalizes a pure copy but often gives 6–7 to an answer that is mostly copied and lightly trimmed, so the
summarization scores overstate real abstraction. This suggests the summarization share of the SFT mix is too small for a
0.5B model to learn to compress.

**3. Degenerate repetition.** On a colloquial Urdu passage (`sum_ur_passage_00`), SFT only loops on a single word
("خوشی، خوشی، خوشی، …") until the token limit (overall 1). CPT → SFT produces fluent Urdu (overall 7), but about 80% of it is
copied from the passage, so it is fluent without being much of a summary. With the end-of-turn
rule (Section 3), 6% of CPT → SFT answers and 11% of SFT-only answers still run to the 512-token limit, against 54% for the base model.

**4. Short, wrong answers to extractive QA.** For an English reading-comprehension question whose answer is in the context
(`qa_en_05`, reference "HAZOP"), CPT → SFT answers *"Process Safety PHA follows the process safety approach."* (overall 2,
hallucination), while SFT only names HAZOP in a long, repetitive answer (overall 6). The CPT model's answers are shorter on
average (107 vs 111 new tokens), which helps on open questions but sometimes drops the key fact.

**5. A judge error.** Asked how a person can calculate as fast as a calculator (`qa_en_09`, reference: the mental-abacus
technique), CPT → SFT claims that *"a calculator takes 10–20 times longer"* than a human. The judge scores this 8 and does
not flag a hallucination, although the claim is false and the answer misses the reference. This is the self-preference /
limited-knowledge risk noted in Section 6: a 7B judge grading 0.5B models catches wrong-language and degenerate answers
reliably, but not all confident factual errors, so absolute scores, and the hallucination rate in particular, are optimistic.

**6. The base model.** The untuned base model usually continues the prompt as a document instead of answering it (54% of
answers run to the token limit) and once produced an empty answer (`sum_en_06`). It never learned the chat format, so its
low scores measure instruction following as much as language ability.

We did not see systematic English degradation in the CPT → SFT answers, consistent with the flat benchmarks in 4.2.
ASCII digits appear in 6 of the 33 answers expected in Urdu from CPT → SFT (4 of 33 for SFT only); we did not check
whether these follow the digit style of the source text.

## 6. Limitations

0.5B capacity; a single seed per configuration (no variance estimate across seeds); a small evaluation set (63 prompts);
a largely synthetic SFT source (GPT-4o-generated `urdu-instruct`); an LLM judge used as a proxy for human evaluation, and one from the same model family (Qwen) as the systems it grades, which risks self-preference bias, with limited Urdu fluency of its own;
the Urdu-heavy tokenizer cost (2.3× English); a modest CPT budget compared with pre-training scale.

## 7. Reproducibility

Code: `src/`, `scripts/`, `configs/`, `notebooks/` (see `README.md`). Seed 4172026 everywhere.
Model weights were not uploaded to the Hugging Face Hub (the upload step is in the notebook but needs a write token). Demo: `demo/app.py` (Gradio).
