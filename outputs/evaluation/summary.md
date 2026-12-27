# Evaluation summary

## Automatic metrics

| model | lang. consistency | (Urdu prompts) | (English prompts) | chrF++ ur→en | chrF++ en→ur | no-stop rate | mean new tokens |
|---|---|---|---|---|---|---|---|
| base | 0.62 | 0.55 | 0.70 | 1.39 | 0.89 | 0.54 | 324.06 |
| instruct | 0.73 | 0.64 | 0.83 | 5.53 | 4.97 | 0.27 | 238.21 |
| sft_only | 0.98 | 0.97 | 1.00 | 70.50 | 31.35 | 0.11 | 111.38 |
| cpt_sft | 1.00 | 1.00 | 1.00 | 62.67 | 26.74 | 0.06 | 106.91 |

## Perplexity (lower is better)

| model | english_validation | urdu_test | urdu_validation |
|---|---|---|---|
| base | 18.52 | 16.05 | 16.56 |
| instruct | 19.68 | 17.06 | 17.58 |
| cpt_ur75 | 18.19 | 7.35 | 7.31 |
| sft_only | 20.29 | 13.05 | 13.32 |
| cpt_sft | 19.88 | 9.59 | 9.66 |
| cpt_ur50 | 18.01 | 7.77 | 7.72 |
| cpt_ur95 | 18.68 | 7.09 | 7.05 |

## LLM-as-a-Judge (blind, pointwise)

| model | n | overall /10 | ± s.e. | correct /5 | fluency /5 | instr. /5 | lang. consist. | halluc. rate |
|---|---|---|---|---|---|---|---|---|
| base | 63 | 2.56 | 0.24 | 1.52 | 2.30 | 1.64 | 0.67 | 0.22 |
| instruct | 63 | 3.63 | 0.35 | 2.03 | 3.37 | 2.27 | 0.79 | 0.35 |
| sft_only | 63 | 4.86 | 0.30 | 2.46 | 4.05 | 3.32 | 0.98 | 0.44 |
| cpt_sft | 63 | 5.22 | 0.33 | 2.67 | 4.32 | 3.44 | 0.97 | 0.32 |

### Overall score by category and prompt language

| model | QA | summarization | translation | Urdu prompts | English prompts |
|---|---|---|---|---|---|
| base | 3.21 | 2.21 | 2.10 | 1.91 | 3.27 |
| instruct | 4.21 | 4.32 | 2.30 | 2.00 | 5.43 |
| sft_only | 4.08 | 4.47 | 6.15 | 3.94 | 5.87 |
| cpt_sft | 4.71 | 4.79 | 6.25 | 4.30 | 6.23 |

### Head-to-head on `overall` (same prompt)

| pair (A vs B) | A wins | ties | B wins | n |
|---|---|---|---|---|
| base vs instruct | 11 | 20 | 32 | 63 |
| base vs sft_only | 8 | 9 | 46 | 63 |
| base vs cpt_sft | 6 | 11 | 46 | 63 |
| instruct vs sft_only | 18 | 10 | 35 | 63 |
| instruct vs cpt_sft | 16 | 13 | 34 | 63 |
| sft_only vs cpt_sft | 13 | 28 | 22 | 63 |
