# DATA_CARD — Urdu BPE Corpus (CS 417 Assignment 1)

**Course:** CS 417: Large Language Models (Spring 2026) | NUST SEECS  
**Corpus Title:** Curated Multi-Genre Cleaned Urdu Text Corpus  
**Release Date:** October 2026 | **Random Seed:** `4172026`  

---

## 1. Table of Sources

| Source | Genre | Primary URL | Licence / Terms | Collection Date | Raw Size | Cleaned Size | Evidence / Provenance |
|:---|:---|:---|:---|:---:|---:|---:|:---|
| **Urdu Wikipedia** | Encyclopedia | [ur.wikipedia.org](https://ur.wikipedia.org/) | CC BY-SA 4.0 / GFDL | 2026-10-11 | 56.91 MiB | **55.09 MiB** | Self-collected via MediaWiki Parsoid API; manifest logged in `urwiki_collection_manifest.json` |
| **UFAL UrMonoCorp** | Mixed (Literature, Blogs, Science) | [ufal.mff.cuni.cz/node/998](https://ufal.mff.cuni.cz/node/998) | CC BY-NC-SA 3.0 (Non-commercial research) | 2026-10-11 | 213.46 MiB (gz) | **299.79 MiB** | LINDAT DSpace Repository (Handle: `11858/00-097C-0000-0023-65A9-5`) |
| **Urdu News Dataset 1M** | Journalism / News | [data.mendeley.com/datasets/834vsxnb99/4](https://data.mendeley.com/datasets/834vsxnb99/4) | CC BY 4.0 (Non-commercial with credit) | 2026-10-11 | 1,996.92 MiB | **165.11 MiB** | Mendeley Data Version 4 (1M news articles) |
| **Total Combined** | **3 Genres** | — | **Permissive Course Use** | **2026-10-11** | **2.22 GiB** | **520.00 MiB** | **545.26 MB (≥ 500 MB Requirement Met)** |

---

## 2. Corpus Totals & Partition Splits

- **Total Clean Volume:** **545,259,515 bytes** (**520.00 MiB** / **545.26 MB**) — *Exceeds the 500 MB course requirement by +45.26 MB.*
- **Total Documents:** **114,857 documents** across all 3 genres.
- **Total Words:** **68,979,057 whitespace-separated words** (approx. 50–60 million target satisfied).
- **Unique Lexical Words:** **934,745 unique terms** (punctuation-attached vocabulary).
- **Document Separator:** Every document strictly terminates with the special delimiter `<|endoftext|>`.

### Document Splits (98% Train / 1% Validation / 1% Test)
| Split File | Proportion | Documents | Bytes | Size (MiB) | Word Count |
|:---|:---:|---:|---:|---:|---:|
| **`train.txt`** | 98.0% | 112,559 | 534,399,365 | 509.64 MiB | 67,597,701 |
| **`val.txt`** | 1.0% | 1,148 | 5,246,881 | 5.00 MiB | 668,160 |
| **`test.txt`** | 1.0% | 1,150 | 5,613,269 | 5.35 MiB | 713,196 |
| **Sum** | 100.0% | 114,857 | 545,259,515 | 520.00 MiB | 68,979,057 |

---

## 3. Cleaning Pipeline & Quantitative Removals

Cleaning was executed sequentially via `prepare_corpus.py` and `normalize.py`. Text removed at each stage:

| Stage # | Pipeline Cleaning Operation | Quantitative Text Removed | Description & Rationale |
|:---:|:---|---:|:---|
| **1** | **Boilerplate Line Stripping** | **16,637 lines (51.90 MiB)** | Removed web navigation bars, HTML tags, share widgets, copyright lines, and edit markers. |
| **2** | **Empty Document Removal** | **139 records (0.36 MiB)** | Discarded empty documents or records containing solely whitespace/formatting artifacts. |
| **3** | **Exact Document Deduplication** | **27 documents (0.06 MiB)** | Identified and eliminated exact duplicate articles using SHA-256 document hashing. |
| **4** | **Cross-Document Line Frequency Filtering** | **623 lines (0.03 MiB)** | Filtered 10 high-frequency boilerplate templates repeating across ≥ 25 distinct documents. |
| **5** | **Unicode Orthographic Normalization** | Transformed in-place | Unified Arabic/Urdu homoglyphs: mapped Arabic Yeh (`ي`, `ى` $\to$ `ی`), Arabic Kaf (`ك` $\to$ `ک`), Arabic Heh (`ه` $\to$ `ہ`), preserved Do-Chashmi Heh (`ھ`), removed Tatweel (`ـ`), normalized digits to ASCII 0–9, and collapsed whitespace. |
| **6** | **Low-Urdu Script Filtering** | **149 documents (0.01 MiB)** | Removed documents failing minimum thresholds: < 20 Arabic-script characters or < 35% script density. Retained natural English code-mixing. |
| **7** | **Source Contribution Capping** | Capped at ingestion | Balanced source proportions (Wikipedia: 55.09 MiB, UFAL: 299.79 MiB, News: 165.11 MiB) to prevent journalistic text from drowning out literary and encyclopedic vocabulary. |

---

## 4. Known Gaps, Biases, and Orthographic Trade-offs

1. **Genre Skew & Register Bias:** While three distinct genres are combined, journalistic news and encyclopedic text comprise ~75% of the clean corpus. Consequently, contemporary political, economic, and reporting vocabulary dominates over classical Urdu literature, regional dialects, and informal conversational idioms.
2. **Diacritic Scarcity (Harakat):** Like most digital Urdu text, the curated corpus is >99% unvocalized. It rarely contains short-vowel diacritics (*zabar*, *zer*, *pesh*, *tashdeed*). Consequently, the tokenizer learns merges primarily for bare consonant skeletons; fully vocalized text fragments into multiple subwords.
3. **Script-Ratio Heuristic Limitation:** The 35% Arabic-script ratio threshold (`U+0600`–`U+08FF`) successfully preserves natural Urdu-English code-mixing in tech/news sentences, but may occasionally admit Arabic/Persian religious quotes while rejecting heavily English-dominant technical discussions.
4. **Pseudo-Document Grouping in UFAL:** UFAL UrMonoCorp provides plain text line-by-line without explicit article boundaries. The pipeline grouped every 100 non-empty lines into a pseudo-document to prevent single-sentence documents and allow document-level shuffling.
5. **Zero-Width Non-Joiner (ZWNJ) Policy:** ZWNJ (`\u200C`) is preserved during regex pre-tokenization (`\p{L}\p{M}\p{N}\u200C`) to keep valid Urdu compound words (e.g., `خوش‌خطی`) whole rather than erroneously cleaving them into disconnected tokens.
