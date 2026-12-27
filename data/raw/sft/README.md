# Bilingual SFT Source Placeholder

`bilingual_sft.jsonl` is intentionally empty. Do not add raw corpus paragraphs or
create synthetic instruction-response pairs unless the sources and responses
have been reviewed and approved.

Each non-empty JSONL line must follow this schema:

```json
{"messages":[{"role":"user","content":"User question"},{"role":"assistant","content":"Assistant response"}],"language":"ur","source":"approved_dataset_or_team_source"}
```

`language` must be `ur` or `en`. `source` must identify the real provenance.
