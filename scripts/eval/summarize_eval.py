"""Aggregate automatic metrics + judge scores into summary tables.

Automatic metrics (no API needed):
* language consistency: script-based language id of the response vs the expected language
* chrF++ against the reference for translation prompts (sacrebleu)
* degenerate-output rate: responses that never emitted an end-of-turn token
Judge metrics (if outputs/evaluation/judgments.jsonl exists): mean scores per model,
per category, per expected language, plus head-to-head win rates on `overall`.

    python scripts/eval/summarize_eval.py
"""
from __future__ import annotations

import argparse
import itertools
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ulm.common import detect_language, read_jsonl, write_json  # noqa: E402

MODEL_ORDER = ["base", "instruct", "sft_only", "cpt_sft"]
JUDGE_KEYS = ["overall", "correctness", "fluency", "instruction_following", "language_consistency", "hallucination"]


def mean(values):
    values = [float(v) for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


def sem(values):
    values = [float(v) for v in values if v is not None]
    return round(statistics.stdev(values) / len(values) ** 0.5, 3) if len(values) > 1 else None


def ordered(models):
    return sorted(models, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))


def md_table(header: list[str], rows: list[list]) -> str:
    def fmt(v):
        return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--generations-dir", default=str(ROOT / "outputs/evaluation/generations"))
    p.add_argument("--judgments", default=str(ROOT / "outputs/evaluation/judgments.jsonl"))
    p.add_argument("--perplexity", default=str(ROOT / "outputs/evaluation/perplexity.json"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs/evaluation"))
    args = p.parse_args()
    import json

    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2)
    gens = {path.stem: list(read_jsonl(path)) for path in Path(args.generations_dir).glob("*.jsonl")}
    models = ordered(gens)
    summary: dict = {"automatic": {}, "judge": {}, "win_rates": {}}
    md = ["# Evaluation summary\n"]

    # ---------- automatic metrics ----------
    auto_rows = []
    for m in models:
        rows = gens[m]
        consistent = [detect_language(r["response"]) == r["expected_language"] for r in rows]
        by_lang = {lang: mean([c for c, r in zip(consistent, rows) if r["expected_language"] == lang])
                   for lang in ("ur", "en")}
        tr = [r for r in rows if r["category"] == "translation" and r.get("reference")]
        chrf_by_dir = {}
        for bucket in sorted({r["bucket"] for r in tr}):
            sub = [r for r in tr if r["bucket"] == bucket]
            chrf_by_dir[bucket] = round(chrf.corpus_score([r["response"] for r in sub],
                                                          [[r["reference"] for r in sub]]).score, 2)
        entry = {"n": len(rows), "language_consistency": mean(consistent),
                 "language_consistency_by_expected": by_lang, "chrf_translation": chrf_by_dir,
                 "hit_max_tokens_rate": mean([r["hit_max_tokens"] for r in rows]),
                 "mean_new_tokens": mean([r["new_tokens"] for r in rows])}
        summary["automatic"][m] = entry
        auto_rows.append([m, entry["language_consistency"], by_lang["ur"], by_lang["en"],
                          chrf_by_dir.get("tr_ur_en"), chrf_by_dir.get("tr_en_ur"),
                          entry["hit_max_tokens_rate"], entry["mean_new_tokens"]])
    md.append("## Automatic metrics\n")
    md.append(md_table(["model", "lang. consistency", "(Urdu prompts)", "(English prompts)",
                        "chrF++ ur→en", "chrF++ en→ur", "no-stop rate", "mean new tokens"], auto_rows))

    # ---------- perplexity ----------
    ppl_path = Path(args.perplexity)
    if ppl_path.exists():
        ppl = json.loads(ppl_path.read_text(encoding="utf-8"))
        summary["perplexity"] = ppl
        sets = sorted({s for v in ppl.values() for s in v if s != "model_path"})
        md.append("\n## Perplexity (lower is better)\n")
        md.append(md_table(["model"] + sets, [[m] + [ppl[m].get(s, {}).get("ppl") for s in sets] for m in ppl]))

    # ---------- judge ----------
    jpath = Path(args.judgments)
    if jpath.exists():
        judged = [r for r in read_jsonl(jpath) if "error" not in r]
        meta = {(m, r["id"]): r for m in gens for r in gens[m]}
        latest = {(r["model"], r["id"]): r for r in judged}  # last judgment wins
        per_model = defaultdict(list)
        for (m, pid), r in latest.items():
            if (m, pid) in meta:
                per_model[m].append({**meta[(m, pid)], **{k: r[k] for k in JUDGE_KEYS}})
        jrows, cat_rows = [], []
        categories = ["qa", "summarization", "translation"]
        for m in ordered(per_model):
            rows = per_model[m]
            entry = {k: mean([r[k] for r in rows]) for k in JUDGE_KEYS}
            entry["overall_sem"] = sem([r["overall"] for r in rows])
            entry["n"] = len(rows)
            entry["by_category"] = {c: mean([r["overall"] for r in rows if r["category"] == c]) for c in categories}
            entry["by_expected_language"] = {lang: mean([r["overall"] for r in rows if r["expected_language"] == lang])
                                             for lang in ("ur", "en")}
            summary["judge"][m] = entry
            jrows.append([m, entry["n"], entry["overall"], entry["overall_sem"], entry["correctness"],
                          entry["fluency"], entry["instruction_following"], entry["language_consistency"],
                          entry["hallucination"]])
            cat_rows.append([m] + [entry["by_category"][c] for c in categories]
                            + [entry["by_expected_language"]["ur"], entry["by_expected_language"]["en"]])
        md.append("\n## LLM-as-a-Judge (blind, pointwise)\n")
        md.append(md_table(["model", "n", "overall /10", "± s.e.", "correct /5", "fluency /5", "instr. /5",
                            "lang. consist.", "halluc. rate"], jrows))
        md.append("\n### Overall score by category and prompt language\n")
        md.append(md_table(["model", "QA", "summarization", "translation", "Urdu prompts", "English prompts"],
                           cat_rows))

        win_rows = []
        for a, b in itertools.combinations(ordered(per_model), 2):
            sa = {r["id"]: r["overall"] for r in per_model[a]}
            sb = {r["id"]: r["overall"] for r in per_model[b]}
            common = sorted(set(sa) & set(sb))
            if not common:
                continue
            wins = sum(sa[i] > sb[i] for i in common)
            ties = sum(sa[i] == sb[i] for i in common)
            losses = len(common) - wins - ties
            summary["win_rates"][f"{a}_vs_{b}"] = {"wins": wins, "ties": ties, "losses": losses, "n": len(common)}
            win_rows.append([f"{a} vs {b}", wins, ties, losses, len(common)])
        md.append("\n### Head-to-head on `overall` (same prompt)\n")
        md.append(md_table(["pair (A vs B)", "A wins", "ties", "B wins", "n"], win_rows))

    out = Path(args.out_dir)
    write_json(out / "summary.json", summary)
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
