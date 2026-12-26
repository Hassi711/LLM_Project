"""Loss curves and the RQ1 trade-off plot for the report.

Reads outputs/cpt/*/log_history.json, outputs/sft/*/log_history.json and
outputs/evaluation/perplexity.json; writes PNGs + a markdown table to reports/figures/.

    python scripts/report/make_figures.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2a6fdb", "#e3742f", "#2e9e6a", "#b8439b", "#7a6f5a", "#d4a017"]


def load_runs(root: Path) -> dict:
    runs = {}
    for run in sorted(root.glob("*/log_history.json")):
        name = run.parent.name
        history = json.loads(run.read_text(encoding="utf-8"))
        cfg_path = run.parent / "config_resolved.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        runs[name] = {"history": history, "config": cfg}
    return runs


def series(history: list[dict], key: str):
    pts = [(h["step"], h[key]) for h in history if key in h and "step" in h]
    return [p[0] for p in pts], [p[1] for p in pts]


def plot_cpt(runs: dict, out: Path) -> None:
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for color, (name, run) in zip(COLORS, runs.items()):
        tps = run["config"].get("tokens_per_step", 1)
        for ax, key, title in ((axes[0], "loss", "Training loss (mixed batches)"),
                               (axes[1], "eval_urdu_loss", "Urdu validation loss"),
                               (axes[2], "eval_english_loss", "English validation loss")):
            x, y = series(run["history"], key)
            if x:
                ax.plot([s * tps / 1e6 for s in x], y, label=name, color=color,
                        marker="o" if key != "loss" else None, markersize=3)
            ax.set_title(title)
            ax.set_xlabel("training tokens (millions)")
            ax.set_ylabel("cross-entropy (nats/token)")
            ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "cpt_loss_curves.png", dpi=160)
    plt.close(fig)


def plot_sft(runs: dict, out: Path) -> None:
    if not runs:
        return
    keys = [("loss", "Training loss (assistant tokens)"), ("eval_ur_loss", "Validation loss: Urdu"),
            ("eval_en_loss", "Validation loss: English"), ("eval_bilingual_loss", "Validation loss: bilingual")]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for color, (name, run) in zip(COLORS, runs.items()):
        for ax, (key, title) in zip(axes, keys):
            x, y = series(run["history"], key)
            if x:
                ax.plot(x, y, label=name, color=color, marker="o" if key != "loss" else None, markersize=3)
            ax.set_title(title)
            ax.set_xlabel("optimizer step")
            ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "sft_loss_curves.png", dpi=160)
    plt.close(fig)


def plot_tradeoff(ppl_path: Path, out: Path) -> str:
    if not ppl_path.exists():
        return ""
    ppl = json.loads(ppl_path.read_text(encoding="utf-8"))
    rows = []
    for name, entry in ppl.items():
        if "urdu_test" not in entry or "english_validation" not in entry:
            continue
        m = re.search(r"ur(\d+)", name)
        frac = int(m.group(1)) if m and name.startswith("cpt") else None
        rows.append((name, frac, entry["urdu_test"]["ppl"], entry["english_validation"]["ppl"]))
    if not rows:
        return ""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    cpt = sorted([r for r in rows if r[1] is not None], key=lambda r: r[1])
    if cpt:
        ax.plot([r[2] for r in cpt], [r[3] for r in cpt], "-o", color=COLORS[0], label="CPT runs")
        for r in cpt:
            ax.annotate(f"{r[1]}% Urdu", (r[2], r[3]), textcoords="offset points", xytext=(6, 4))
    for i, r in enumerate([r for r in rows if r[1] is None]):
        ax.plot(r[2], r[3], "s", color=COLORS[(i + 1) % len(COLORS)], label=r[0])
    ax.set_xlabel("Urdu test perplexity (lower = more fluent)")
    ax.set_ylabel("English validation perplexity (lower = less forgetting)")
    ax.set_title("RQ1: Urdu share vs. English forgetting")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rq1_tradeoff.png", dpi=160)
    plt.close(fig)
    table = ["| model | Urdu share | Urdu test PPL | English val PPL |", "|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r[1] is not None, r[1] or 0)):
        table.append(f"| {r[0]} | {'-' if r[1] is None else str(r[1]) + '%'} | {r[2]:.2f} | {r[3]:.2f} |")
    return "\n".join(table)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cpt-root", default=str(ROOT / "outputs/cpt"))
    p.add_argument("--sft-root", default=str(ROOT / "outputs/sft"))
    p.add_argument("--perplexity", default=str(ROOT / "outputs/evaluation/perplexity.json"))
    p.add_argument("--out", default=str(ROOT / "reports/figures"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_cpt(load_runs(Path(args.cpt_root)), out)
    plot_sft(load_runs(Path(args.sft_root)), out)
    table = plot_tradeoff(Path(args.perplexity), out)
    if table:
        (out / "rq1_table.md").write_text(table + "\n", encoding="utf-8")
        print(table)
    print("figures written to", out, [p.name for p in out.glob("*.png")])


if __name__ == "__main__":
    main()
