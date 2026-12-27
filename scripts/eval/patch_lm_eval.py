"""Make lm-eval 0.4.9 run with the project's pinned transformers 5.x and current huggingface_hub.

Two incompatibilities, both fixed by editing the installed lm-eval package in place (idempotent):
1. lm-eval refers to transformers.AutoModelForVision2Seq, which transformers 5 removed
   (renamed AutoModelForImageTextToText). The reference sits in a class body, so `import lm_eval` fails.
2. The HellaSwag task loads the dataset "hellaswag"; the Hub now requires "namespace/name" (Rowan/hellaswag).

Run after `pip install lm-eval==0.4.9`:  python scripts/eval/patch_lm_eval.py
lm_eval is located without importing it, because the import itself is what fails.
"""
import importlib.util
import pathlib
import sys

spec = importlib.util.find_spec("lm_eval")
if spec is None:
    sys.exit("lm_eval is not installed")
root = pathlib.Path(spec.submodule_search_locations[0])

patched = []
for path in root.rglob("*.py"):
    text = path.read_text(encoding="utf-8")
    if "AutoModelForVision2Seq" in text:
        path.write_text(text.replace("AutoModelForVision2Seq", "AutoModelForImageTextToText"), encoding="utf-8")
        patched.append(path.relative_to(root))

yaml = root / "tasks" / "hellaswag" / "hellaswag.yaml"
if yaml.exists():
    text = yaml.read_text(encoding="utf-8")
    new = "\n".join("dataset_path: Rowan/hellaswag" if line.strip() == "dataset_path: hellaswag" else line
                    for line in text.split("\n"))
    if new != text:
        yaml.write_text(new, encoding="utf-8")
        patched.append(yaml.relative_to(root))

print("patched lm-eval:", [str(p) for p in patched] or "nothing to do (already patched)")
