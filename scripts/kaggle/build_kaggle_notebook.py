"""Generate notebooks/kaggle_backup.ipynb: a fallback for when Colab has no GPU left.

It finishes whatever is still missing of the pipeline (same scripts, same lora_t4 profile, same seeds) on a
Kaggle GPU. Finished runs are uploaded with the inputs and skipped.

    python scripts/kaggle/build_kaggle_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md('''
# Kaggle backup: finish the Urdu-English pipeline when Colab has no GPU

Same scripts, configs (`lora_t4` profile, 1-epoch SFT) and seeds as the Colab notebook. Every step that is already
finished in the uploaded `outputs` is skipped, and an interrupted LoRA run resumes from its last checkpoint.

**Before running:** Settings → Accelerator **GPU T4 x2** (or P100), **Internet on**. Add your private dataset with
`code.zip`, `data.zip` and (if any run has finished) `outputs.zip` as input. Then **Save Version → Save & Run All**
so it runs in the background (up to 12 h).

**Output = a mirror of `MyDrive/urdu_llm/`.** Everything Kaggle saves is under `urdu_llm/` with the same names as on Drive
(`urdu_llm/outputs/cpt/...`, `urdu_llm/outputs/sft/...`, `urdu_llm/outputs/evaluation/...`, `urdu_llm/results.zip`).
Code, data and token pools stay outside the output. Afterwards: Output tab → Download all → put the zip in
`MyDrive/urdu_llm/` as `kaggle_output.zip` and run the "Import Kaggle results" cell in the Colab notebook (a CPU
runtime is enough) to merge it into place.
'''),
    code('''
#@title Setup: find the inputs, unpack the project, install pinned libraries
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'   # one GPU only: two T4s would silently double the batch size (DataParallel)
os.environ['PYTHONUNBUFFERED'] = '1'
import glob, json, shutil, subprocess, zipfile
from pathlib import Path

PROJ = Path('/tmp/proj')                    # code, data, token pools: scratch space, not saved as output
OUT = Path('/kaggle/working/urdu_llm')      # saved as output: same layout as MyDrive/urdu_llm
PROJ.mkdir(parents=True, exist_ok=True)
(OUT / 'outputs').mkdir(parents=True, exist_ok=True)
INPUT = Path('/kaggle/input')

def unpack(name, marker, dest):
    """Kaggle may keep an uploaded zip as is or extract it: handle both."""
    zips = sorted(INPUT.rglob(name))
    if zips:
        print('unzipping', zips[0]); zipfile.ZipFile(zips[0]).extractall(dest); return True
    hits = sorted(INPUT.rglob(marker))
    if hits:
        src = hits[0]
        for _ in Path(marker).parts:
            src = src.parent
        print('copying', src); shutil.copytree(src, dest, dirs_exist_ok=True); return True
    return False

assert unpack('code.zip', 'scripts/train/train_cpt.py', PROJ), 'code.zip not found in the inputs'
assert unpack('data.zip', 'data/processed/sft/train.jsonl', PROJ), 'data.zip not found in the inputs'
# outputs = the Drive folder MyDrive/urdu_llm/outputs. Drive downloads a big folder as several
# outputs-<date>-001.zip, -002.zip, ...: extract every outputs*.zip (or copy the folder if Kaggle extracted it).
tmp = PROJ / '_outputs_in'
out_zips = sorted(INPUT.rglob('outputs*.zip'))
for z in out_zips:
    print('unzipping', z); zipfile.ZipFile(z).extractall(tmp)
if not out_zips:
    # Kaggle extracted the zips itself: each part became its own folder holding an outputs/ tree. Merge every part.
    for d in sorted(p for p in INPUT.rglob('outputs') if p.is_dir() and any((p / s).is_dir() for s in ('cpt', 'sft', 'evaluation'))):
        print('copying', d); shutil.copytree(d, tmp, dirs_exist_ok=True)
if tmp.exists():
    src = tmp / 'outputs' if (tmp / 'outputs').is_dir() else tmp
    shutil.copytree(src, OUT / 'outputs', dirs_exist_ok=True); shutil.rmtree(tmp)
else:
    print('no outputs uploaded: starting from scratch')
# like Colab: the project's outputs/ is a link to the saved folder
if (PROJ / 'outputs').is_dir() and not (PROJ / 'outputs').is_symlink():
    shutil.copytree(PROJ / 'outputs', OUT / 'outputs', dirs_exist_ok=True); shutil.rmtree(PROJ / 'outputs')
if not (PROJ / 'outputs').exists():
    os.symlink(OUT / 'outputs', PROJ / 'outputs')
(PROJ / 'work').mkdir(exist_ok=True)
os.chdir(PROJ)
print('finished runs found:', sorted(Path(p).parts[2] for p in glob.glob('outputs/*/*/final/config.json')))
!pip -q install transformers==5.21.0 peft==0.22.0 accelerate==1.15.0 datasets==5.1.0 sacrebleu==2.6.0 bitsandbytes lm-eval==0.4.9
!python scripts/eval/patch_lm_eval.py
'''),
    code('''
#@title GPU + profile (forced to lora_t4, the profile every Colab run used)
import torch
assert torch.cuda.is_available(), 'Settings > Accelerator > GPU'
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.device_count(), 'visible GPU(s)')
CPT_CONFIG, SFT_CONFIG = 'configs/cpt/cpt_lora_t4.yaml', 'configs/sft/sft_lora_t4.yaml'
DTYPE = 'bfloat16' if torch.cuda.get_device_capability(0)[0] >= 8 else 'float16'
!grep -H epochs {SFT_CONFIG}
'''),
    md('## Run every missing step (stops at the first error; the log is `outputs/kaggle_chain.log`)'),
    code('''
import time
LOG = OUT / 'outputs' / 'kaggle_chain.log'   # chain.log on Drive is Colab's log, so this one keeps its own name
done = lambda run: Path(f'outputs/{run}/final/config.json').exists()

def run(title, cmd):
    print(f"\\n===== [{time.strftime('%H:%M:%S')}] {title} =====", flush=True)
    with open(LOG, 'a') as log:
        log.write(f'\\n===== {title} =====\\n'); log.flush()
        p = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode:
        print(open(LOG, encoding='utf-8', errors='replace').read()[-4000:])
        raise SystemExit(f'{title} failed (exit {p.returncode})')
    print('ok', flush=True)

if not Path('work/cpt_pools/urdu_test_blocks_1024.npy').exists():
    run('token pools', 'python scripts/train/build_cpt_pools.py --urdu-max-tokens 50000000 --english-max-tokens 30000000')
if not done('cpt/cpt_ur75'):
    run('cpt_ur75', f'python scripts/train/train_cpt.py --config {CPT_CONFIG} --urdu-fraction 0.75 --run-name cpt_ur75')
if not done('sft/sft_from_cpt'):
    run('sft_from_cpt', f'python scripts/train/train_sft.py --config {SFT_CONFIG} --init-model outputs/cpt/cpt_ur75/final --run-name sft_from_cpt')
if not done('sft/sft_from_base'):
    run('sft_from_base', f'python scripts/train/train_sft.py --config {SFT_CONFIG} --init-model Qwen/Qwen2.5-0.5B --run-name sft_from_base')
run('generations', 'python scripts/eval/generate.py --skip-existing --model base=Qwen/Qwen2.5-0.5B '
    '--model instruct=Qwen/Qwen2.5-0.5B-Instruct --model sft_only=outputs/sft/sft_from_base/final '
    '--model cpt_sft=outputs/sft/sft_from_cpt/final')
run('judge', 'python scripts/eval/judge.py --judge-model Qwen/Qwen2.5-7B-Instruct --load-4bit')
for frac in (0.50, 0.95):
    name = f'cpt_ur{int(frac * 100)}'
    if not done(f'cpt/{name}'):
        run(name, f'python scripts/train/train_cpt.py --config {CPT_CONFIG} --urdu-fraction {frac:.2f} --run-name {name}')

MODELS = {'base': 'Qwen/Qwen2.5-0.5B', 'instruct': 'Qwen/Qwen2.5-0.5B-Instruct',
          'cpt_ur50': 'outputs/cpt/cpt_ur50/final', 'cpt_ur75': 'outputs/cpt/cpt_ur75/final',
          'cpt_ur95': 'outputs/cpt/cpt_ur95/final',
          'sft_only': 'outputs/sft/sft_from_base/final', 'cpt_sft': 'outputs/sft/sft_from_cpt/final'}
ppl_file = Path('outputs/evaluation/perplexity.json')
ppl_done = json.loads(ppl_file.read_text()) if ppl_file.exists() else {}
todo = [n for n in MODELS if n not in ppl_done]
if todo:
    run('perplexity', 'python scripts/eval/perplexity.py ' + ' '.join(f'--model {n}={MODELS[n]}' for n in todo)
        + ' --sets urdu_test,urdu_validation,english_validation')
for name in ('base', 'cpt_ur50', 'cpt_ur75', 'cpt_ur95'):
    if not glob.glob(f'outputs/evaluation/lm_eval/{name}/**/results_*.json', recursive=True):
        run(f'english benchmarks: {name}', f'lm_eval --model hf --model_args pretrained={MODELS[name]},dtype={DTYPE} '
            f'--tasks arc_easy,hellaswag,piqa --batch_size 32 --limit 1000 --seed 4172026 '
            f'--output_path outputs/evaluation/lm_eval/{name}')
summary = {}
for name in ('base', 'cpt_ur50', 'cpt_ur75', 'cpt_ur95'):
    files = sorted(glob.glob(f'outputs/evaluation/lm_eval/{name}/**/results_*.json', recursive=True))
    if files:
        res = json.load(open(files[-1]))['results']
        summary[name] = {t: {k.split(',')[0]: v for k, v in r.items() if k.split(',')[0] in ('acc', 'acc_norm')}
                         for t, r in res.items()}
json.dump(summary, open('outputs/evaluation/lm_eval_summary.json', 'w'), indent=2)
run('summary tables', 'python scripts/eval/summarize_eval.py')
run('figures', 'python scripts/report/make_figures.py --out outputs/figures')
print('ALL DONE')
'''),
    md('## Pack the results (no weights) and show the summary'),
    code('''
!cd /kaggle/working/urdu_llm && rm -f results.zip && zip -q -r results.zip outputs -x "*/final/*" "*/checkpoints/*" "*/adapter/*"
!ls -lh /kaggle/working/urdu_llm/results.zip
from IPython.display import Markdown, display
if Path('outputs/evaluation/summary.md').exists():
    display(Markdown(Path('outputs/evaluation/summary.md').read_text(encoding='utf-8')))
'''),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "kaggle_backup.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
