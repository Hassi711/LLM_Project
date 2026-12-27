"""Generate the Colab notebook notebooks/run_all.ipynb (edit here, then re-run; do not hand-edit the .ipynb).

    python scripts/colab/build_notebooks.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def setup_cell(need_data: bool = True):
    return code(f'''
#@title Setup: mount Drive, unpack the project, install pinned libraries
from google.colab import drive
drive.mount('/content/drive')
import os, shutil, json, glob
DRIVE = '/content/drive/MyDrive/urdu_llm'   # put code.zip and data.zip here (scripts/colab/make_bundle.py)
PROJ = '/content/proj'
NEED_DATA = {need_data}
for d in ('outputs', 'work'):
    os.makedirs(f'{{DRIVE}}/{{d}}', exist_ok=True)
os.makedirs(PROJ, exist_ok=True)
if NEED_DATA and not os.path.exists(f'{{PROJ}}/data/processed/sft/train.jsonl'):
    print('Unpacking data.zip (1-3 min)...')
    !unzip -q -o "{{DRIVE}}/data.zip" -d "{{PROJ}}"
!unzip -q -o "{{DRIVE}}/code.zip" -d "{{PROJ}}"
for d in ('outputs', 'work'):   # results, checkpoints and token pools live on Drive (survive disconnects)
    link = f'{{PROJ}}/{{d}}'
    if not os.path.islink(link):
        if os.path.exists(link):
            shutil.rmtree(link)
        os.symlink(f'{{DRIVE}}/{{d}}', link)
%cd {{PROJ}}
!pip -q install transformers==5.21.0 peft==0.22.0 accelerate==1.15.0 datasets==5.1.0 sacrebleu==2.6.0
''')


PROFILE = code('''
#@title GPU profile (chosen once, then fixed for every run of the project)
import torch
assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU'
gpu = torch.cuda.get_device_name(0)
# Native bf16 needs compute capability >= 8.0 (A100/L4). torch.cuda.is_bf16_supported() can report True on a T4 (emulated).
bf16 = torch.cuda.get_device_capability(0)[0] >= 8
!nvidia-smi --query-gpu=name,memory.total --format=csv
PROFILE_FILE = f'{DRIVE}/profile.json'
if os.path.exists(PROFILE_FILE):
    PROFILE = json.load(open(PROFILE_FILE))
else:
    PROFILE = {'name': 'full_bf16' if bf16 else 'lora_t4', 'first_gpu': gpu}
    json.dump(PROFILE, open(PROFILE_FILE, 'w'))
if PROFILE['name'] == 'full_bf16' and not bf16:
    raise SystemExit(f"This project uses the full_bf16 profile (chosen on {PROFILE['first_gpu']}), but {gpu} "
                     f"has no bf16. Switch to an A100/L4 runtime, or delete {PROFILE_FILE} AND outputs/ to "
                     "restart every run with the T4 (LoRA) profile.")
CPT_CONFIG = f"configs/cpt/cpt_{PROFILE['name']}.yaml"
SFT_CONFIG = f"configs/sft/sft_{PROFILE['name']}.yaml"
DTYPE = 'bfloat16' if bf16 else 'float16'

def ckpt_args(run):
    """Full fine-tuning checkpoints are ~6 GB (optimizer state): keep them on the VM disk, not Drive.
    LoRA checkpoints are small, so they go to Drive and a run resumes after a disconnect."""
    return f'--checkpoint-dir /content/ckpt/{run}' if PROFILE['name'] == 'full_bf16' else ''

print(f'GPU: {gpu} | profile: {PROFILE} | {CPT_CONFIG} | {SFT_CONFIG}')
''')


def nb_all():
    cells = [
        md('''
# Urdu-English Qwen2.5-0.5B: the whole pipeline in one notebook

**Runtime → Change runtime type → A100 (or L4/T4), then Runtime → Run all.** About 5-7 hours on an A100.

1. Continual pre-training (CPT): the main 75% Urdu run
2. Supervised fine-tuning (SFT, 1 epoch): from the 75% CPT model and from the base model (RQ2)
3. Evaluation: generations and LLM judge (RQ2), then perplexity and English benchmarks
4. The 50% and 95% Urdu CPT ablation runs (RQ1); then re-run Part 3 for them
5. Pack the results into `MyDrive/urdu_llm/results.zip` (send this back for the report)
6. Optional: upload to the Hugging Face Hub, then the live demo

**If the session disconnects, just Run all again.** Finished steps are skipped, so it carries on where it stopped
(an interrupted training run restarts; on a T4 it resumes from its last checkpoint).

**Before you start:** upload `code.zip` and `data.zip` to `MyDrive/urdu_llm/`. Nothing here costs money beyond Colab:
the judge is an open model run on this GPU. Optional Colab secret (key icon on the left): `HF_TOKEN` (write access)
for the Hub upload; without it that step is skipped.

The profile (full fine-tuning on A100/L4, LoRA on T4) is chosen from the first GPU and stored on Drive, so all runs stay comparable.
'''),
        setup_cell(True),
        PROFILE,
        code('''
#@title Settings
BEST_CPT = 'cpt_ur75'   #@param {type:"string"}
HF_USER = ''            #@param {type:"string"}
LICENSE = 'other'       #@param {type:"string"}
RUN_LM_EVAL = True      #@param {type:"boolean"}
from google.colab import userdata
def secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None
def require(path, what):
    assert os.path.exists(path), f'{what} did not finish: {path} is missing. Scroll up for the error.'
'''),

        md('# Part 1: Continual pre-training (RQ1)\n## 1.1 Token pools (built once, cached on Drive; 5-10 min)'),
        code('''
!python scripts/train/build_cpt_pools.py --urdu-max-tokens 50000000 --english-max-tokens 30000000
!ls -lh work/cpt_pools
'''),
        md('## 1.2 Smoke test (about 2 min)\nThree optimizer steps to check memory. The `[throughput]` lines show the ETA of a full run.'),
        code('''
if not os.path.exists('outputs/cpt/cpt_ur75/final/config.json'):
    !python scripts/train/train_cpt.py --config {CPT_CONFIG} --run-name smoke --max-steps 3 --eval-steps 2 --save-steps 100000 --eval-blocks 8 --logging-steps 1 --output-root /content/smoke --force
'''),
        md('## 1.3 Main CPT run: 75% Urdu / 25% English\nThis checkpoint goes into SFT. The 50% and 95% ablation runs come later (Part 4).'),
    ]
    for frac in (0.75,):
        run = f"cpt_ur{int(frac * 100)}"
        cells.append(code(f'''
RUN = '{run}'   # {int(frac * 100)}% Urdu / {100 - int(frac * 100)}% English tokens
CK = ckpt_args(RUN)
!python scripts/train/train_cpt.py --config {{CPT_CONFIG}} --urdu-fraction {frac:.2f} --run-name {{RUN}} {{CK}}
require(f'outputs/cpt/{{RUN}}/final/config.json', RUN)
'''))
    cells += [
        md('# Part 2: Supervised fine-tuning (RQ2)\nIdentical recipe for both runs; only the starting weights differ.'),
        code('''
require(f'outputs/cpt/{BEST_CPT}/final/config.json', BEST_CPT)
RUN = 'sft_from_cpt'; CK = ckpt_args(RUN)
!python scripts/train/train_sft.py --config {SFT_CONFIG} --init-model outputs/cpt/{BEST_CPT}/final --run-name {RUN} {CK}
require(f'outputs/sft/{RUN}/final/config.json', RUN)
'''),
        code('''
RUN = 'sft_from_base'; CK = ckpt_args(RUN)
!python scripts/train/train_sft.py --config {SFT_CONFIG} --init-model Qwen/Qwen2.5-0.5B --run-name {RUN} {CK}
require(f'outputs/sft/{RUN}/final/config.json', RUN)
'''),

        md('# Part 3: Evaluation\n## 3.1 Generations on the 63 held-out bilingual prompts (3-5 min per model)'),
        code('''
!python scripts/eval/generate.py --skip-existing --model base=Qwen/Qwen2.5-0.5B --model instruct=Qwen/Qwen2.5-0.5B-Instruct --model sft_only=outputs/sft/sft_from_base/final --model cpt_sft=outputs/sft/sft_from_cpt/final
import pandas as pd
pd.set_option('display.max_colwidth', 300)
gens = {m: pd.read_json(f'outputs/evaluation/generations/{m}.jsonl', lines=True)
        for m in ('base', 'instruct', 'sft_only', 'cpt_sft')}
view = gens['cpt_sft'][['id', 'prompt']].copy()
for m, df in gens.items():
    view[m] = df['response'].str.slice(0, 300)
display(view.head(10))
'''),
        md('## 3.2 LLM-as-a-Judge (free: an open model on this GPU)\nBlind, pointwise rubric scoring of the 252 responses. The judge is Qwen2.5-14B-Instruct on a 40 GB+ GPU (A100), Qwen2.5-7B-Instruct otherwise (4-bit on a T4). About 15-30 min. If an `ANTHROPIC_API_KEY` secret exists, Claude is used instead.'),
        code('''
key = secret('ANTHROPIC_API_KEY')
if key:
    !pip -q install "anthropic>=2.25.0"
    os.environ['ANTHROPIC_API_KEY'] = key
    !python scripts/eval/judge.py --backend claude
else:
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if mem_gb >= 38:
        JUDGE, Q = 'Qwen/Qwen2.5-14B-Instruct', ''
    elif mem_gb >= 20:
        JUDGE, Q = 'Qwen/Qwen2.5-7B-Instruct', ''
    else:
        !pip -q install bitsandbytes
        JUDGE, Q = 'Qwen/Qwen2.5-7B-Instruct', '--load-4bit'
    print(f'{mem_gb:.0f} GB GPU -> judge {JUDGE} {Q}')
    !python scripts/eval/judge.py --judge-model {JUDGE} {Q}
'''),
        md('# Part 4: The other two CPT runs (RQ1 ablation)\nSame token budget, seed and schedule as `cpt_ur75`; only the Urdu share changes (English replay 50% / 5%). Run after SFT so the RQ2 results are safe first.'),
        code('''
RUN = 'cpt_ur50'   # 50% Urdu / 50% English tokens
CK = ckpt_args(RUN)
!python scripts/train/train_cpt.py --config {CPT_CONFIG} --urdu-fraction 0.50 --run-name {RUN} {CK}
require(f'outputs/cpt/{RUN}/final/config.json', RUN)
'''),
        code('''
RUN = 'cpt_ur95'   # 95% Urdu / 5% English tokens
CK = ckpt_args(RUN)
!python scripts/train/train_cpt.py --config {CPT_CONFIG} --urdu-fraction 0.95 --run-name {RUN} {CK}
require(f'outputs/cpt/{RUN}/final/config.json', RUN)
'''),
        md('# Part 3 (continued): Evaluation of all models\n## 3.3 Perplexity\nFull Urdu test split (~2.1M tokens, never trained on) and English validation.'),
        code('''
MODELS = {'base': 'Qwen/Qwen2.5-0.5B', 'instruct': 'Qwen/Qwen2.5-0.5B-Instruct',
          'cpt_ur50': 'outputs/cpt/cpt_ur50/final', 'cpt_ur75': 'outputs/cpt/cpt_ur75/final',
          'cpt_ur95': 'outputs/cpt/cpt_ur95/final',
          'sft_only': 'outputs/sft/sft_from_base/final', 'cpt_sft': 'outputs/sft/sft_from_cpt/final'}
done = json.load(open('outputs/evaluation/perplexity.json')) if os.path.exists('outputs/evaluation/perplexity.json') else {}
todo = [n for n in MODELS if n not in done]
if todo:
    model_args = ' '.join(f'--model {n}={MODELS[n]}' for n in todo)
    !python scripts/eval/perplexity.py {model_args} --sets urdu_test,urdu_validation,english_validation
else:
    print('[skip] perplexity already computed for', list(done))
'''),
        md('## 3.4 English benchmarks (forgetting check)\nZero-shot ARC-Easy / HellaSwag / PIQA, 1,000 examples each. About 5-10 min per model on an A100.'),
        code('''
if RUN_LM_EVAL:
    !pip -q install lm-eval==0.4.9
    !python scripts/eval/patch_lm_eval.py
    bench = {n: MODELS[n] for n in ('base', 'cpt_ur50', 'cpt_ur75', 'cpt_ur95')}
    for name, path in bench.items():
        if glob.glob(f'outputs/evaluation/lm_eval/{name}/**/results_*.json', recursive=True):
            print('[skip]', name); continue
        !lm_eval --model hf --model_args pretrained={path},dtype={DTYPE} --tasks arc_easy,hellaswag,piqa --batch_size 32 --limit 1000 --seed 4172026 --output_path outputs/evaluation/lm_eval/{name}
    summary = {}
    for name in bench:
        files = sorted(glob.glob(f'outputs/evaluation/lm_eval/{name}/**/results_*.json', recursive=True))
        if not files: continue
        res = json.load(open(files[-1]))['results']
        summary[name] = {t: {k.split(',')[0]: v for k, v in r.items() if k.split(',')[0] in ('acc', 'acc_norm')}
                         for t, r in res.items()}
    json.dump(summary, open('outputs/evaluation/lm_eval_summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=1))
'''),
        md('## 3.5 Summary tables and figures'),
        code('''
!python scripts/eval/summarize_eval.py
!python scripts/report/make_figures.py --out outputs/figures
from IPython.display import Image, Markdown
for f in ('cpt_loss_curves.png', 'rq1_tradeoff.png', 'sft_loss_curves.png'):
    if os.path.exists(f'outputs/figures/{f}'): display(Image(f'outputs/figures/{f}'))
if os.path.exists('outputs/evaluation/summary.md'): display(Markdown(open('outputs/evaluation/summary.md', encoding='utf-8').read()))
'''),

        md('# Part 5: Pack the results\nLogs, metrics, figures and generations (no model weights). Download `MyDrive/urdu_llm/results.zip` and send it back.'),
        code('''
!cd {PROJ} && rm -f "{DRIVE}/results.zip" && zip -q -r "{DRIVE}/results.zip" outputs -x "*/final/*" "*/checkpoints/*" "*/adapter/*"
!ls -lh "{DRIVE}/results.zip"
'''),

        md('# Import Kaggle results (only if you used the Kaggle backup)\nPut the Kaggle Output tab\'s "Download all" zip in `MyDrive/urdu_llm/` as `kaggle_output.zip`, then run this cell on its own (a CPU runtime is enough). It merges the files into `MyDrive/urdu_llm/` under the same names, replacing older copies, so nothing is duplicated.'),
        code("""
import os, zipfile
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/urdu_llm'
src = f'{DRIVE}/kaggle_output.zip'
assert os.path.exists(src), f'{src} not found'
n = 0
with zipfile.ZipFile(src) as zf:
    for info in zf.infolist():
        name = info.filename
        if info.is_dir() or 'urdu_llm/' not in name:
            continue
        rel = name.split('urdu_llm/', 1)[1]          # same path as on Drive
        dest = os.path.join(DRIVE, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with zf.open(info) as fin, open(dest, 'wb') as fout:
            while chunk := fin.read(1 << 24):
                fout.write(chunk)
        n += 1
print(f'merged {n} files into {DRIVE}')
"""),

        md('# Part 6 (optional): Hugging Face Hub upload\nNeeds `HF_USER` in the Settings cell and an `HF_TOKEN` secret with write access. Set `LICENSE` once the team has checked the data licences (CC BY-SA ShareAlike may apply).'),
        code('''
token = secret('HF_TOKEN')
if HF_USER and token:
    !pip -q install huggingface_hub
    os.environ['HF_TOKEN'] = token
    !python scripts/hub/push_to_hub.py --model-dir outputs/sft/sft_from_cpt/final --repo-id {HF_USER}/qwen2.5-0.5b-urdu-cpt-sft --stage cpt+sft --license {LICENSE}
    !python scripts/hub/push_to_hub.py --model-dir outputs/cpt/{BEST_CPT}/final --repo-id {HF_USER}/qwen2.5-0.5b-urdu-cpt --stage cpt --license {LICENSE}
    !python scripts/hub/push_to_hub.py --model-dir outputs/sft/sft_from_base/final --repo-id {HF_USER}/qwen2.5-0.5b-urdu-sft-only --stage sft --license {LICENSE}
else:
    print('[skip] set HF_USER and the HF_TOKEN secret to upload')
'''),
        md('# Part 7 (optional): Live demo\nStarts a chat UI with a public `gradio.live` link. This cell keeps running until you stop it, so it is last.'),
        code('''
!pip -q install gradio
DEMO_MODEL = 'outputs/sft/sft_from_cpt/final'  #@param {type:"string"}
!python demo/app.py --model {DEMO_MODEL} --share
'''),
    ]
    return cells


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, cells in (("run_all.ipynb", nb_all()),):
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}
        nbf.validate(nb)
        nbf.write(nb, OUT / name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
