# Zero-shot prompt generation for another model

Code, protocol and complete logs for the paper
**"Evaluating Zero-Shot Prompt Generation for Other Language Models"** (K. Shimanayeva, IITU, 2026).

A small generator model (Qwen2.5-1.5B-Instruct) writes instructions for a different small target model
(SmolLM2-1.7B-Instruct) on three BIG-Bench Hard tasks: `boolean_expressions`, `navigate`, `object_counting`.
Four conditions are compared on a sealed test set (3 tasks x 100 items):

| Condition | What the generator sees | Dev evaluations |
|---|---|---|
| manual | - (fixed instruction) | 0 |
| zero_shot | task description only; first candidate frozen | 0 |
| random | task description only; best of 12 on dev | 12 x 40 items |
| adaptive | description + best earlier instructions with dev accuracy (OPRO-style); best of 12 | 12 x 40 items |

## Main results (seed 0, pooled test accuracy, N = 300)

| Condition | Accuracy, % | Strict-parser accuracy, % | Search tokens |
|---|---|---|---|
| manual | 52.7 | 52.7 | 0 |
| zero_shot | 52.0 | 35.7 | 565 |
| random | 57.0 | 41.0 | 170,483 |
| adaptive | 57.0 | 41.0 | 177,243 |

- H1 (zero-shot non-inferior to manual, margin 5 pp): -0.7 pp, 95% CI [-5.3, 4.0] -> not shown.
- H2 (adaptive > random, primary): 0.0 pp, 95% CI [-4.0, 4.0] -> not supported; sign changes across seeds 0/1/2.

Full tables: [`results/tables.md`](results/tables.md). Everything is recomputed from the logs by `report`.

## Reproduce

Google Colab (T4 GPU): upload a zip of this repository and run `run_colab.ipynb`, or on any CUDA machine:

```bash
pip install -r requirements.txt
python -m zsp.run prepare   # downloads BBH, writes the split; sealed test hash must be e7358a74...dec2a
python -m zsp.run pilot     # 10 spare items per task: parser, leakage and timing checks
python -m zsp.run dev       # random + adaptive search on dev only -> frozen_prompts.json
python -m zsp.run test      # ONE evaluation on the sealed test (refuses to run twice)
python -m zsp.run report    # results.json, tables.md, figures (no model calls)
```

Outputs of a new run go to `runs/main/`. To recompute the published numbers from the published logs only:

```bash
python -m zsp.run report --out results
```

Pipeline test without a GPU: add `--mock` (deterministic fake model; its numbers mean nothing).

## Repository layout

- `config.json` - frozen parameters (tasks, split, models, budget, decoding, analysis).
- `PROTOCOL.md` - pre-registered hypotheses, decision rules and the deviations log.
- `zsp/` - code: `tasks.py` (labels, parsers, families, task descriptions, manual instructions),
  `data.py` (split and sealing), `search.py` (zero-shot, random, adaptive search), `backends.py`
  (Hugging Face backend with token and time logging), `report.py` (bootstrap, McNemar, cost, figures).
- `runs/main/` - the frozen split (`splits.json`), sealed test ids and data manifest.
- `results/` - the run of 9 December 2026: every generator and target call (`calls_*.jsonl`), all 144
  candidate instructions with dev scores (`search_log.csv`), frozen prompts, pilot report, `results.json`,
  `tables.md` and figures. Environment: Tesla T4, PyTorch 2.14.1, Transformers 5.24.1, generator revision
  989aa79, target revision 31b70e2.

Seeds: split 2026, generator 0/1/2, bootstrap 12345; target decoding is greedy.

## Use of AI

The experiment code, protocol draft, literature search and manuscript draft were prepared with the help of an
AI assistant and reviewed by the author. All numbers are computed by `zsp/report.py` from
the saved logs.

## Licence

Code: MIT (see `LICENSE`). Data and model outputs: see `NOTICE.md` (BIG-Bench Hard, MIT; models, Apache 2.0).
