# circuit-controller

Learned controller benchmark for automated node-level circuit discovery in small language models (`gpt2-small`, `EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`, `EleutherAI/gpt-neo-125M`).

Trains a **from-scratch permutation-invariant transformer encoder** (`68,162` params, no positional encoding, no raw head index) to decide which model component (attention head or MLP block) to activation-patch next, and evaluates it rigorously against random, exhaustive, AtP, IG-AtP (5-step EAP-IG style), activation-diff norm, layer-structured UCB bandit, non-adaptive Ridge/GBR feature regressors, and a zero-shot `Qwen/Qwen2.5-3B-Instruct` sanity-check slice.

## Key Results

- **Held-out generalization (`test` families × held-out architecture `gpt-neo-125M`, `B = 20%`, 5 seeds, LOO GT, overheads included):**
  - `atp` (`denoise` / `noise`): `R@10 = 0.894` / `0.900`, `AUC_ls = 0.845` / `0.863`
  - `gbr` (`denoise` / `noise`): `R@10 = 0.897` / `0.897`, `AUC_ls = 0.834` / `0.828`
  - `ctrl_im_only` (`denoise` / `noise`): `R@10 = 0.880` / `0.871`, `AUC_ls = 0.809` / `0.791`
  - `random` (`denoise` / `noise`): `R@10 = 0.114` / `0.114`, `AUC_ls = 0.446` / `0.451`
- **Honest scientific finding:** Single-shot `AtP` and non-adaptive `GBR` already discover **`97%–100%`** of true top-10 components within `B = 20%` probes (and `96%–98%` within `10%`), leaving almost no headroom for adaptive node probing. On `layer-steps`, `IG-AtP (5 steps)` loses sharply to `AtP` once its `17%–31%` overhead is counted. Full write-up: [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).

## Reports

- [`reports/PHASE_0A_REPORT.md`](reports/PHASE_0A_REPORT.md) — GPT-2 small sanity checks, IOI verification, noise floors
- [`reports/PHASE_0B_REPORT.md`](reports/PHASE_0B_REPORT.md) — 30 tasks / 12 families × 4 models (`115/120` usable, `~12.45 MB` cached)
- [`reports/PHASE_1_REPORT.md`](reports/PHASE_1_REPORT.md) — Offline probing env, 7 baselines, overhead curves, Qwen2.5-3B slice
- [`reports/PHASE_2_REPORT.md`](reports/PHASE_2_REPORT.md) — From-scratch controller, ablations, RL collapse diagnosis, memorisation diagnostic
- [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) — Held-out evaluation, Holm-corrected Wilcoxon gate, faithfulness & IOI edge graph

## Reproducing

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Fast unit tests
.venv/bin/python -m pytest tests/test_phase1.py tests/test_phase2.py -v

# Patching sanity checks (loads gpt2-small on CPU)
.venv/bin/python -m pytest tests/test_patching.py -v

# Phase 0a (3 gold-standard tasks on gpt2-small)
.venv/bin/python scripts/run_stage_0a.py --config configs/stage_0a.yaml

# Phase 0b (run per model on GPU / Colab T4)
.venv/bin/python scripts/run_stage_0b.py --config configs/stage_0b.yaml --models gpt2-small

# Phase 1: offline baseline benchmark (CPU, seconds)
.venv/bin/python scripts/run_phase_1.py --config configs/phase_1.yaml

# Phase 2: from-scratch controller training & ablations (CPU)
.venv/bin/python scripts/run_phase_2.py --config configs/phase_2.yaml

# Phase 3: one-shot held-out evaluation + faithfulness & IOI edge graph
.venv/bin/python scripts/run_phase_3.py
.venv/bin/python scripts/run_phase_3_faithfulness_and_graph.py
```

## Repository Layout

- `configs/` — YAML configs (`stage_0a.yaml`, `stage_0b.yaml`, `phase_1.yaml`, `phase_2.yaml`)
- `src/models/` — TransformerLens model loading & component enumeration
- `src/patching/` — activation patching (`start_at_layer`), AtP, IG-AtP, DLA, feature extraction
- `src/tasks/` — 30 parameterised tasks across 12 disjoint families
- `src/env/` — gym-style offline probing environment (LOO population ground truth)
- `src/baselines/` — random, exhaustive, AtP, IG-AtP, `||act diff||`, UCB bandit, Ridge, GBR
- `src/controller/` — from-scratch permutation-invariant transformer encoder + imitation/RL training
- `src/eval/` — noise floors, recall-vs-cost curves with overheads, 95% CIs
- `scripts/` — CLI entry points for every phase
- `tests/` — pytest suites (`test_patching.py`, `test_phase1.py`, `test_phase2.py`)
- `reports/` — phase reports, JSON/CSV logs, figures
