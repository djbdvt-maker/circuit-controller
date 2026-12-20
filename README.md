# circuit-controller

Benchmark and negative-result study for learned, from-scratch controllers on node-level circuit discovery in small language models (`gpt2-small`, `EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`, `EleutherAI/gpt-neo-125M`, and a preregistered `EleutherAI/pythia-410m` check).

## Headline Finding

**Single-shot Attribution Patching (`AtP`) is already near-saturated on node-level circuit discovery up to `156` components — and hits `100%` of the 3-batch LOO noise-floor ceiling on `pythia-410m` (`408` components) at only `1.9%` layer-step overhead.** A from-scratch permutation-invariant transformer controller (`68,162` params, imitation learning, validation-selected `atp` fallback) matches `AtP`/`GBR` on unseen models (`gpt-neo-125M`, `pythia-410m`) and gives **no statistically significant gain**. Without the `atp` fallback, it trails `AtP`/`GBR` by `~6–10` points of `R@10` on unseen task families with seen models. REINFORCE fine-tuning is marked **unresolved** (no RL claims).

Full write-up: [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).  
Follow-up audit & changelog: [`reports/PHASE_3_REPORT.md`](reports/PHASE_3_REPORT.md).

## Reports

- [`reports/PHASE_0A_REPORT.md`](reports/PHASE_0A_REPORT.md) — GPT-2 small sanity checks, IOI verification, `greater_than` boundary fix
- [`reports/PHASE_0B_REPORT.md`](reports/PHASE_0B_REPORT.md) — 30 tasks / 12 families × 4 models (`115/120` usable, `~12.45 MB` cached)
- [`reports/PHASE_1_REPORT.md`](reports/PHASE_1_REPORT.md) — Offline probing env, 7 baselines, overhead curves, Qwen2.5-3B slice
- [`reports/PHASE_2_REPORT.md`](reports/PHASE_2_REPORT.md) — From-scratch controller, initial RL collapse diagnosis
- [`reports/PREREGISTRATION_large_model.md`](reports/PREREGISTRATION_large_model.md) — Preregistration for `pythia-410m` (`408` components)
- [`reports/PHASE_3_REPORT.md`](reports/PHASE_3_REPORT.md) — Follow-up bug fixes, changelog, IOI null graph, `pythia-410m`, ceilings, clean `im_only` ablations, post-hoc analysis
- [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) — Short-paper negative-result summary

## Reproducing Every Number

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Fast unit tests (incl. random policy & oracle policy sanity checks)
.venv/bin/python -m pytest tests/test_phase1.py tests/test_phase2.py tests/test_phase3_checks.py -v

# Patching sanity checks (loads gpt2-small on CPU)
.venv/bin/python -m pytest tests/test_patching.py -v

# Phase 0a / 0b
.venv/bin/python scripts/run_stage_0a.py --config configs/stage_0a.yaml
.venv/bin/python scripts/run_stage_0b.py --config configs/stage_0b.yaml --models gpt2-small

# Phase 1 / 2
.venv/bin/python scripts/run_phase_1.py --config configs/phase_1.yaml
.venv/bin/python scripts/run_phase_2.py --config configs/phase_2.yaml

# Phase 3 & follow-up diagnostics
.venv/bin/python scripts/run_phase_3.py
.venv/bin/python scripts/run_phase_3_faithfulness_and_graph.py
.venv/bin/python scripts/run_phase_3_followup_ab.py
.venv/bin/python scripts/run_phase_3_followup_d.py
.venv/bin/python scripts/run_phase_3_large_model.py   # Colab T4
```
