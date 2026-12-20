# circuit-controller

Benchmark and negative-result study for learned, from-scratch controllers on node-level circuit discovery in small language models (`gpt2-small`, `EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`, `EleutherAI/gpt-neo-125M`, and a preregistered `EleutherAI/pythia-410m` check).

## Headline Finding

**Attribution patching (`AtP`) is near-saturated for node discovery on models up to `408` components, and a learned adaptive controller gives no gain.**

- Held-out `gpt-neo-125M` × `test` families (`B = 20%`, LOO ceiling `0.889` denoise / `0.893` noise; `reports/phase_3/followup_d.json`): `atp` `0.880` / `0.911`, `gbr` `0.883` / `0.906`, `ctrl_im_only` (`atp` fallback) `0.877` / `0.883`, fixed `random` `0.203` / `0.157`.
- Preregistered `pythia-410m` (`408` comps, `3` tasks × `3` batches, `denoise`, descriptive only; `reports/phase_3/large_model_results.json`): `atp` (`1.9%` overhead), `ig_atp` (`7.1%`), `gbr` (`1.9%`), and `ctrl_im_only` (`atp` fallback, `3.5%`) all reach the `0.767` mean LOO ceiling (`probed = 1.000`).
- RL fine-tuning (REINFORCE) is marked **unresolved**; no RL claims are made.

Full write-up: [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md). Audit trail & changelog: [`reports/PHASE_3_REPORT.md`](reports/PHASE_3_REPORT.md).

## Pinned Environment, Seeds & Versioned Artifacts

- **Python:** `3.11` | **Pinned versions (`requirements.txt`):** `transformer-lens==2.15.0`, `torch==2.5.1`, `transformers==4.46.3`, `numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `scipy==1.14.1`, `matplotlib==3.9.2`, `pytest==8.3.3`, `PyYAML==6.0.2`.
  - *Colab note:* Colab's default Python 3.13 image ran `transformer-lens==2.15.0` + `transformers==4.46.3` + `huggingface-hub==0.26.5` + `PyYAML==6.0.2` alongside preinstalled `torch 2.14.1+cu130`.
- **Random seeds:** Training/configs use `seed: 42`; evaluation uses `seeds: [0, 1, 2, 3, 4]`; `random` baseline uses deterministic `zlib.crc32` per `(model, task, direction, batch_idx, seed)`.
- **Tensor archive (no raw activations or weights):** `artifacts/circuit-controller-tensors-v1.0.tar.gz` (`13 MB`, upload/publish via GitHub Release or Google Drive).
  - **SHA-256:** `8ce3dfafe531499c3d79ea26bdd569035c0d402d0dc64e11cd3ff2858be13c7b` (`artifacts/circuit-controller-tensors-v1.0.tar.gz.sha256`).
- **Final results commit:** `stage-0a` (see `git log -n 1`).

## Commands & Runtime per Phase

| Phase | Command | Compute | Approx. Runtime |
|---|---|---|---|
| **Tests (fast)** | `.venv/bin/python -m pytest tests/test_phase1.py tests/test_phase2.py tests/test_phase3_checks.py -v` | Local CPU | `~20s` |
| **Tests (patching)** | `.venv/bin/python -m pytest tests/test_patching.py -v` | Local CPU (`gpt2-small`) | `~80s` |
| **Phase 0a** | `.venv/bin/python scripts/run_stage_0a.py --config configs/stage_0a.yaml` | Local CPU | `~45 min` |
| **Phase 0b** | `python scripts/run_stage_0b.py --config configs/stage_0b.yaml --models <model>` | **Colab T4 GPU** | `~10–45 min/model` |
| **Phase 1 (baselines)** | `.venv/bin/python scripts/run_phase_1.py --config configs/phase_1.yaml` | Local CPU | `~2 min` |
| **Phase 1 (LLM slice)** | `python scripts/run_phase_1_llm_slice.py` | **Colab T4 GPU** | `~6 min` |
| **Phase 2 (controller)** | `.venv/bin/python scripts/run_phase_2.py --config configs/phase_2.yaml` | Local CPU | `~15 min` |
| **Phase 3 (held-out)** | `.venv/bin/python scripts/run_phase_3.py` | Local CPU | `~1 min` |
| **Phase 3 (faithfulness/graph)** | `.venv/bin/python scripts/run_phase_3_faithfulness_and_graph.py` | Local CPU (`gpt2-small`) | `~2 min` |
| **Phase 3 (`pythia-410m`)** | `python scripts/run_phase_3_large_model.py` | **Colab T4 GPU** | `~6 min` |
| **Follow-up A/B/D** | `.venv/bin/python scripts/run_phase_3_followup_ab.py` & `run_phase_3_followup_d.py` & `run_final_cleanup_analyses.py` | Local CPU | `~5 min total` |
