# Phase 0a Report — GPT-2 Small (3 Gold-Standard Tasks)

**Date:** 2026-12-19
**Branch:** `stage-0a`
**Model:** `gpt2-small` (`float32`, CPU, `12` layers × `12` heads + `12` MLPs = **`156` components**)
**Exhaustive layer-steps per batch/direction:** `(12 + 1) * 12 * 13 / 2 = 1014`
**Config:** `configs/stage_0a.yaml` (`seed=42`, `n_batches=10`, `batch_size=24`, `tau=0.05`)
**Saved data footprint:** **`500 KB`** total in `data/stage_0a/` (`.npz` + `.json` sidecars; zero raw activation tensors saved to disk).

---

## 1. Patching Sanity Tests (`tests/test_patching.py`)

Command: `.venv/bin/python -m pytest tests/test_patching.py -v -s`
Result: **`9 passed in 79.87s`**

| Test | Denoise | Noise | Status |
|---|---|---|---|
| `test_clean_exceeds_corrupted` | margin > 0.5 | — | **PASS** |
| `test_self_patch_is_zero` | `|eff| < 1e-4` | `|eff| < 1e-4` | **PASS** |
| `test_full_patch_with_embeddings_is_one` | `|eff - 1.0| < 1e-4` | `|eff - 1.0| < 1e-4` | **PASS** |
| `test_start_at_layer_matches_full_forward` | `|fast - full| < 1e-4` | `|fast - full| < 1e-4` | **PASS** |
| `test_determinism_under_seed` | exact match | — | **PASS** |
| `test_ioi_circuit_and_atp_correlation` | Spearman **`0.9462`** | Spearman **`0.8430`** | **PASS** |

### IOI single-batch sanity check (`batch_size=16`, Wang et al. 2022)

| Head | Role | Denoise effect | Denoise AtP | Noise effect | Noise AtP |
|---|---|---:|---:|---:|---:|
| `L9H9` | Name Mover | `+0.7911` | `+0.7563` | `+0.0748` | `+0.1653` |
| `L9H6` | Name Mover | `+0.3335` | `+0.3328` | `-0.1337` | `-0.0959` |
| `L10H0` | Name Mover | `+0.1382` | `+0.1359` | `+0.0464` | `+0.0621` |
| `L10H7` | Negative Name Mover | `-0.5627` | `-0.5876` | `-0.4446` | `-0.3745` |
| `L11H10` | Negative Name Mover | `-0.2380` | `-0.2418` | `-0.2276` | `-0.2314` |

Both directions show expected negative signed effects on `L10H7` and `L11H10`, positive top-ranking effect on `L9H9`, and strong AtP–exact patching Spearman correlation (`0.9462` denoise, `0.8430` noise).

---

## 2. Task Usability, Dropped Examples & Runtime (CPU)

| Task | Metric | Margin (mean ± std) | Dropped target | Dropped len mismatch | Dropped leftover | Total gen | Exhaustive sec/batch (denoise / noise) | Sec/probe (denoise / noise) | AtP overhead sec (denoise / noise) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ioi` | `logit_diff` | `3.993 ± 0.344` | 0 | 0 | 18 | 336 | `47.36s` / `48.55s` | `0.304s` / `0.311s` | `1.79s` / `1.78s` |
| `greater_than` | `prob_diff` | `1.373 ± 0.231` | 0 | 210 | 0 | 450 | `39.63s` / `38.99s` | `0.254s` / `0.250s` | `1.36s` / `1.36s` |
| `induction` | `logit_diff` | `14.936 ± 1.100` | 0 | 0 | 0 | 240 | `84.87s` / `84.07s` | `0.544s` / `0.539s` | `3.45s` / `3.12s` |

> **Honest data-quality note (`greater_than` batch 08):** Batch `08` (`yy=65`) had `seq_len=12` and `metric_clean=0.099`, `metric_corrupted=-0.763` (`margin=0.862`), whereas all other 9 batches had `seq_len=13` and `metric_clean=0.796–0.924`. Combined with `dropped_length_mismatch=210`, this is caused by GPT-2's BPE merging certain `{CC}{YY}` year strings into a different number of tokens than `{CC}01`. Before Stage 0b, we should verify exact `["{CC}", "{YY}"]` token boundaries across centuries when building `greater_than` variants. No batch was silently dropped or altered.

---

## 3. Circuit Size (`|effect| >= tau=0.05`) & Top Components (10-batch mean)

| Task | Direction | Circuit size (`|eff| >= 0.05`) | Top 5 components (signed mean effect) |
|---|---|---:|---|
| `ioi` | `denoise` | `11` | `L0_MLP (+0.904)`, `L9H9 (+0.835)`, `L10H7 (-0.550)`, `L9H6 (+0.318)`, `L11H10 (-0.245)` |
| `ioi` | `noise` | `23` | `L0_MLP (+1.137)`, `L10H7 (-0.418)`, `L8H6 (+0.359)`, `L8H10 (+0.277)`, `L5H5 (+0.277)` |
| `greater_than` | `denoise` | `16` | `L0_MLP (+0.872)`, `L10_MLP (+0.546)`, `L9_MLP (+0.546)`, `L9H1 (+0.397)`, `L8_MLP (+0.202)` |
| `greater_than` | `noise` | `7` | `L0_MLP (+0.736)`, `L9_MLP (+0.393)`, `L10_MLP (+0.342)`, `L9H1 (+0.238)`, `L8_MLP (+0.215)` |
| `induction` | `denoise` | `19` | `L0_MLP (+0.951)`, `L6H9 (+0.146)`, `L5H1 (+0.137)`, `L10H7 (-0.127)`, `L7H2 (+0.125)` |
| `induction` | `noise` | `15` | `L0_MLP (+0.965)`, `L5H1 (+0.209)`, `L7H3 (-0.109)`, `L8H5 (+0.109)`, `L8H9 (-0.107)` |

*Note on `L0_MLP`:* High whole-position patching effects on `L0_MLP` are expected in GPT-2 small because `L0_MLP` acts as an early effective embedding / token-representation rewrite across all positions when clean tokens differ from corrupted tokens.

---

## 4. Noise Floors (Batch-to-Batch Top-`k` Overlap)

*Leave-one-out (`LOO`) ceiling = recall of batch `b`'s top-`k` against the mean of the other 9 batches.*

| Task | Direction | `k=5` pair / LOO | `k=10` pair / LOO | `k=20` pair / LOO | `top10% (k=16)` pair / LOO |
|---|---|---:|---:|---:|---:|
| `ioi` | `denoise` | `0.898` / `0.940` | `0.907` / `0.920` | `0.747` / `0.760` | `0.797` / `0.838` |
| `ioi` | `noise` | `0.898` / `0.940` | `0.840` / `0.850` | `0.844` / `0.890` | `0.829` / `0.844` |
| `greater_than` | `denoise` | `0.876` / `0.920` | `0.860` / `0.920` | `0.867` / `0.920` | `0.838` / `0.888` |
| `greater_than` | `noise` | `1.000` / `1.000` | `0.809` / `0.870` | `0.814` / `0.860` | `0.836` / `0.856` |
| `induction` | `denoise` | `0.760` / `0.700` | `0.856` / `0.870` | `0.904` / `0.940` | `0.875` / `0.919` |
| `induction` | `noise` | `0.658` / `0.760` | `0.876` / `0.920` | `0.806` / `0.840` | `0.846` / `0.881` |

*Scaled recall target note (Section 6):* Tasks/directions with pairwise overlap below `0.9` (e.g., `induction` at `k=5`, `ioi denoise` at `k=20`) have their target scaled to `~0.9 × overlap`.

---

## 5. AtP Ranking Sanity Ceiling (Leave-One-Out Population GT)

| Task | Direction | Spearman (signed) | Spearman (`|effect|`) | Recall@5 | Recall@10 | Recall@20 | Recall@top10% (16) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ioi` | `denoise` | `0.601 ± 0.058` | `0.759 ± 0.038` | `0.940` | `0.920` | `0.750` | `0.844` |
| `ioi` | `noise` | `0.706 ± 0.059` | `0.768 ± 0.047` | `0.760` | `0.670` | `0.775` | `0.669` |
| `greater_than` | `denoise` | `0.818 ± 0.154` | `0.797 ± 0.122` | `0.820` | `0.900` | `0.900` | `0.831` |
| `greater_than` | `noise` | `0.576 ± 0.110` | `0.675 ± 0.048` | `1.000` | `0.840` | `0.790` | `0.769` |
| `induction` | `denoise` | `0.833 ± 0.028` | `0.837 ± 0.020` | `0.560` | `0.710` | `0.885` | `0.825` |
| `induction` | `noise` | `0.826 ± 0.023` | `0.806 ± 0.025` | `0.720` | `0.810` | `0.805` | `0.831` |

*Key observation:* AtP is already a very strong baseline on `ioi denoise` (`0.940` at `k=5`, `0.920` at `k=10`), while leaving clear headroom on `ioi noise` (`0.670` at `k=10`, `0.669` at `top10%`), `induction denoise` (`0.560` at `k=5`, `0.710` at `k=10`), and `greater_than noise` (`0.769` at `top10%`).

---

## 6. Generated Heatmaps

- `reports/figures/stage_0a/gpt2-small_ioi_denoise.png`
- `reports/figures/stage_0a/gpt2-small_ioi_noise.png`
- `reports/figures/stage_0a/gpt2-small_greater_than_denoise.png`
- `reports/figures/stage_0a/gpt2-small_greater_than_noise.png`
- `reports/figures/stage_0a/gpt2-small_induction_denoise.png`
- `reports/figures/stage_0a/gpt2-small_induction_noise.png`

---

## 7. Gate Status

**STOPPING AT STAGE 0a GATE** (per `PROJECT_BRIEF.md`). Stage 0b has **not** been started.

Items to confirm before proceeding to Stage 0b:
1. Approve Stage 0a results and heatmap/noise-floor findings.
2. Confirm whether to tighten `greater_than` century/year tokenization so all 10 batches share `seq_len=13` with no dropped mismatches (re-running only `greater_than` if desired).
3. Confirm base models (3–4 models first at the runtime pre-check, keeping extras in reserve for Phase 2b Step 0) and task-family split sizes for Stage 0b (reminder: guaranteeing 7–8 usable tasks in both val and held-out splits requires ~30+ total tasks, otherwise using the paired bootstrap fallback from Section 6).
