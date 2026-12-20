# Final Report — Learned Controller for Automated Circuit Discovery in Small Language Models

**Date:** 2026-12-20  
**Repository:** `circuit-controller` (branch `stage-0a`)  
**Scope:** Node-level circuit discovery across 4 small pretrained LMs (`gpt2-small`, `EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`, `EleutherAI/gpt-neo-125M`) and 30 tasks across 12 disjoint families (`115 / 120` usable `(model, task)` pairs, `~12.45 MB` compressed tensors), plus top-component faithfulness checks and a directed IOI edge graph.

---

## Abstract / Core Finding

We tested whether a small, **from-scratch permutation-invariant transformer controller** (`68,162` parameters, no pretrained weights, no positional encoding, no raw head index) can discover task circuits with fewer probes and layer-steps than (a) cheap attribution methods (`AtP`, 5-step `IG-AtP`), (b) a **non-adaptive feature regressor** (`Ridge`, `GBR`) given the exact same Phase 0 features, and (c) simple heuristics (`random`, `||act diff||`, layer-structured UCB bandit).

**Main answer (clean, honest finding):**
1. **Imitation learning transfers strongly across models and unseen families:** `ctrl_im_only` matches `AtP` and `GBR` on unseen architectures and task families (`R@10 = 0.880` denoise / `0.871` noise vs. `random = 0.114`, on held-out `gpt-neo-125M` × `test` families at `B = 20%`).
2. **Adaptive node probing does NOT beat cheap features:** On held-out evaluation, `ctrl_im_only` does **not** beat `AtP` or non-adaptive `GBR` under the pre-registered Holm-corrected paired Wilcoxon gate (`p_holm >= 0.031`, all `significant_and_better = false`). Single-shot `AtP` (`97.7%–99.4%` probed recall@10) and non-adaptive `GBR` (`98.6%–100.0%` probed recall@10) already nearly saturate the task within `B = 20%` probes (and `96%–98%` within `10%`).
3. **Compute accounting flips `IG-AtP` vs. `AtP`:** While 5-step `IG-AtP` slightly improves raw-probe recall on Pythia/GPT-Neo, its `16.8%–30.6%` overhead causes a sharp drop in layer-step AUC (`0.726–0.751` vs. **`0.845–0.875`** for `AtP`).
4. **Honest negative result on RL:** Vanilla on-policy `REINFORCE` fine-tuning consistently degraded `ctrl_im_only` across both directions and reward/baseline fixes (collapsing probed recall to `0.000–0.014` on held-out evaluation).

Per Section 6 of `PROJECT_BRIEF.md`, this matches the **"Okay"** bar (matches the best attribution baseline, no clear efficiency gain over `AtP` or non-adaptive `GBR`).

---

## 1. Related Work

- **Activation Patching & IOI Circuit:** Wang et al. (2022), *Interpretability in the Wild*, establishing GPT-2 small Name Movers (`L9H9`, `L9H6`, `L10H0`) and Negative Name Movers (`L10H7`, `L11H10`), used directly in our Stage 0a sanity checks.
- **Attribution Patching (AtP) & Improvements:** Nanda (2023) for first-order AtP; Kramár et al. (2024), *AtP\**; Hanna et al. (2024), *EAP-IG* (basis for our 5-step embedding-interpolated `IG-AtP` baseline).
- **Automated Circuit Discovery:** Conmy et al. (2023), *ACDC* (recursive edge pruning; not directly compared since this brief evaluates fixed-budget node rankings).
- **Antonym & Function-Vector Evaluation:** Todd et al. (2024), motivating our 3-shot pair-contrast antonym formulation after zero-shot templates exhibited copying bias in `gpt2-small`.

---

## 2. Method & Experimental Hygiene

- **Components:** Attention heads (`blocks.{L}.attn.hook_z`) and MLP blocks (`blocks.{L}.hook_mlp_out`). Embeddings excluded from probe candidates, included in the full-patch verification test (`|effect - 1.0| < 1e-4` in both directions).
- **Directions:** Both **denoising** (sufficiency) and **noising** (necessity) stored and reported separately.
- **Features (8, per component, cached once per batch):** `atp_mean`, `atp_std`, `act_diff_norm_z`, `act_cosine_sim`, `dla_z` (final position, projected via `W_O` without `use_attn_result=True`), `attn_entropy`, `layer_depth`, `is_mlp`. Zero raw head index.
- **Strict splits (no leakage):**
  - **Train models:** `gpt2-small` (`156` comps), `EleutherAI/pythia-70m` (`54` comps)
  - **Validation model:** `EleutherAI/pythia-160m` (`156` comps; shares architecture/Pile corpus with `pythia-70m`)
  - **Held-out model (untouched until Phase 3):** `EleutherAI/gpt-neo-125M` (`156` comps, distinct architecture)
  - **Task splits (by family):** `train` (6 families, 16 tasks), `val` (3 families, 7 tasks), `test` (3 families, 7 tasks — 25% held out)
- **Scoring & compute accounting:** Primary scores compare combined ranking (measured for probed, predicted/fallback for unprobed) against **leave-one-out (`LOO`) population ground truth** (mean of the other 9 batches). Layer-steps (`n_layers - L` per probe) and wall-clock **always include** each method's measured overhead (AtP fwd+bwd, IG-AtP 5-step fwd+bwd, regressor inference, controller forward passes).

---

## 3. One-Shot Held-Out Evaluation (`Phase 3`, `B = 20%`, 5 seeds, LOO GT)

### Unseen Families × Unseen Architecture (`EleutherAI/gpt-neo-125M`, `n = 7` tasks)

| Direction | Method | `R@10` (comb) | `R@10` (probed) | `R@top10%` | Spearman (`\|eff\|`) | `AUC` (probes) | `AUC` (layer-steps) | `AUC` (wall) | Overhead (ls%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`denoise`** | `random` | `0.114 ± 0.022` | `0.114 ± 0.022` | `0.127 ± 0.024` | `-0.025 ± 0.026` | `0.446 ± 0.030` | `0.446 ± 0.031` | `0.446 ± 0.030` | `0.0%` |
| `denoise` | `atp` | `0.894 ± 0.047` | `0.977 ± 0.025` | `0.888 ± 0.042` | **`0.878 ± 0.054`** | `0.871 ± 0.042` | **`0.845 ± 0.036`** | **`0.837 ± 0.028`** | `4.7%` |
| `denoise` | `gbr` | **`0.897 ± 0.044`** | **`0.986 ± 0.022`** | **`0.902 ± 0.052`** | `0.831 ± 0.029` | **`0.872 ± 0.044`** | `0.834 ± 0.048` | **`0.837 ± 0.030`** | `4.7%` |
| `denoise` | `ctrl_im_only` | `0.880 ± 0.041` | `0.943 ± 0.041` | `0.857 ± 0.089` | `0.409 ± 0.026` | `0.855 ± 0.045` | `0.809 ± 0.043` | `0.809 ± 0.043` | `5.8%` |
| `denoise` | `ctrl_im_rl_fixed` | `0.586 ± 0.077` | `0.000 ± 0.000` | `0.571 ± 0.076` | `0.370 ± 0.050` | `0.772 ± 0.049` | `0.704 ± 0.050` | `0.725 ± 0.047` | `5.8%` |
| **`noise`** | `random` | `0.114 ± 0.024` | `0.114 ± 0.024` | `0.127 ± 0.022` | `-0.017 ± 0.023` | `0.451 ± 0.025` | `0.451 ± 0.025` | `0.451 ± 0.025` | `0.0%` |
| `noise` | `atp` | **`0.900 ± 0.047`** | `0.991 ± 0.017` | `0.905 ± 0.038` | **`0.891 ± 0.060`** | `0.870 ± 0.047` | **`0.863 ± 0.043`** | **`0.843 ± 0.039`** | `4.6%` |
| `noise` | `gbr` | `0.897 ± 0.051` | **`0.997 ± 0.006`** | **`0.909 ± 0.043`** | `0.820 ± 0.038` | **`0.872 ± 0.050`** | `0.828 ± 0.047` | `0.832 ± 0.040` | `4.6%` |
| `noise` | `ctrl_im_only` | `0.871 ± 0.055` | `0.940 ± 0.064` | `0.834 ± 0.058` | `0.172 ± 0.068` | `0.837 ± 0.053` | `0.791 ± 0.051` | `0.791 ± 0.051` | `6.2%` |
| `noise` | `ctrl_im_rl_fixed` | `0.589 ± 0.059` | `0.006 ± 0.007` | `0.564 ± 0.078` | `0.404 ± 0.065` | `0.774 ± 0.039` | `0.700 ± 0.035` | `0.734 ± 0.036` | `6.0%` |

### Pre-Registered Paired Significance Gate (Holm-corrected Wilcoxon across tasks, `alpha = 0.05`)

- **`heldout_both` (`n = 7`):**
  - `ctrl_im_only` vs. `atp` & `gbr`: **`significant_and_better = false`** for both `R@10` and `AUC_ls` in both `denoise` and `noise` (e.g., `noise` `R@10`: `Δ = -0.029`, `p_holm = 1.000` vs. `atp`; `Δ = -0.026`, `p_holm = 0.686` vs. `gbr`).
  - `ctrl_im_rl_fixed`: significantly **worse** than both `atp` and `gbr` (`p_raw = 0.0156`).
- **`seen_fam_heldout_model` (`n = 16`, `gpt-neo-125M`):** `ctrl_im_only` slightly edges `atp` on `denoise R@10` (`+0.014`, `p_holm = 1.000`, n.s.), matches `gbr` (`-0.004`, `p_holm = 0.686`), and trails on `AUC_ls` due to higher overhead (`5.4%` vs. `4.4%`).

---

## 4. Faithfulness Checks & Directed IOI Edge Graph (`gpt2-small`, `k = 10 / 156` = `6.4%`)

| Task | Method | Keep-only retained (sufficiency) | Remove-only destroyed (necessity) |
|---|---|---:|---:|
| `ioi` | `ctrl_im_only` | **`+0.913`** | **`+1.038`** |
| `ioi` | `atp` | `+0.941` | `+1.034` |
| `ioi` | `random` | `+0.244` | `+0.333` |
| `greater_than` | `ctrl_im_only` | **`+1.003`** | **`+0.984`** |
| `greater_than` | `atp` | `+1.001` | `+0.969` |
| `greater_than` | `random` | `+0.001` | `+0.011` |
| `induction` | `ctrl_im_only` | `+0.646` | `+0.530` |
| `induction` | `atp` | **`+0.943`** | **`+0.969`** |
| `induction` | `random` | `+0.108` | `+0.154` |

- **Directed IOI edge graph (top-8 components):** `8` nodes, `21` directed edges exported to [`reports/phase_3/ioi_circuit_graph.json`](phase_3/ioi_circuit_graph.json) and [`reports/figures/phase_3/ioi_circuit_graph.png`](figures/phase_3/ioi_circuit_graph.png).

---

## 5. Additional Baselines & Negative Results

- **Zero-shot `Qwen/Qwen2.5-3B-Instruct` LLM slice (Colab T4, 3 val tasks × 3 seeds):** `R@10 (comb) = 0.933` (prompt pre-filtered to top-20 `|atp_mean|`), **`25.1%` invalid/duplicate fallback rate** (`70/279` steps), and **`13.7s / episode`** wall-clock (~4× slower than an *entire* exhaustive patching sweep on T4).
- **REINFORCE collapse (negative result):** Across three configurations (combined-recall delta, within-episode centered return, and cross-episode baseline), vanilla REINFORCE degraded `ctrl_im_only` by collapsing probed recall (`0.94–0.97` → `0.00–0.01`). Future work trying RL should use KL-regularized PPO/GRPO or direct listwise ranking rather than unregularized policy gradients.
- **`greater_than` tokenization finding (fixed in Stage 0a):** GPT-2 BPE merges `19xx` and several `18xx` years into single tokens, causing `210` dropped pairs and a corrupted `seq_len=12` batch. Filtering to exact `[" {CC}", "{YY}"]` boundaries reduced drops to `0` and `AtP` signed Spearman std by **6.7×** (`0.154 → 0.023`).
- **`antonym_*` copying bias:** Zero-shot and arrow-prompt templates caused GPT-2 small to repeat the input word over its antonym. Switching to 3-shot pair-contrast (Todd et al., 2024) yielded clean positive margins (`+7.2` to `+11.0`).

---

## 6. Limitations & Future Work

1. **Larger models (Phase 3 Colab stretch):** `gpt2-medium` and `EleutherAI/pythia-410m` (`408` components) were reserved untouched and not swept due to free-tier Colab session limits.
2. **Low-headroom regime:** At the **node** level (`N ≈ 54–156`), single-shot `AtP` is already remarkably accurate (`~98%–99%` probed recall@10 in `20%` of probes). Adaptive learned controllers are far more promising for **edge discovery** (`O(N^2)` path patching) or **multi-component circuit editing**, where cheap first-order scores break down.
3. **Model diversity:** `pythia-70m` and `pythia-160m` share architecture and corpus (The Pile). Reserve models (`opt-125m`, `stanford-crfm/*-gpt2-small-*`, `pythia-160m-seed1`) remain untouched for follow-up expansion.
