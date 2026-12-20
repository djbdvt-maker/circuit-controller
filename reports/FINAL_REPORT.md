# Final Report: Attribution Patching Is Near-Saturated for Node-Level Circuit Discovery; A Learned Adaptive Controller Gives No Gain

**Date:** 2026-12-21  
**Branch:** `stage-0a`  
**Models evaluated:** `gpt2-small` (`156` comps), `EleutherAI/pythia-70m` (`54`), `EleutherAI/pythia-160m` (`156`), held-out `EleutherAI/gpt-neo-125M` (`156`), plus preregistered larger-model check `EleutherAI/pythia-410m` (`408`).  
**Tasks:** 30 parameterised tasks across 12 disjoint families (`115 / 120` usable pairs in Stage 0b).

---

## Executive Summary (Negative Result)

We trained a small, from-scratch permutation-invariant transformer controller (`68,162` params, no positional encoding, no raw head index) to adaptively select transformer components (attention heads and MLP blocks) for activation patching.

**Headline finding:** Single-shot Attribution Patching (`AtP`) and a non-adaptive gradient-boosted regressor (`GBR`) trained on the same cheap Phase 0 features are **already near-saturated on models up to 156 components — and hit 100% of the 3-batch LOO noise-floor ceiling on `pythia-410m` (`408` components) at only `1.9%` layer-step overhead**. A learned adaptive controller gives **no gain** over `AtP` or `GBR`:

- On the **unseen model (`gpt-neo-125M`) × unseen task families** (`B = 20%`, LOO ceiling `0.889` denoise / `0.893` noise), `ctrl_im_only` with the validation-selected `atp` fallback **matches** `AtP`/`GBR` (`denoise R@10 = 0.877` vs. `atp 0.880` / `gbr 0.883`; `noise R@10 = 0.883` vs. `atp 0.911` / `gbr 0.906`; all Holm-corrected paired Wilcoxon comparisons `significant_and_better = false`).
- On **unseen task families with seen models (`heldout_fam_seen_model`)**, without the `atp` fallback `ctrl_im_only` **trails** `AtP`/`GBR` by **`~6–10` points of `R@10`** (`0.848` vs. `0.909`/`0.900` denoise; `0.808` vs. `0.906`/`0.909` noise). With the validation-selected `atp` fallback, it matches them (`0.915` denoise / `0.912` noise).
- **RL is marked unresolved (no RL claims made):** Unregularized REINFORCE collapsed probed recall (`0.000–0.014`) due to near-uniform imitation logits (`entropy = 5.048/5.050`, `max_p = 0.009`).
- **Even in a post-hoc hard-task, tight-budget slice (`B = 2%–5%`, `AtP R@10 < 0.85`), non-adaptive `GBR` beats both `AtP` (`+0.06–0.11`) and `ctrl_im_only` (`+0.06–0.12`).**

---

## 1. Key Quantitative Results

1. **Multi-model held-out evaluation (`gpt-neo-125M` × `test` families, `B = 20%`, `n = 7`):**
   - Fixed `random` baseline: `R@10 = 0.203 ± 0.031` denoise (expected `31/156 = 0.199`).
   - `atp`: `R@10 = 0.880` denoise / `0.911` noise (LOO ceiling: `0.889` / `0.893`).
   - `gbr`: `R@10 = 0.883` denoise / `0.906` noise.
   - `ctrl_im_only` (`atp` fallback): `R@10 = 0.877` (`Sp = 0.895`) denoise / `0.883` (`Sp = 0.896`) noise.
2. **Preregistered larger-model check (`pythia-410m`, `408` comps, `3` tasks × `3` batches, `denoise`, descriptive only):**
   - Mean LOO noise-floor ceiling (`k=10`): **`0.767`**.
   - `atp` (`1.9%` overhead), `ig_atp` (`7.1%`), `gbr` (`1.9%`), and `ctrl_im_only` with `atp` fallback (`3.5%`) all achieved **`R@10 = 0.767` (`probed = 1.000`)**.
   - `random` (fixed): `R@10 = 0.191`.
3. **Compute accounting flips `IG-AtP` vs. `AtP`:** Across all 4 Stage 0b models and `pythia-410m`, `IG-AtP (5 steps)` loses to single-shot `AtP` on `AUC (layer-steps)` once its `7%–31%` overhead is included.
4. **Faithfulness & IOI Edge Graph (`gpt2-small`, `k = 10 / 156`):**
   - On `ioi` and `greater_than`, `ctrl_im_only` top-10 retains `+0.913` / `+1.003` and destroys `+1.038` / `+0.984`.
   - On `induction` (which **is** in the training split), `ctrl_im_only` retains `+0.646` / destroys `+0.530` vs. `atp` `+0.943` / `+0.969` because it missed `L0_MLP` (`+0.952`, `8/10` overlap).
   - IOI top-8 edge graph (`|w| >= 0.05`): **`6 / 21`** forward edges (density **`0.286`**, max `|w| = 0.2255`) vs. random-8 null **`0 / 26`** (density **`0.000`**, max `|w| = 0.0018`). Output-stage heads match Wang et al. (2022, ICLR 2023).
5. **Clean imitation-only ablations (`pythia-160m` `val`, `denoise`, `B = 20%`):** `im_default` (`0.909`, `AUC_ls = 0.862`), `im_no_atp` (`0.886`, **`AUC_ls = 0.869`** — zero backward overhead!), `im_no_history` (`0.891`), `im_size_tiny` (`0.871`), `im_size_large` (`0.871`), `im_half_tasks` (`0.903`).
6. **Zero-shot `Qwen/Qwen2.5-3B-Instruct` slice (Colab T4):** `13.7s / episode` (~4× slower than an entire exhaustive sweep on T4) with a `25.1%` invalid/duplicate fallback rate.

---

## 2. Related Work

- Wang et al. (2022, ICLR 2023), *Interpretability in the Wild* (IOI circuit in GPT-2 small).
- Nanda (2023), *Attribution Patching*; Kramár et al. (2024), *AtP\**; Hanna et al. (2024), *EAP-IG*.
- Conmy et al. (2023), *ACDC* (recursive edge pruning).
- Todd et al. (2024), *Function Vectors* (antonym pair-contrast formulation).

---

## 3. Limitations & Future Work

- **RL unresolved:** No claim is made about RL fine-tuning.
- **Node discovery is already cheap:** Because single-shot `AtP` costs `1.9%–4.7%` layer-steps at `156–408` components and already reaches the noise floor, the real opportunity for adaptive learned controllers is **edge discovery (`O(N^2)` path patching)** or **multi-component circuit editing**, where first-order scores break down.
- **Full audit trail:** See [`reports/PHASE_3_REPORT.md`](PHASE_3_REPORT.md) for the changelog, preserved pre-fix tables, exact component lists, noise ceilings, clean ablations, and post-hoc analysis.
