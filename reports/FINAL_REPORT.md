# Final Report: Attribution Patching Is Near-Saturated for Node Discovery on Models Up to 408 Components; A Learned Adaptive Controller Gives No Gain

**Date:** 2026-12-21  
**Branch:** `stage-0a`  
**Models evaluated:** `gpt2-small` (`156` comps), `EleutherAI/pythia-70m` (`54`), `EleutherAI/pythia-160m` (`156`), held-out `EleutherAI/gpt-neo-125M` (`156`), plus preregistered larger-model check `EleutherAI/pythia-410m` (`408`).  
**Tasks:** 30 parameterised tasks across 12 disjoint families (`115 / 120` usable pairs in Stage 0b; `reports/PHASE_0B_REPORT.md`).

---

## Executive Summary (Negative Result)

We trained a small, from-scratch permutation-invariant transformer controller (`68,162` params, no positional encoding, no raw head index) to adaptively select transformer components (attention heads and MLP blocks) for activation patching.

**Headline:** Attribution patching (`AtP`) is near-saturated for node discovery on models up to `408` components, and a learned adaptive controller gives no gain.

- On the **unseen model (`gpt-neo-125M`) × unseen task families** (`B = 20%`, LOO ceiling `0.889` denoise / `0.893` noise; `reports/phase_3/followup_d.json`), `ctrl_im_only` with the validation-selected `atp` fallback matches `AtP` and `GBR` (`denoise R@10 = 0.877 ± 0.039` vs. `atp 0.880` / `gbr 0.883`; `noise R@10 = 0.883 ± 0.056` vs. `atp 0.911` / `gbr 0.906`; all Holm-corrected paired Wilcoxon comparisons fail to show improvement).
- On **unseen task families with seen models (`heldout_fam_seen_model`)** (`reports/phase_3/followup_d.json`), without the `atp` fallback `ctrl_im_only` trails `AtP`/`GBR` by `~6–10` points of `R@10` (`0.848` vs. `0.909`/`0.900` denoise; `0.808` vs. `0.906`/`0.909` noise). With the validation-selected `atp` fallback, it matches them (`0.915` denoise / `0.912` noise).
- **Preregistered `pythia-410m` check (`408` comps, `3` tasks × `3` batches, `denoise`, descriptive only; `reports/phase_3/large_model_results.json`):** Mean 3-batch LOO ceiling is `0.767`. Single-shot `AtP` (`1.9%` overhead), `IG-AtP` (`7.1%`), `GBR` (`1.9%`), and `ctrl_im_only` with `atp` fallback (`3.5%`) all reach `R@10 = 0.767` (`probed = 1.000`). Fixed `random` gives `0.191`.
- **Exploratory, post-hoc disjoint-batch analysis (`batches 0–4` → strata, `5–9` → eval; `reports/phase_3/final_cleanup_analyses.json`):** Even on disjoint batches (`B = 2%–5%`, `k = 3, 5`), non-adaptive `GBR` exceeds both `AtP` and `ctrl_im_only` across unstratified (`n=43`), hard (`n=9`), and easy (`n=34`) cells.
- **RL unresolved:** Vanilla REINFORCE fine-tuning is unresolved and no RL claims are made.

---

## 1. Key Quantitative Results (With Source Files)

1. **Multi-model held-out evaluation (`gpt-neo-125M` × `test` families, `B = 20%`, `n = 7`; `reports/phase_3/followup_d.json`):**
   - Fixed `random` baseline: `R@10 = 0.203 ± 0.031` denoise (expected `31/156 = 0.199`).
   - `atp`: `R@10 = 0.880` denoise / `0.911` noise (LOO ceiling: `0.889` / `0.893`).
   - `gbr`: `R@10 = 0.883` denoise / `0.906` noise.
   - `ctrl_im_only` (`atp` fallback): `R@10 = 0.877` (`Sp = 0.895`) denoise / `0.883` (`Sp = 0.896`) noise.
2. **Compute accounting (`reports/phase_1/summary.json`, `reports/phase_3/large_model_results.json`):** Across all 4 Stage 0b models and `pythia-410m`, 5-step `IG-AtP` scores lower than single-shot `AtP` on `AUC (layer-steps)` once its `6.5%–30.6%` overhead is included.
3. **Faithfulness & IOI Edge Graph (`gpt2-small`, `k = 10 / 156`; `reports/phase_3/faithfulness.json`, `reports/phase_3/followup_ab.json`):**
   - On `ioi` and `greater_than`, `ctrl_im_only` top-10 retains `+0.913` / `+1.003` and destroys `+1.038` / `+0.984` (`random`: `+0.244/+0.333` and `+0.001/+0.011`).
   - On `induction` (which is in the training split), `ctrl_im_only` retains `+0.646` / destroys `+0.530` vs. `atp` `+0.943` / `+0.969` because it missed `L0_MLP` (`+0.952`, `8/10` overlap).
   - IOI top-8 edge graph (`|w| >= 0.05`): `6 / 21` forward edges (density `0.286`, max `|w| = 0.2255`) vs. random-8 null `0 / 26` (density `0.000`, max `|w| = 0.0018`). Output-stage heads match Wang et al. (2022, ICLR 2023).
4. **Clean imitation-only ablations (`pythia-160m` `val`, `denoise`, `B = 20%`; `reports/phase_3/final_cleanup_analyses.json`):** `im_default` `R@10 = 0.843 (sd=0.017)`, `AUC_ls = 0.836`, overhead `4.9%`; `im_no_atp` `R@10 = 0.886 (sd=0.017)`, `AUC_ls = 0.869`, overhead `0.9%`. Paired Wilcoxon `im_no_atp - im_default` (`n = 7`): `Δ R@10 = +0.043` (`p = 0.465`), `Δ AUC_ls = +0.033` (`p = 0.219`). Hypothesis (not a finding): **the backward pass may be unnecessary for this controller**.
5. **Zero-shot `Qwen/Qwen2.5-3B-Instruct` slice (`reports/phase_1/llm_slice.json`, Colab T4):** `R@10 = 0.933` (prompt pre-filtered to top-20 `|atp_mean|`), `13.7s / episode` (~4× slower than an exhaustive sweep on T4), `25.1%` invalid/duplicate fallback rate (`70/279` steps).

---

## 2. Related Work

- Wang et al. (2022, ICLR 2023), *Interpretability in the Wild* (IOI circuit in GPT-2 small).
- Nanda (2023), *Attribution Patching*; Kramár et al. (2024), *AtP\**; Hanna et al. (2024), *EAP-IG*.
- Conmy et al. (2023), *ACDC* (recursive edge pruning).
- Todd et al. (2024), *Function Vectors* (antonym pair-contrast formulation).

---

## 3. Limitations

1. **Pythia family overlap:** `EleutherAI/pythia-410m` is in the same family (architecture and pretraining corpus, The Pile) as `pythia-70m` (train) and `pythia-160m` (val).
2. **Larger-model scope:** The `pythia-410m` check covers one model, `denoise` direction only, `3` tasks, `3` batches, and `n = 3 < 7` — descriptive statistics only, no hypothesis tests.
3. **Model size scope:** All results are for models up to `408` components (`gpt2-small`, `pythia-70m`, `pythia-160m`, `gpt-neo-125M`, `pythia-410m`).
4. **RL unresolved:** Vanilla REINFORCE fine-tuning is unresolved; this report makes no RL claims.
5. **Post-hoc faithfulness note:** The `induction` faithfulness gap comes from a single missed component (`L0_MLP`, `+0.952`) and was **not** fixed after seeing held-out data.
6. **Future work:** Because single-shot `AtP` costs `1.9%–4.7%` layer-steps at `156–408` components and approaches the noise ceiling, adaptive learned controllers are better suited to **edge discovery (`O(N^2)` path patching)** or **multi-component circuit editing**, where first-order scores break down.

Full audit trail, changelog, preserved pre-fix tables, preregistration verification, and clean ablations: [`reports/PHASE_3_REPORT.md`](PHASE_3_REPORT.md).
