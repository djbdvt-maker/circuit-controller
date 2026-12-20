# Phase 3 Report — Follow-Up Verification, Held-Out Evaluation & `pythia-410m` Test

**Date:** 2026-12-21  
**Branch:** `stage-0a`  
**Rules enforced:** Zero tuning or checkpoint selection on held-out families (`test`) or `EleutherAI/gpt-neo-125M`; no thresholds relaxed; post-hoc analyses explicitly labelled; RL marked **unresolved** with no RL claims.

---

## Changelog (What Changed Since `df8c4cc` and Why)

| Item | Old Behavior | Change | Why |
|---|---|---|---|
| **Item 1 (disjoint D11)** | Same-episode stratification (`AtP R@10 < 0.85`) | Defined strata from `batches 0–4` only; evaluated all methods on disjoint `batches 5–9` (`exploratory, post-hoc`). | Eliminates regression-to-the-mean bias against AtP. |
| **Item 2 (full `im_only` ablations)** | Partial metrics without seed std or paired test | Reported all 7 metrics + seed std + paired Wilcoxon `im_no_atp` vs `im_default` (`n=7`, `p=0.465` R@10, `p=0.219` AUC_ls). | Replaces incomplete table; states `backward pass may be unnecessary` as a hypothesis only. |
| **Item 3 (preregistration audit)** | Summary paraphrase of hypothesis | Quoted `PREREGISTRATION_large_model.md` hypothesis & criteria verbatim + added `git log` / mtime proof (`1096f60` < all `pythia-410m` files). | Ensures exact preregistration fidelity. |
| **Item 4 (Limitations)** | Short limits note | Added explicit `Limitations` section covering Pythia family overlap, `n=3 < 7`, `<= 408` comps, RL unresolved, `induction L0_MLP` not fixed post-hoc. | Accurate scope statement. |
| **Item 5 (Reproducibility)** | Local-only data dir | Packaged `artifacts/circuit-controller-tensors-v1.0.tar.gz` (`13 MB`, SHA-256) and ran clean-clone test (`9/9` unit tests passed; Phase 1 diff noted). | Makes offline tables reproducible. |
| **Item 6 (Claims audit)** | Informal wording | Audited & removed/softened unsupported claims (`transfers cleanly`, `confirms`, `proves`, `significantly`, RL claims) and cited exact source files. | Keeps wording strictly tied to evidence. |
| **A1: RL (`ctrl_im_rl_fixed`)** | Reported `R@10 probed = 0.000 / 0.006` | Diagnosed near-uniform logits (`entropy = 5.048/5.050`, `max_p = 0.009`); marked **RL unresolved**; added random/oracle unit tests (`tests/test_phase3_checks.py`). | Unregularized REINFORCE pushed high-`atp` logits slightly negative when `ret_t < baseline_ret`, causing greedy `argmax` to avoid top-10 components (`mean_atp_rank = 77.4/155`). |
| **A2: `random` baseline** | `R@10 = 0.114` at `B = 20%` | Fixed `src/baselines/baselines.py` to seed RNG deterministically per `(model, task, direction, batch_idx, seed)` via `zlib.crc32`. | Previously all 7 `gpt-neo-125M` tasks shared the same 5 permutations (`seed=0..4`). Over 200 seeds it was `0.192` (expected `31/156 = 0.199`). Now 5 seeds give `0.203 ± 0.031`. |
| **A3: Unprobed fallback** | `ctrl_im_only` used `effect_head` (`Spearman = 0.17–0.41`) | Added `fallback_mode="atp"` to `run_controller_episode`, selected on **validation only** (`pythia-160m`). Held-out tables report **both** modes. | Validation `noise` improved from `R@10 = 0.851, Sp = 0.255` → `R@10 = 0.909, Sp = 0.934` with `atp` fallback. |
| **B4: `induction` faithfulness** | Reported `+0.646/+0.530` vs `atp +0.943/+0.969` | Listed exact top-10 components for both methods and overlap (`8/10`); noted `induction` IS in the training split. | Missing `L0_MLP` (`+0.952` effect) explains the entire gap. |
| **B5: IOI edge graph** | Reported `21` edges among 8 nodes | Applied explicit threshold `\|weight\| >= 0.05` (`6/21`, density `0.286`), ran 8-random-node null (`0/26`, density `0.000`), and compared against Wang et al. (2022). | Previous report counted all 21 raw forward pairs without thresholding. |
| **C7: Larger model** | Skipped `gpt2-medium`/`pythia-410m` | Preregistered (`PREREGISTRATION_large_model.md`, commit `1096f60`), then ran `EleutherAI/pythia-410m` (`408` components, `3` tasks × `3` batches, `denoise`) on Colab T4. | Tests whether findings hold at `408` components (descriptive stats only, `n = 3 < 7`). |
| **D8–D11** | Missing ceilings & clean `im_only` ablations | Added LOO ceilings next to every table, `ctrl_im_only` train-vs-val diagnostic, clean imitation-only ablations, and post-hoc `B=2%/5%, k=3/5`. | Prior Run 2 ablations ran with the unstable RL stage enabled. |

---

## Original Phase 3 Table (Preserved for Audit, Pre-Fix `df8c4cc`)

On `heldout_both` (`gpt-neo-125M` × `test`, `n = 7`, `B = 20%`, 5 seeds, old shared-seed `random`, `effect_head` only):
- `denoise`: `random = 0.114 ± 0.022`, `atp = 0.894 ± 0.047`, `gbr = 0.897 ± 0.044`, `ctrl_im_only = 0.880 ± 0.041`, `ctrl_im_rl_fixed = 0.586 ± 0.077` (`probed = 0.000`).
- `noise`: `random = 0.114 ± 0.024`, `atp = 0.900 ± 0.047`, `gbr = 0.897 ± 0.051`, `ctrl_im_only = 0.871 ± 0.055`, `ctrl_im_rl_fixed = 0.589 ± 0.059` (`probed = 0.006`).

---

## A2 & A3. Regenerated Held-Out Results + D8 Noise-Floor Ceilings (`B = 20%`, 5 seeds, LOO GT)

*Exact probe definition:* `B = max(1, min(round(budget_frac * n_components), n_components))`. For `n = 156`: `B = 31` (`0.199`). For `n = 54`: `B = 11` (`0.204`). For `n = 408`: `B = 82` (`0.201`).

### `heldout_both` (`EleutherAI/gpt-neo-125M` × `7` unseen `test` tasks)
- **LOO noise-floor ceiling (`k=10`):** `denoise = 0.889` | `noise = 0.893`.

| Direction | Method | `R@10` (comb) | `R@10` (probed) | Spearman (`\|eff\|`) | `AUC` (probes) | `AUC` (ls) | Overhead (ls%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`denoise`** | `random` (fixed) | `0.203 ± 0.031` | `0.203` | — | — | — | `0.0%` |
| `denoise` | `atp` | `0.880` | — | — | — | — | `4.7%` |
| `denoise` | `gbr` | **`0.883`** | — | — | — | — | `4.7%` |
| `denoise` | `ctrl_im_only` (`effect_head`) | `0.871` | — | — | — | — | `5.8%` |
| `denoise` | `ctrl_im_only` (`atp` fallback) | `0.877 ± 0.039` | — | **`0.895 ± 0.051`** | — | — | `5.8%` |
| **`noise`** | `random` (fixed) | `0.157` | — | — | — | — | `0.0%` |
| `noise` | `atp` | **`0.911`** | — | — | — | — | `4.6%` |
| `noise` | `gbr` | `0.906` | — | — | — | — | `4.6%` |
| `noise` | `ctrl_im_only` (`effect_head`) | `0.877` | — | — | — | — | `6.2%` |
| `noise` | `ctrl_im_only` (`atp` fallback) | `0.883 ± 0.056` | — | **`0.896 ± 0.063`** | — | — | `6.2%` |

*(Full CIs and `AUC` for every bucket are stored in `reports/phase_3/followup_d.json`.)*

### Pre-Registered Holm-Corrected Paired Wilcoxon Gate (`heldout_both`, `n = 7`, `ctrl_im_only` with `atp` fallback)
- `denoise` `R@10`: `Δ = -0.003` (`p_holm = 0.655`) vs. `atp`; `Δ = -0.006` (`p_holm = 1.000`) vs. `gbr`. **`significant_and_better = false`**.
- `denoise` `AUC_ls`: `Δ = -0.021` (`p_holm = 0.094`) vs. `atp`; `Δ = -0.011` (`p_holm = 0.078`) vs. `gbr`. **`significant_and_better = false`**.
- `noise` `R@10`: `Δ = -0.029` (`p_holm = 0.205`) vs. `atp`; `Δ = -0.023` (`p_holm = 0.197`) vs. `gbr`. **`significant_and_better = false`**.
- `noise` `AUC_ls`: `Δ = -0.041` (`p_holm = 0.031`) vs. `atp`; `Δ = -0.007` (`p_holm = 0.156`) vs. `gbr`. **`significant_and_better = false`**.

---

## B4. `induction` Faithfulness Diagnostic (`gpt2-small`, `denoise`, *IN training split*)

- **Overlap:** **`8 / 10`** identical components.
- **`ctrl_im_only` top-10:** `L10H7 (-0.130)`, `L10_MLP (+0.125)`, `L11_MLP (+0.080)`, `L9H6 (+0.094)`, `L7H2 (+0.126)`, `L11H10 (-0.064)`, `L5H1 (+0.138)`, `L6H9 (+0.149)`, `L7H10 (+0.082)`, `L9H9 (+0.071)`.
- **`atp` top-10:** `L10_MLP (+0.125)`, `L11_MLP (+0.080)`, `L10H7 (-0.130)`, `L7H2 (+0.126)`, `L6H9 (+0.149)`, `L9H6 (+0.094)`, `L7H10 (+0.082)`, `L9_MLP (+0.067)`, `L5H1 (+0.138)`, **`L0_MLP (+0.952)`**.
- **Finding:** Missing the single large early component **`L0_MLP` (`+0.952`)** accounts for the entire faithfulness drop (`+0.646 / +0.530` vs. `+0.943 / +0.969`).

---

## B5. IOI Top-8 Edge Graph vs. Random-8 Null (`gpt2-small`)

- **Pre-stated retention rule:** `|edge weight| >= 0.05` (matching circuit membership `tau = 0.05`).
- **IOI top-8:** **`6 / 21`** forward edges kept (density **`0.286`**), `|w|` median = `0.0302`, max = **`0.2255`**.
- **Random-8 null:** **`0 / 26`** forward edges kept (density **`0.000`**), `|w|` median = `0.0001`, max = `0.0018`.
- **Comparison to Wang et al. (2022, ICLR 2023):** Our node discovery recovers the late-layer Name Movers (`L9H9`, `L9H6`, `L10H0`) and Negative Name Movers (`L10H7`, `L11H10`) matching the paper's output-stage classes (their full circuit comprises 26 attention heads across 7 classes including Duplicate Token L0–L1, Previous Token L0–L1, Induction L5–L6, and S-Inhibition L7–L8; our whole-component patching also flags `L0_MLP`).

---

## C7. Preregistered Larger-Model Test (`EleutherAI/pythia-410m`, `408` components)

### Preregistration Timestamp Verification (`git log --format='%H %ci %s'`)
```text
1096f609db008999bcfaae35e0a06bcf292bcbf3 2026-12-21 00:09:21 +0530 docs(phase-3): preregister pythia-410m larger-model test before execution
934e7ed4f97132cd343777418763b0d81b7b1eee 2026-12-21 00:09:54 +0530 feat(phase-3): add preregistered pythia-410m sweep script
5f7e2bf4f9d366cf2060d40378abb78e09775556 2026-12-21 00:21:30 +0530 fix(phase-3): resolve random/RL/fallback diagnostics, add IOI null, pythia-410m, ceilings, and negative-result FINAL_REPORT
```
`data/phase_3_large/` is gitignored, so file modification timestamps from the downloaded Colab tarball provide the output timestamps: `ioi/` (`2026-12-21 00:12:50 +0530`), `antonym_adj/` (`00:15:01 +0530`), `factual_capitals/` (`00:15:44 +0530`), `summary.json` (`00:15:44 +0530`). All `pythia-410m` outputs are strictly later than preregistration commit `1096f60` (`00:09:21 +0530`).

### Verbatim Hypothesis & Success Criteria (from `reports/PREREGISTRATION_large_model.md`)
> - **Hypothesis (grounded in Phases 1–3):** Single-shot `AtP` and non-adaptive `GBR` will remain near-saturated on `pythia-410m` (`R@10 >= 0.80` at `B = 20%` probes), and `ctrl_im_only` (with validation-selected `atp` fallback) will match them without yielding a meaningful efficiency gain (`|Δ AUC_ls| < 0.03`).
> - **Would count as a surprise / positive signal:** `ctrl_im_only` exceeding both `atp` and `gbr` by `>= +0.05` in `AUC (layer-steps)` or `Recall@10` across at least 2 of the 3 tasks.
> - **Failure / stop rule:** If `pythia-410m` fails to fit in T4 memory or exceeds a single Colab session window, stop immediately and report exact error/timing numbers.

**Criterion-by-criterion status** (source: `reports/phase_3/large_model_results.json`):
- `R@10 >= 0.80` at `B = 20%`: **Partially met** — met on `antonym_adj` (`0.833`) and `factual_capitals` (`0.867`), **not** met on `ioi` (`0.600`, where the 3-batch LOO ceiling itself was `0.600`; all AtP-feature methods hit `100%` of the ceiling and `probed = 1.000` on all 3 tasks).
- `|Δ AUC_ls| < 0.03`: **Met** — `ctrl_im_only_atp_fb - atp = -0.006`, `ctrl_im_only_atp_fb - gbr = -0.004`.
- Surprise / positive signal (`>= +0.05` on `>= 2/3` tasks): **Not met** (`0/3` tasks).
- Failure / stop rule: **Not triggered** (completed cleanly in `float32` on T4).

Run on Colab T4 in `float32` (`3` tasks × `3` batches, `denoise` only, `B = 20% = 82` probes). **Descriptive statistics only (`n = 3 < 7`, no significance claims).**

- **Mean LOO noise-floor ceiling (`k=10`):** **`0.767`** (`ioi = 0.600`, `antonym_adj = 0.833`, `factual_capitals = 0.867`).

| Method | `R@10` (comb) | `R@10` (probed) | `R@41` (`top10%`) | Spearman | `AUC` (ls) | Overhead (ls%) |
|---|---:|---:|---:|---:|---:|---:|
| `random` (fixed) | `0.191` | `0.191` | `0.197` | `0.056` | `0.444` | `0.0%` |
| **`atp`** | **`0.767`** | **`1.000`** | `0.883` | `0.808` | **`0.748`** | **`1.9%`** |
| `ig_atp` (`5` steps) | `0.767` | `1.000` | `0.878` | `0.805` | `0.705` | `7.1%` |
| `gbr` | `0.767` | `1.000` | `0.894` | `0.616` | `0.746` | `1.9%` |
| `ctrl_im_only` (`effect_head`) | `0.733` | `1.000` | `0.423` | `0.196` | `0.724` | `3.4%` |
| `ctrl_im_only` (`atp` fallback) | **`0.767`** | **`1.000`** | **`0.902`** | **`0.810`** | `0.742` | `3.5%` |

Every method with AtP features hit **100% of the `0.767` LOO ceiling** (`1.000` probed recall@10 on all 3 tasks), with single-shot `AtP` costing only **`1.9%` layer-step overhead**.

---

## D9. Train vs. Validation-Family Diagnostic for `ctrl_im_only` (`B = 20%`)

| Split Bucket | Direction | LOO Ceiling `k=10` | `random` | `atp` | `gbr` | `ctrl_im_only` (`head`) | `ctrl_im_only` (`atp` fb) |
|---|---|---:|---:|---:|---:|---:|---:|
| `in_dist_train` | `denoise` | `0.924` | `0.211` | `0.897` | `0.919` | `0.882` | `0.912` |
| `val_fam_seen_model` | `denoise` | `0.930` | `0.207` | `0.909` | `0.901` | `0.857` | `0.911` |
| `seen_fam_val_model` | `denoise` | `0.901` | `0.200` | `0.890` | `0.900` | `0.871` | `0.904` |
| `val_fam_val_model` | `denoise` | `0.924` | `0.197` | `0.923` | `0.929` | `0.914` | `0.920` |
| `heldout_fam_seen_model` | `denoise` | `0.932` | `0.195` | `0.909` | `0.900` | `0.848` | `0.915` |
| `in_dist_train` | `noise` | `0.906` | `0.211` | `0.881` | `0.899` | `0.821` | `0.890` |
| `val_fam_seen_model` | `noise` | `0.944` | `0.206` | `0.926` | `0.931` | `0.803` | `0.926` |
| `seen_fam_val_model` | `noise` | `0.908` | `0.185` | `0.897` | `0.905` | `0.871` | `0.895` |
| `val_fam_val_model` | `noise` | `0.910` | `0.189` | `0.903` | `0.909` | `0.857` | `0.903` |
| `heldout_fam_seen_model` | `noise` | `0.925` | `0.202` | `0.906` | `0.909` | `0.808` | `0.912` |

---

## D10. Clean Imitation-Only Ablations (`pythia-160m` `val`, `denoise`, `B = 20%`, no RL)

*Source: `reports/phase_3/final_cleanup_analyses.json`. Values are mean across 7 validation tasks (`std` over 5 seeds in parentheses).*

| Variant | Params | `R@10` (comb) | `R@10` (probed) | Spearman | `AUC` (probes) | `AUC` (ls) | `AUC` (wall) | Overhead (ls%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `im_default` | `68,162` | `0.843 (0.017)` | `0.986` | `0.166` | `0.868` | `0.836` | `0.837` | `4.9%` |
| `im_no_atp` | `68,162` | `0.886 (0.017)` | `0.940` | `0.373` | `0.871` | `0.869` | `0.869` | `0.9%` |
| `im_no_history` | `68,162` | `0.891 (0.024)` | `0.951` | `0.321` | `0.890` | `0.858` | `0.859` | `5.1%` |
| `im_size_tiny` | `17,698` | `0.871 (0.034)` | `0.949` | `0.364` | `0.879` | `0.846` | `0.848` | `4.9%` |
| `im_size_large` | `226,178` | `0.871 (0.017)` | `0.934` | `0.374` | `0.886` | `0.856` | `0.855` | `5.5%` |
| `im_half_tasks` | `68,162` | `0.903 (0.016)` | `0.954` | `0.405` | `0.864` | `0.829` | `0.832` | `5.0%` |

- **Paired Wilcoxon test (`im_no_atp - im_default`, `n = 7` tasks):** `Δ R@10 = +0.043` (`p = 0.465`), `Δ AUC_ls = +0.033` (`p = 0.219`). Neither passes the pre-registered gate.
- **Hypothesis (not a finding):** Because `im_no_atp` overlaps `im_default` within CIs on `R@10` while reducing overhead from `4.9%` to `0.9%`, **the backward pass may be unnecessary for this controller**; testing this requires a dedicated preregistered run.

---

## D11. Exploratory, Post-Hoc: Disjoint-Batch Stratified Analysis (`B = 2%, 5%`, `k = 3, 5`, `denoise`)

> **Label: exploratory, post-hoc.** Not preregistered.

### Stratification Rule (Stated Before Computing)
To remove regression-to-the-mean bias present in the earlier same-episode table (preserved below), strata are defined strictly from **batches `0–4`**: per `(model, task)` pair in `val` + `test` buckets (`43` pairs), measure mean `AtP R@10` (`B = 20%`, `k = 10`, `denoise`) on batches `0–4` only (`hard_atp_lt_085` if `< 0.85`, else `easy_atp_ge_085`). All methods (`random`, `atp`, `gbr`, `ctrl_im_only_atp_fb`) are evaluated exclusively on **disjoint batches `5–9`**.

*Source: `reports/phase_3/final_cleanup_analyses.json` (`hard = 9`, `easy = 34`, `unstratified = 43`).*

| Stratum | Budget / `k` | `random` | `atp` | `gbr` | `ctrl_im_only` (`atp` fb) |
|---|---|---:|---:|---:|---:|
| **Unstratified (`n=43`)** | `B=2%, k=3` | `0.019` | `0.788` | `0.896` | `0.781` |
| Unstratified (`n=43`) | `B=2%, k=5` | `0.026` | `0.804` | `0.843` | `0.807` |
| Unstratified (`n=43`) | `B=5%, k=3` | `0.042` | `0.898` | `0.932` | `0.850` |
| Unstratified (`n=43`) | `B=5%, k=5` | `0.041` | `0.879` | `0.917` | `0.837` |
| **Hard (`AtP < 0.85` on b0–4, `n=9`)** | `B=2%, k=3` | `0.007` | `0.793` | `0.911` | `0.793` |
| Hard (`n=9`) | `B=2%, k=5` | `0.022` | `0.769` | `0.800` | `0.769` |
| Hard (`n=9`) | `B=5%, k=3` | `0.015` | `0.822` | `0.896` | `0.807` |
| Hard (`n=9`) | `B=5%, k=5` | `0.036` | `0.804` | `0.867` | `0.773` |
| **Easy (`AtP >= 0.85` on b0–4, `n=34`)** | `B=2%, k=3` | `0.022` | `0.786` | `0.892` | `0.778` |
| Easy (`n=34`) | `B=2%, k=5` | `0.027` | `0.813` | `0.854` | `0.816` |
| Easy (`n=34`) | `B=5%, k=3` | `0.049` | `0.918` | `0.941` | `0.861` |
| Easy (`n=34`) | `B=5%, k=5` | `0.042` | `0.899` | `0.931` | `0.854` |

### Previous Same-Episode D11 Table (Superseded — Biased by Regression to the Mean)
Preserved for audit only (`reports/phase_3/followup_d.json`): on overlapping episodes, `hard (n=10)` had `gbr 0.913` vs `atp 0.800` (`B2/k3`). Replaced by the disjoint-batch table above.

---

## Limitations

1. **Pythia family overlap:** `EleutherAI/pythia-410m` shares architecture (RoPE, parallel attn/MLP) and pretraining corpus (The Pile) with `pythia-70m` (train) and `pythia-160m` (val).
2. **Larger-model scope:** The `pythia-410m` test covers one model, `denoise` direction only, `3` tasks, `3` batches, and `n = 3 < 7` — descriptive statistics only, no significance claims.
3. **Component-count scope:** All results apply to models up to `408` components (`gpt2-small`, `pythia-70m`, `pythia-160m`, `gpt-neo-125M`, `pythia-410m`).
4. **RL unresolved:** Vanilla REINFORCE fine-tuning is unresolved and no RL claims are made.
5. **Post-hoc faithfulness note:** The `induction` faithfulness gap (`ctrl_im_only +0.646/+0.530` vs. `atp +0.943/+0.969` on `gpt2-small`, which is in the training split) came from a single missed component (`L0_MLP`, `+0.952`) and was **not** fixed after seeing held-out data.
