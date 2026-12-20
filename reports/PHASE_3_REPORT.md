# Phase 3 Report — Follow-Up Verification, Held-Out Evaluation & `pythia-410m` Test

**Date:** 2026-12-21  
**Branch:** `stage-0a`  
**Rules enforced:** Zero tuning or checkpoint selection on held-out families (`test`) or `EleutherAI/gpt-neo-125M`; no thresholds relaxed; post-hoc analyses explicitly labelled; RL marked **unresolved** with no RL claims.

---

## Changelog (What Changed Since `df8c4cc` and Why)

| Item | Old Behavior | Change | Why |
|---|---|---|---|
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

Preregistration: [`reports/PREREGISTRATION_large_model.md`](PREREGISTRATION_large_model.md) (commit `1096f60`). Run on Colab T4 in `float32` (`3` tasks × `3` batches, `denoise` only, `B = 20% = 82` probes). **Descriptive statistics only (`n = 3 < 7`, no significance claims).**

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

| Variant | Params | `R@10` (`effect_head`) | `R@10` (probed) | `AUC_ls` (`effect_head`) |
|---|---:|---:|---:|---:|
| `im_default` | `68,162` | **`0.909`** | **`0.969`** | `0.862` |
| **`im_no_atp`** | `68,162` | `0.886` | `0.940` | **`0.869`** |
| `im_no_history` | `68,162` | `0.891` | `0.951` | `0.858` |
| `im_size_tiny` | `17,698` | `0.871` | `0.949` | `0.846` |
| `im_size_large` | `226,178` | `0.871` | `0.934` | `0.856` |
| `im_half_tasks` | `68,162` | `0.903` | `0.954` | `0.829` |

*Notable observation:* `im_no_atp` eliminates the AtP backward-pass overhead (`0.7%` vs `4.9%` ls) and edges `im_default` on `AUC_ls` (`0.869` vs `0.862`), though `im_default` leads on `R@10` (`0.909` vs `0.886`).

---

## D11. POST-HOC Exploratory Analysis (`B = 2%, 5%`, `k = 3, 5`, stratified by AtP accuracy, `denoise`)

> **POST-HOC:** Not preregistered. Exploratory only across `val` + `test` buckets.

| Stratum (`n` pairs) | Budget / `k` | `random` | `atp` | `gbr` | `ctrl_im_only` (`atp` fb) |
|---|---|---:|---:|---:|---:|
| **Hard (`AtP R@10 < 0.85`, `n=10`)** | `B=2%, k=3` | `0.027` | `0.800` | **`0.913`** | `0.793` |
| Hard (`n=10`) | `B=2%, k=5` | `0.032` | `0.744` | **`0.800`** | `0.744` |
| Hard (`n=10`) | `B=5%, k=3` | `0.060` | `0.827` | **`0.927`** | `0.807` |
| Hard (`n=10`) | `B=5%, k=5` | `0.076` | `0.768` | **`0.868`** | `0.764` |
| **Easy (`AtP R@10 >= 0.85`, `n=33`)** | `B=2%, k=3` | `0.018` | `0.782` | **`0.855`** | `0.780` |
| Easy (`n=33`) | `B=2%, k=5` | `0.025` | `0.813` | **`0.853`** | `0.823` |
| Easy (`n=33`) | `B=5%, k=3` | `0.028` | `0.911` | **`0.925`** | `0.851` |
| Easy (`n=33`) | `B=5%, k=5` | `0.036` | `0.902` | **`0.931`** | `0.857` |

**Even in the hardest post-hoc stratum (`AtP R@10 < 0.85`, `B = 2%–5%`), non-adaptive `GBR` dominates `AtP` and `ctrl_im_only`.**
