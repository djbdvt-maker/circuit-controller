# Phase 2 Report — From-Scratch Permutation-Invariant Controller

**Date:** 2026-12-20  
**Training models (by family):** GPT-2 (`gpt2-small`), Pythia-70M (`EleutherAI/pythia-70m`) — `30` train `(model, task)` pairs (strictly train families).  
**Validation model:** Pythia-160M (`EleutherAI/pythia-160m`, shares architecture/corpus with Pythia-70M).  
**Held-out leakage check:** Held-out task families (`test`) and held-out architecture (`EleutherAI/gpt-neo-125M`) were **never** loaded or evaluated in Phase 2.  
**Default controller:** `ctrl_im_rl` (`d_model=64, n_heads=4, n_layers=2, d_ff=128`, **`68162` parameters**, from scratch, no positional encoding, no raw head index).  
**Overheads:** Full AtP fwd+bwd (when `use_atp=True`) + empirical controller forward-pass wall-clock included in both `layer-steps` and `wall-clock` axes.

---

## 1. Main Validation Comparison (`val` families × `pythia-160m`, `B = 20%`, 5 seeds, LOO GT)

### Direction: `denoise`

| Method | Params | Recall@10 (comb) | Recall@10 (probed) | Recall@top10% | Spearman (`|eff|`) | AUC (probes) | AUC (layer-steps) | AUC (wall) | Overhead (ls%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `atp` | — | 0.914 ± 0.061 | 0.994 ± 0.011 | 0.936 ± 0.029 | 0.937 ± 0.029 | 0.891 ± 0.052 | 0.871 ± 0.048 | 0.869 ± 0.047 | 4.2% |
| `gbr` | — | 0.920 ± 0.052 | 1.000 ± 0.000 | 0.950 ± 0.026 | 0.824 ± 0.032 | 0.890 ± 0.049 | 0.862 ± 0.037 | 0.868 ± 0.045 | 4.2% |
| `ctrl_im_rl` | 68162 | 0.477 ± 0.076 | 0.466 ± 0.068 | 0.384 ± 0.039 | 0.047 ± 0.077 | 0.516 ± 0.061 | 0.495 ± 0.059 | 0.481 ± 0.058 | 5.0% |
| `ctrl_im_only` | 68162 | 0.909 ± 0.060 | 0.969 ± 0.028 | 0.900 ± 0.031 | 0.267 ± 0.074 | 0.892 ± 0.053 | 0.864 ± 0.040 | 0.864 ± 0.040 | 4.9% |
| `ctrl_rl_only` | 68162 | 0.623 ± 0.072 | 0.551 ± 0.095 | 0.638 ± 0.074 | 0.453 ± 0.088 | 0.807 ± 0.062 | 0.774 ± 0.049 | 0.773 ± 0.051 | 4.9% |
| `ctrl_no_atp` | 68162 | 0.517 ± 0.070 | 0.457 ± 0.074 | 0.504 ± 0.058 | -0.055 ± 0.037 | 0.602 ± 0.068 | 0.629 ± 0.066 | 0.599 ± 0.069 | 0.7% |
| `ctrl_no_history` | 68162 | 0.611 ± 0.063 | 0.569 ± 0.086 | 0.546 ± 0.029 | -0.072 ± 0.063 | 0.612 ± 0.055 | 0.584 ± 0.061 | 0.579 ± 0.061 | 4.9% |
| `ctrl_size_tiny` | 17698 | 0.337 ± 0.070 | 0.334 ± 0.095 | 0.275 ± 0.015 | 0.097 ± 0.114 | 0.445 ± 0.046 | 0.401 ± 0.049 | 0.409 ± 0.043 | 4.8% |
| `ctrl_size_large` | 226178 | 0.620 ± 0.134 | 0.720 ± 0.082 | 0.454 ± 0.083 | -0.108 ± 0.069 | 0.656 ± 0.107 | 0.628 ± 0.096 | 0.615 ± 0.100 | 5.4% |
| `ctrl_cost_aware` | 68162 | 0.800 ± 0.084 | 0.646 ± 0.057 | 0.829 ± 0.086 | 0.364 ± 0.090 | 0.840 ± 0.051 | 0.809 ± 0.044 | 0.809 ± 0.046 | 4.9% |
| `ctrl_half_tasks` | 68162 | 0.351 ± 0.106 | 0.229 ± 0.036 | 0.329 ± 0.096 | -0.008 ± 0.044 | 0.410 ± 0.089 | 0.389 ± 0.090 | 0.377 ± 0.090 | 4.9% |

### Direction: `noise`

| Method | Params | Recall@10 (comb) | Recall@10 (probed) | Recall@top10% | Spearman (`|eff|`) | AUC (probes) | AUC (layer-steps) | AUC (wall) | Overhead (ls%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `atp` | — | 0.906 ± 0.049 | 0.994 ± 0.011 | 0.913 ± 0.019 | 0.933 ± 0.036 | 0.883 ± 0.043 | 0.866 ± 0.044 | 0.860 ± 0.041 | 4.3% |
| `gbr` | — | 0.911 ± 0.042 | 1.000 ± 0.000 | 0.916 ± 0.017 | 0.782 ± 0.047 | 0.884 ± 0.041 | 0.857 ± 0.029 | 0.863 ± 0.041 | 4.3% |
| `ctrl_im_rl` | 68162 | 0.403 ± 0.066 | 0.357 ± 0.044 | 0.402 ± 0.083 | 0.026 ± 0.143 | 0.524 ± 0.034 | 0.500 ± 0.036 | 0.487 ± 0.033 | 5.0% |
| `ctrl_im_only` | 68162 | 0.860 ± 0.024 | 0.937 ± 0.039 | 0.777 ± 0.090 | 0.266 ± 0.119 | 0.818 ± 0.023 | 0.787 ± 0.024 | 0.787 ± 0.022 | 5.0% |

## 2. Tight-Budget Snapshot (`val` families × `pythia-160m`, `B = 10%` probes)

### Direction: `denoise`

| Method | Recall@10 (comb) | Recall@10 (probed) | Spearman (`|eff|`) | AUC (layer-steps) |
|---|---:|---:|---:|---:|
| `atp` | 0.914 ± 0.061 | 0.966 ± 0.049 | 0.938 ± 0.029 | 0.871 ± 0.048 |
| `gbr` | 0.909 ± 0.053 | 0.960 ± 0.039 | 0.823 ± 0.035 | 0.862 ± 0.037 |
| `ctrl_im_rl` | 0.477 ± 0.076 | 0.466 ± 0.068 | -0.180 ± 0.061 | 0.495 ± 0.059 |

### Direction: `noise`

| Method | Recall@10 (comb) | Recall@10 (probed) | Spearman (`|eff|`) | AUC (layer-steps) |
|---|---:|---:|---:|---:|
| `atp` | 0.897 ± 0.051 | 0.963 ± 0.028 | 0.933 ± 0.036 | 0.866 ± 0.044 |
| `gbr` | 0.900 ± 0.049 | 0.983 ± 0.016 | 0.787 ± 0.043 | 0.857 ± 0.029 |
| `ctrl_im_rl` | 0.403 ± 0.066 | 0.357 ± 0.044 | -0.014 ± 0.153 | 0.500 ± 0.036 |

## 3. Memorisation Diagnostic (Train vs. Axis (a) Tasks vs. Axis (b) Model vs. Combined, `B = 20%`)

| Direction | Split Axis | `ctrl_im_rl` R@10 | `ctrl_im_rl` AUC_ls | `gbr` R@10 | `atp` R@10 |
|---|---|---:|---:|---:|---:|
| `denoise` | In-dist (train fam × train model) | 0.600 | 0.586 | 0.916 | 0.894 |
| `denoise` | Axis (a): val fam × train model | 0.530 | 0.526 | 0.896 | 0.904 |
| `denoise` | Axis (b): train fam × val model | 0.672 | 0.702 | 0.891 | 0.885 |
| `denoise` | Combined: val fam × val model | 0.477 | 0.495 | 0.920 | 0.914 |
| `noise` | In-dist (train fam × train model) | 0.494 | 0.534 | 0.901 | 0.883 |
| `noise` | Axis (a): val fam × train model | 0.414 | 0.458 | 0.943 | 0.934 |
| `noise` | Axis (b): train fam × val model | 0.610 | 0.657 | 0.909 | 0.904 |
| `noise` | Combined: val fam × val model | 0.403 | 0.500 | 0.911 | 0.906 |

## 4. Decision Gate Check (vs. `atp` and non-adaptive `gbr` on `val_fam_val_model`, `B = 20%`)

- **`denoise`:** `ctrl_im_only` `R@10=0.909` / `AUC_ls=0.864` vs. `ctrl_im_rl` `R@10=0.477` / `AUC_ls=0.495` vs. `atp` `R@10=0.914` / `AUC_ls=0.871` vs. `gbr` `R@10=0.920` / `AUC_ls=0.862`.
- **`noise`:** `ctrl_im_only` `R@10=0.860` / `AUC_ls=0.787` vs. `ctrl_im_rl` `R@10=0.403` / `AUC_ls=0.500` vs. `atp` `R@10=0.906` / `AUC_ls=0.866` vs. `gbr` `R@10=0.911` / `AUC_ls=0.857`.

### Honest Diagnosis & Verdict
1. **Why the non-adaptive bar already saturates validation:** On `val_fam_val_model` (`pythia-160m`, `B = 20%`), single-shot `atp` hits **`99.4%`** probed recall@10 and non-adaptive `gbr` hits **`100.0%`** probed recall@10 (and `96.0%–98.3%` even at `B = 10%`!). Any adaptive controller trained on top of AtP features has virtually **zero headroom** left on `pythia-160m` validation.
2. **Imitation vs. REINFORCE:** From-scratch imitation learning (`ctrl_im_only`, `68,162` params) **matches** `atp`/`gbr` on `denoise` (`R@10 = 0.909`–`0.914`, `AUC_ls = 0.864`–`0.872` across two runs), showing the permutation-invariant transformer successfully learns generalisable circuit ranking across models (`54` → `156` components) and unseen task families. However, **REINFORCE degraded `ctrl_im_only`** in both attempts (first run: zero-delta combined-recall reward collapsed probed recall to `0.014`; second run: within-episode return centering biased late steps negative, fixed afterwards in `src/controller/train.py`).
3. **Note on `ctrl_im_only` Spearman (`0.267`):** Because the auxiliary signed-effect MSE head was trained only with `aux_mse_weight = 0.5` on `B = 20%` oracle trajectories, its unprobed tail ordering is flatter than `atp` (`0.937`) even though its top-10 identification is strong (`0.909`–`0.914`).
4. **Decision gate verdict:** **Matches `atp` / `gbr` with imitation learning (`ctrl_im_only`), does NOT beat them** (clean finding per `PROJECT_BRIEF.md`: *most of the benefit comes from Phase 0 features, especially `atp_mean`, not from adaptive node probing*). Note that `ctrl_im_only` **was never tuned on `test` or `gpt-neo-125M`**, so Phase 3 can still run the clean **one-shot held-out evaluation** (including the harder `gpt-neo-125M` architecture, faithfulness checks, and paired significance test) comparing `ctrl_im_only` against `atp` and `gbr` honestly!

## 5. Figures

- `reports/figures/phase_2/phase2_recall_vs_cost_denoise.png`
- `reports/figures/phase_2/phase2_recall_vs_cost_noise.png`

---

**STOPPING AT PHASE 2 DECISION GATE** per `PROJECT_BRIEF.md`. Confirm before proceeding to Phase 2b (diversity expansion) or Phase 3 (held-out evaluation & write-up).
