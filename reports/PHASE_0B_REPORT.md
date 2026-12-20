# Phase 0b Report — Scale-Out Task Library & Multi-Model Ground Truth

**Date:** 2026-12-20  
**Branch:** `stage-0a`  
**Hardware:** Colab Tesla T4 (`15360 MiB`), `float32`, `transformer-lens==2.15.0`, `transformers==4.46.3`  
**Config:** `configs/stage_0b.yaml` (`seed=42`, `n_batches=10`, `batch_size=24`, `tau=0.05`, `ig_steps=5`)  
**Total compressed footprint:** `~12.45 MB` across all 4 models (`.npz` + `.json` sidecars only; zero raw activations stored).

---

## 1. Model Splits & Usability Summary

| Model | Model Family | Split | Components | Exhaustive Layer-Steps | Usable Tasks | Skipped (`LOW_MARGIN`) |
|---|---|---|---:|---:|---:|---|
| `gpt2-small` | GPT-2 | `train` | 156 | 1014 | **30 / 30** | none |
| `EleutherAI/pythia-70m` | Pythia-70M | `train` | 54 | 189 | **26 / 30** | `ioi` (-0.370), `ioi_thanks` (0.123), `successor_month` (0.400), `kv_lookup` (0.376) |
| `EleutherAI/pythia-160m` | Pythia-160M | `val` | 156 | 1014 | **29 / 30** | `kv_lookup` (0.162) |
| `EleutherAI/gpt-neo-125M` | GPT-Neo-125M | `test` | 156 | 1014 | **30 / 30** | none |

> **Architecture overlap note (per Section 5 Stage 0b item 3):** `EleutherAI/pythia-70m` (train) and `EleutherAI/pythia-160m` (val) are distinct pretrained base models (separate families by the brief definition) but share an architecture and pretraining corpus (The Pile, RoPE). `EleutherAI/gpt-neo-125M` (held-out) is a distinct architecture family held out in full. Phase 2b reserve models (`opt-125m`, `stanford-crfm/*-gpt2-small-*`, `pythia-160m-seed1`) and Phase 3 targets (`gpt2-medium`, `pythia-410m`) remain completely untouched.

---

## 2. Task-Family Splits (No Family Shared Across Splits)

| Split | Families (count) | Tasks (count) |
|---|---|---|
| **train** | `ioi`, `greater_than`, `induction`, `copying`, `sv_agreement`, `successor` (6) | 16 (`14/16` usable on Pythia-70M, `16/16` on others) |
| **val** | `antonym`, `bracket_matching`, `sentiment_flip` (3) | 7 (`7/7` usable on **all 4 models**) |
| **test (held-out)** | `factual_recall`, `gender_pronoun`, `docstring_arg` (3 — **25%**) | 7 (`6/7` on Pythia-70M & Pythia-160M, `7/7` on GPT-2 & GPT-Neo) |

*Significance gate check:* Exact two-sided Wilcoxon with Holm correction (`alpha = 0.025`) requires `n >= 7` usable tasks. This is directly met on `val` (all 4 models) and on `test` for `gpt2-small` and `gpt-neo-125M`; the paired bootstrap fallback (Section 6) applies when evaluating `test` on Pythia-70M/160M (`n = 6`).

---

## 3. Aggregate Noise Floors & AtP vs. IG-AtP (`n_steps=5`) Baselines

*Means across all usable tasks per `(model, direction)`, leave-one-out (`LOO`) population ground truth.*

| Model | Direction | Pairwise Overlap `k=10` | LOO Ceiling `k=10` | AtP Spearman (`|eff|`) | IG-AtP Spearman (`|eff|`) | AtP Recall@10 | IG-AtP Recall@10 | AtP Recall@top10% | IG-AtP Recall@top10% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt2-small` | `denoise` | 0.911 | 0.928 | 0.898 | 0.866 | 0.871 | 0.829 | 0.869 | 0.828 |
| `gpt2-small` | `noise` | 0.901 | 0.921 | 0.892 | 0.859 | 0.863 | 0.829 | 0.865 | 0.832 |
| `EleutherAI/pythia-70m` | `denoise` | 0.906 | 0.927 | 0.887 | 0.896 | 0.860 | 0.881 | 0.908 | 0.916 |
| `EleutherAI/pythia-70m` | `noise` | 0.899 | 0.918 | 0.886 | 0.896 | 0.857 | 0.866 | 0.891 | 0.908 |
| `EleutherAI/pythia-160m` | `denoise` | 0.894 | 0.918 | 0.893 | 0.888 | 0.851 | 0.866 | 0.856 | 0.838 |
| `EleutherAI/pythia-160m` | `noise` | 0.898 | 0.921 | 0.885 | 0.893 | 0.838 | 0.863 | 0.846 | 0.856 |
| `EleutherAI/gpt-neo-125M` | `denoise` | 0.886 | 0.903 | 0.877 | 0.860 | 0.779 | 0.799 | 0.809 | 0.834 |
| `EleutherAI/gpt-neo-125M` | `noise` | 0.891 | 0.917 | 0.875 | 0.872 | 0.768 | 0.801 | 0.793 | 0.835 |

---

## 4. Per-Task Usability & Dropped-Example Counts (`gpt2-small` reference)

| Task | Family | Split | Margin (mean) | Dropped (target / len / leftover) | `denoise` circuit (`tau=0.05`) | `noise` circuit (`tau=0.05`) |
|---|---|---|---:|---|---:|---:|
| `ioi` | `ioi` | `train` | 3.993 | 0 / 0 / 18 | 11 | 23 |
| `ioi_thanks` | `ioi` | `train` | 0.538 | 0 / 0 / 240 | 72 | 73 |
| `ioi_question` | `ioi` | `train` | 13.516 | 0 / 0 / 240 | 11 | 12 |
| `greater_than` | `greater_than` | `train` | 1.443 | 0 / 0 / 0 | 16 | 7 |
| `greater_than_range` | `greater_than` | `train` | 1.166 | 0 / 0 / 0 | 16 | 10 |
| `induction` | `induction` | `train` | 14.936 | 0 / 0 / 0 | 19 | 15 |
| `induction_short` | `induction` | `train` | 17.255 | 0 / 0 / 183 | 14 | 11 |
| `induction_gap` | `induction` | `train` | 16.815 | 0 / 0 / 179 | 13 | 12 |
| `copy_word` | `copying` | `train` | 14.897 | 0 / 0 / 240 | 11 | 11 |
| `copy_list_first` | `copying` | `train` | 10.636 | 0 / 0 / 240 | 12 | 11 |
| `copy_list_last` | `copying` | `train` | 5.270 | 0 / 0 / 240 | 9 | 8 |
| `sv_is_are` | `sv_agreement` | `train` | 10.942 | 0 / 0 / 240 | 7 | 7 |
| `sv_was_were` | `sv_agreement` | `train` | 8.776 | 0 / 0 / 240 | 11 | 11 |
| `sv_has_have` | `sv_agreement` | `train` | 8.594 | 0 / 0 / 240 | 11 | 11 |
| `successor_month` | `successor` | `train` | 15.914 | 0 / 0 / 240 | 10 | 11 |
| `successor_day` | `successor` | `train` | 9.044 | 0 / 0 / 240 | 16 | 17 |
| `antonym_adj` | `antonym` | `val` | 10.983 | 0 / 0 / 240 | 15 | 14 |
| `antonym_dir` | `antonym` | `val` | 8.056 | 0 / 0 / 240 | 15 | 14 |
| `antonym_verb` | `antonym` | `val` | 7.184 | 0 / 0 / 240 | 18 | 15 |
| `bracket_parens` | `bracket_matching` | `val` | 13.112 | 0 / 0 / 171 | 12 | 13 |
| `bracket_quotes` | `bracket_matching` | `val` | 7.486 | 0 / 0 / 171 | 12 | 11 |
| `sentiment_movie` | `sentiment_flip` | `val` | 5.430 | 0 / 0 / 240 | 19 | 19 |
| `sentiment_food` | `sentiment_flip` | `val` | 4.855 | 0 / 0 / 240 | 15 | 18 |
| `factual_capitals` | `factual_recall` | `test` | 8.995 | 0 / 0 / 240 | 8 | 8 |
| `factual_languages` | `factual_recall` | `test` | 8.716 | 0 / 0 / 240 | 6 | 6 |
| `factual_currencies` | `factual_recall` | `test` | 10.002 | 440 / 0 / 240 | 9 | 9 |
| `pronoun_subj` | `gender_pronoun` | `test` | 7.493 | 0 / 531 / 240 | 14 | 14 |
| `pronoun_poss` | `gender_pronoun` | `test` | 6.353 | 0 / 531 / 240 | 16 | 16 |
| `docstring_return` | `docstring_arg` | `test` | 8.020 | 0 / 0 / 240 | 14 | 16 |
| `kv_lookup` | `docstring_arg` | `test` | 2.549 | 172 / 0 / 166 | 17 | 16 |

---

## 5. Gate Status

**Stage 0b complete across all 4 models (`115 / 120` `(model, task)` pairs usable, `5` legitimately skipped as `LOW_MARGIN`).**  
Ready to proceed to **Phase 1: Offline/live probing environment and baselines** (Random, Exhaustive, AtP, IG-AtP, norm heuristic, adaptive bandit, and non-adaptive Ridge/GBR feature regressors) upon confirmation.
