# Preregistration: Larger-Model Test (`EleutherAI/pythia-410m`, 408 Components)

**Written:** 2026-12-21 (strictly **BEFORE** downloading or running `pythia-410m`).  
**Model:** `EleutherAI/pythia-410m` (`24` layers × `16` heads + `24` MLPs = **`408` components**, `exhaustive_layer_steps = (16 + 1) * 24 * 25 / 2 = 5,100`).  
**Compute:** Google Colab free-tier T4 (`15,360 MiB` VRAM), `float32` (falling back to `float16` ONLY if `float32` OOMs — if so, log exact OOM error first).

## 1. Tasks, Batches, and Direction (capped per Brief Phase 3 item 2)
- **Tasks (`n = 3`, drawn strictly from disjoint `test` / `val` / gold-standard mechanisms):**
  1. `ioi` (gold-standard, `train` family — tests whether the larger model runs cleanly and matches known behavior)
  2. `antonym_adj` (`val` family — unseen during training)
  3. `factual_capitals` (`test` family — unseen during training and validation)
- **Batches:** `3` independent batches per task (`batch_size = 24`, so leave-one-out population GT uses the other `2` batches).
- **Direction:** `denoise` only (sufficiency).

## 2. Methods Compared (all frozen; zero tuning on `pythia-410m`)
1. `random` (independent RNG per `(model, task, direction, seed)`, 5 seeds)
2. `atp` (single-shot denoising AtP, overhead included)
3. `ig_atp` (5-step EAP-IG embedding interpolation, overhead included)
4. `gbr` (trained strictly on Stage 0b `train` split: `gpt2-small`, `pythia-70m` — never re-fit on `pythia-410m`)
5. `ctrl_im_only` (frozen Phase 2 checkpoint `checkpoints/phase_2/denoise_ctrl_im_only_clean.pt`, evaluated with both `effect_head` and validation-selected `atp` fallback)

## 3. Metrics & Statistical Policy
- **Budget:** Primary snapshot at `B = 20%` (`round(0.2 * 408) = 82` probes); also report `B = 10%` (`41` probes) and `B = 5%` (`20` probes).
- **Primary metrics:** `Recall@10` (combined & probed), `Recall@top10%` (`k = 41`), `Spearman (|effect|)` vs. LOO population GT, `AUC (probes)`, `AUC (layer-steps, incl. overhead)`, `cost saved vs. exhaustive` in probes and layer-steps.
- **Ceiling:** Report the 3-batch LOO noise-floor ceiling next to every recall table.
- **Statistics:** With `n = 3 < 7` tasks, **no significance tests or p-values will be claimed**. Report **descriptive statistics (per-task + mean) and paired effect sizes (`Δ` vs. `atp` and `gbr`) only**.

## 4. Hypothesis & Success Criteria
- **Hypothesis (grounded in Phases 1–3):** Single-shot `AtP` and non-adaptive `GBR` will remain near-saturated on `pythia-410m` (`R@10 >= 0.80` at `B = 20%` probes), and `ctrl_im_only` (with validation-selected `atp` fallback) will match them without yielding a meaningful efficiency gain (`|Δ AUC_ls| < 0.03`).
- **Would count as a surprise / positive signal:** `ctrl_im_only` exceeding both `atp` and `gbr` by `>= +0.05` in `AUC (layer-steps)` or `Recall@10` across at least 2 of the 3 tasks.
- **Failure / stop rule:** If `pythia-410m` fails to fit in T4 memory or exceeds a single Colab session window, stop immediately and report exact error/timing numbers.
