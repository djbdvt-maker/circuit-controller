# PROJECT BRIEF (v6): Learned Controller for Automated Circuit Discovery in Small Language Models

You are the coding agent for this project. Read this whole document before writing code. Work phase by phase. At the end of every phase (and at the internal gate inside Phase 0), stop, write the report, and wait for my confirmation before continuing.

## 1. What this project is

Mechanistic interpretability tries to find which internal components of a language model (attention heads, MLP blocks) are responsible for a specific behaviour. The standard method is activation patching: replace a component's activation with the one from a different input and measure how the output changes. Doing this for every component is expensive on large models.

**The project:** train a small controller model from scratch that decides which component to probe next, so that it finds the important components using far fewer probes (and less compute) than baselines. The controller observes cheap per-component signals and the results of earlier probes, and picks the next probe.

**Scope:** this project does node discovery (which components matter). Edge discovery is limited to a path-patching step among top components in Phase 3. Circuit editing (changing weights/activations to improve accuracy) is out of scope for this brief (see Future work).

**Research question:** does an adaptive, learned controller find the true circuit with fewer probes/less compute than (a) cheap attribution methods, (b) a non-adaptive model given the same features, and (c) simple adaptive heuristics, and does it generalise to unseen task families and models? The comparison to (b) is the crux: it separates "adaptive probing helps" from "we just gave the model better features."

## 2. Hard constraints

- **Local hardware:** NVIDIA RTX 2050, 4 GB VRAM, 8 GB system RAM (maybe 16 GB later). RAM is as tight as VRAM. Never keep two models loaded at once; after using a model call `del`, `gc.collect()`, and `torch.cuda.empty_cache()`.
- **Colab (free tier, T4, ~16 GB VRAM):** used for the heavy ground-truth sweeps (Stage 0b), the optional fine-tuning in Phase 2b, the Phase 3 larger-model test, and the small LLM-baseline slice. Everything small (controller training, offline environment, baselines) runs on the laptop. Scripts run unchanged locally or on Colab (config-driven paths/device). Colab sessions disconnect and the disk is wiped: mount Google Drive, write only the small effect/feature tensors and model checkpoints there, save checkpoints often, and keep every job resumable. Do not plan around a fixed number of GPU hours.
- **Controller from scratch:** no pretrained weights for the controller in main experiments.
- **Reproducibility:** every experiment seeded, config-driven (YAML), logging to CSV and TensorBoard. No hard-coded paths.
- **Dependencies:** Python 3.11, PyTorch, TransformerLens, NumPy, pandas, scikit-learn, SciPy (Spearman, paired tests), TensorBoard (logging), matplotlib, pytest, PyYAML. Add other dependencies only with a reason. Pin exact versions in `requirements.txt` and use the same TransformerLens version on the laptop and on Colab, so hook names and APIs do not drift.
- **No data leakage:** held-out task families and held-out models are never used for training, tuning or early stopping.
- **`.gitignore` first:** first step is `.gitignore` for `data/`, checkpoints, TensorBoard logs and caches, before any caching script runs.
- **Resumable runs:** Phase 0 writes one output file per `(model, task, batch)` and skips files that already exist, so an OOM kill or Colab timeout never loses finished work.
- **Never write raw activation tensors to disk:** persist only the small outputs: `(n_components,)` effect vectors and `(n_components, n_features)` feature matrices (plus metadata). Full activations stay in memory per batch and are discarded.
- **Anti-shortcut rule (hard):** if a sanity check fails (IOI head ranking, AtP correlation, full-patch test), a test cannot pass, or you hit an OOM, stop and report the exact numbers and error. Never loosen an assertion or threshold, skip or mock a slow check, substitute synthetic data, or silently drop a hard task or model to get green tests. If something must be changed, ask me first.

## 3. Repository structure

```text
circuit-controller/
  configs/            # YAML configs for tasks, models, baselines, training
  src/
    tasks/            # task library, grouped by family
    models/           # model loading, component enumeration, (Phase 2b) fine-tuning and tiny-model training
    patching/         # activation patching, ground-truth computation, feature extraction
    env/              # probing environment (offline/cached + live)
    baselines/        # random, exhaustive, AtP, IG-AtP, norm heuristic, bandit, feature regressor, LLM-slice
    controller/       # from-scratch controller, imitation + RL training
    eval/             # metrics, compute accounting, faithfulness, plots, statistics
  scripts/            # CLI entry points per phase
  tests/              # pytest
  data/               # small effect/feature tensors (gitignored)
  reports/            # PHASE_N_REPORT.md, figures, final results
  README.md
```

## 4. Definitions (use exactly)

**Components:** every attention head `(layer, head)` via `blocks.{L}.attn.hook_z` and every MLP block `(layer)` via `blocks.{L}.hook_mlp_out`. Embeddings are not probe candidates but are included in the full-patch test: `hook_embed` always, and `hook_pos_embed` only when `model.cfg.positional_embedding_type == "standard"` (GPT-2). Pythia uses rotary embeddings and has no `hook_pos_embed`.

**Patching directions** (write literally in code comments):
- **Denoising:** run the corrupted prompt and at the chosen component insert the clean activation. (Sufficiency.)
  `effect_denoise = (metric_patched - metric_corrupted) / (metric_clean - metric_corrupted)`
- **Noising:** run the clean prompt and at the chosen component insert the corrupted activation. (Necessity.)
  `effect_noise = (metric_clean - metric_patched) / (metric_clean - metric_corrupted)`
- Compute and store both. Primary ground truth is configurable; default = denoising.

**Signed effects and circuit membership:** store signed effects (some components have large negative effects, e.g., IOI Negative Name Movers L10H7 and L11H10 in GPT-2 small). A component is in the thresholded circuit if `|effect| >= tau` (configurable, default `0.05`). Report signed results separately. State in every report which definition a number uses.

**Metrics per task:**
- Single-target tasks (IOI, etc.): `logit difference = logit(correct) - logit(incorrect)`.
- Set-target tasks (greater-than): `probability difference = sum of P over the correct set minus sum of P over the incorrect set`.

**Token validity (per model, per task):** clean and corrupted prompts must have the same token length and targets must be single tokens under the active tokenizer (mind leading spaces, e.g., `" Mary"`). Validate per model; drop invalid examples and log how many.

**Positions, padding and aggregation:** patching replaces a component's activation at all token positions at once (whole-component patching). The task metric is read at the final (prediction) position, and direct logit attribution is also computed there. Multi-position features (`||act_clean - act_corrupt||`, cosine similarity, attention entropy) collapse to one scalar per component by averaging over non-pad positions. Equal-length `(clean, corrupted)` pairs can still differ in length from other pairs, so batches are always formed from examples with identical token length (length-grouped batches are the default; do not use left-padding, which complicates `start_at_layer`).

**Task usability:** a `(task, model)` pair is used only if clean metric exceeds corrupted metric by a configurable minimum margin. Otherwise discard the pair and log it.

**Recall@k** (evaluated at several `k`, never only at the thresholded circuit size):
- Always report fixed `k = 5, 10, 20`, and `k = top 10%` of components, alongside the `tau`-thresholded circuit. Thresholded circuits can contain only 2–3 components on some tasks, making recall extremely noisy; define a minimum circuit-size floor (`k >= 5`) for any recall number that enters a headline table.
- Primary definition: recall of the true top-`k` (by `|effect|`) within the final combined ranking (measured effects for probed components, predicted effects for unprobed ones). Secondary: recall on the probed set only. Label which is which in every table.

**What rankings are scored against (offline mode):** an episode draws its probe results from one sampled batch `b`. The final ranking is scored against the population ground truth = the mean effect over the other batches (excluding `b`), so the noise floor applies and the controller cannot win by fitting single-batch noise. Also report the score against batch `b`'s own ground truth as a secondary number (an oracle reaches 1.0 on it, so it is not a headline).

**Compute accounting** (report all three, never just probe count):
1. **Raw probe count.**
2. **Layer-steps:** with `start_at_layer`, probing a component at layer `L` costs about `(n_layers - L)` layer-steps. Late-layer probes are much cheaper than early ones; a controller that reaches equal recall by preferring cheap probes is genuinely winning. Exhaustive cost in layer-steps is the sum over all components of `(n_layers - L)`, i.e., `(n_heads + 1) * n_layers * (n_layers + 1) / 2` for 0-indexed layers `L`, roughly half of `n_components * n_layers`. The `<= 20% of exhaustive` target uses this number.
3. **Wall-clock.**
4. **Overheads count:** computing AtP (about one forward + one backward) and any Integrated Gradients steps, the regressor's inference, and the controller's own forward passes. Measure each overhead empirically in wall-clock and layer-step equivalents and add it to that method's cost, which shifts its curve right on the recall-vs-cost plot; overheads are never excluded from the budget.

## 5. Phases

### PHASE 0: Environment, tasks and ground truth (two stages with a gate)

#### Stage 0a: three gold-standard tasks only
1. Repo, config system, `.gitignore`, resumable output scheme.
2. Load GPT-2 small (float32) with TransformerLens. Enumerate components.
3. Implement activation patching (both directions) for single components and sets of components; use `start_at_layer` with cached `resid_pre` for single-component probes, and verify it matches a full forward pass.
4. Implement three tasks only: IOI, greater-than, induction. Each yields `(clean, corrupted, correct target(s), incorrect target(s))` batches under a fixed seed, with all validity checks above.
5. Compute exhaustive ground truth over 10 independent prompt batches (16–32 examples each; default 24), storing per-batch effects (not just the mean) so the offline environment can sample realistic noise.
6. Implement the per-component features (cached once per batch):
   - signed attribution-patching (AtP) score normalised by `(metric_clean - metric_corrupted)` so it matches the scale of the normalised effects across logit-difference and probability-difference tasks, and its std across the batch (compute AtP/IG for both directions: gradient at the corrupted run for denoising, at the clean run for noising)
   - `||act_clean - act_corrupt||`, z-scored across components within each episode
   - cosine similarity between clean and corrupted activations
   - direct logit attribution (DLA) at the final position, computed by projecting `hook_z` through `W_O` for that position only. Do not enable `use_attn_result=True` (it caches per-head results and will not fit in 4 GB VRAM). For set-target tasks, use the difference between the mean logits of the correct and incorrect token sets. Z-score DLA across components within each episode.
   - attention entropy (heads only; set to `0.0` for MLP components)
   - normalised layer depth and an `is_mlp` flag
   - No raw head index (meaningless across models, invites memorisation).
7. **Tests (all must pass):**
   - Self-patch (inserting a component's own activation) gives `effect = 0`.
   - Full-patch test: patching all components plus `hook_embed` (and `hook_pos_embed` where it exists, i.e., GPT-2) gives `effect = 1.0` within `1e-4` in both directions. (Without the embeddings it is close to but not exactly 1; this is expected, not a bug.)
   - Determinism under a fixed seed; `start_at_layer` equals full forward.
   - IOI sanity check: name mover heads (around L9H9, L9H6, L10H0) rank near the top and the negative name movers (L10H7, L11H10) have negative signed effects. Verify these against the published IOI circuit paper (Wang et al., 2022); do not trust the numbers in this brief.
   - AtP scores correlate strongly (report Spearman) with exact patching on IOI, in both directions.
8. **Noise-floor check (required):** for each `(model, task)`, compute the batch-to-batch overlap of the true top-`k` set across the 10 batches (for each fixed `k`), and report the ceiling this implies for achievable recall. Also run only the AtP ranking (Phase 1 item 3) as a quick sanity ceiling. The trained feature regressor is built in Phase 1, after Stage 0b.

**GATE:** stop after Stage 0a, write `reports/PHASE_0A_REPORT.md` (heatmaps, test results, runtime per probe, noise floors), and wait for my confirmation.

#### Stage 0b: scale out (only after the gate)
1. Extend to 20–30 parameterised tasks covering genuinely different mechanisms, grouped into families (e.g., IOI variants, greater-than variants, induction at several offsets, copying, bracket/quote matching, subject-verb agreement, antonym, sentiment flip, successor/arithmetic, docstring-style argument prediction, factual-recall templates). Add them a few at a time, each passing validity and usability checks; reject near-duplicates that test the same shallow behaviour.
2. Add Pythia-70M and Pythia-160M (and, if the loader exposes Pythia intermediate training checkpoints, 2–3 checkpoints per model as extra models; verify availability first). Also check which other small pretrained models (under ~200M parameters) TransformerLens already supports and add the usable ones, since they give independent circuits at zero training cost: e.g., GPT-Neo-125M, OPT-125M, and alternate-seed GPT-2-small checkpoints (such as the Stanford CRFM ones) if the loader exposes them. Verify availability and tokenizer/hook compatibility first.
3. Splits by family, not by task: train / validation / held-out families (held-out at least ~20% of families, including at least one never-seen mechanism), plus at least one held-out model. A "model family" is a specific pretrained base model plus all of its checkpoints, seeds and derivatives (including any fine-tuned copies added later); a held-out model family is held out in full. Pythia-70M, -160M and -410M are separate families but share an architecture and pretraining corpus, and GPT-2 small/medium likewise; state this openly in reports. Prefer a held-out model with a different architecture/tokenizer from the training models (e.g., hold out GPT-Neo-125M or OPT-125M if added), since that is the strongest transfer test. If enough families exist, also reserve one validation model for Phase 2 tuning. The Phase 3 larger-model targets (GPT-2 medium, Pythia-410M) are never used in training or fine-tuning. Diversity is counted by model family, not by number of files.
4. **Runtime pre-check before the full sweep:** benchmark 1 task x 1 batch x 1 model x both directions, print the measured time, project the total runtime for the full sweep (`tasks x 10 batches x 2 directions x models/checkpoints`), and wait for my approval before launching it.
5. While each model is loaded, also compute and save per batch (including a backfill for the three Stage 0a tasks): the Integrated-Gradients attribution scores (the 5–10-step version used in Phase 1) and, only if the pairwise attention-bias ablation is planned, the small `(n_components x n_components)` pairwise matrices (residual-stream cosine similarity, attention-pattern overlap). Never reload a model later just for these. Save only these small tensors.
6. Repeat ground truth and the noise-floor report for all usable `(task, model)` pairs. Expect Pythia-70M to fail usability on hard tasks (IOI, greater-than, docstring-style) and pass simpler ones (copying, induction). That is legitimate: log it and do not force it.

**Deliverable:** `reports/PHASE_0B_REPORT.md`: task and model usability table, dropped-example counts, noise floors, split definitions.

### PHASE 1: Environment and baselines

**Goal:** a gym-style environment with two modes and all baselines under identical budgets. Nothing learned by RL yet.

**Environment modes:**
- **Offline/cached** (default for training and sweeps): a probe is a lookup into the stored ground truth (sampling among stored batches to preserve noise). Single-component probes are independent, so this is exact. Live RL would take days on this hardware. Scoring rule: see "What rankings are scored against" in Section 4.
- **Live:** real patching; used for verification (spot-check that offline and live agree) and Phase 3.

**Interface:**
- `reset(model, task, seed)`; observation = one feature vector per component plus a probed flag and measured effect if probed; action = index of next component; fixed budget `B` (e.g., 10/20/50% of components; note Pythia-70M has only 54 components, so 20% is about 10 probes).
- At the end the agent outputs an importance estimate for all components (measured for probed; predicted for unprobed; baselines use their own predictor or the AtP score as fallback).
- Must support a variable number of components across models.

**Baselines (shared interface):**
1. Random.
2. Exhaustive (upper bound).
3. AtP ranking (cheap single-shot attribution).
4. Integrated-Gradients attribution (5–10 integration steps; the cost of those steps counts against its budget). This is the modern bar (related to AtP* by Kramár et al., 2024 and EAP-IG by Hanna et al., 2024; cite them in the write-up). Full AtP* is not required.
5. Activation-norm / `||act diff||` heuristic.
6. Adaptive bandit (UCB or Thompson sampling with layer-structured prior).
7. **Non-adaptive feature regressor (critical baseline; built here, after Stage 0b):** train a Ridge regression and a gradient-boosted regressor (scikit-learn) on the exact same Phase 0 features (train-split tasks and models) to predict `|effect|`, then probe strictly in the predicted order with no adaptivity. The learned controller only proves the value of adaptive probing if it beats this.
8. **Pretrained-LLM controller, shrunk:** no fine-tuning. Run a 3B–7B instruct model zero-shot on Colab on a tiny slice only (e.g., 3 representative tasks x 3 seeds), with a robust fallback parser (never crash on invalid indices; fall back to AtP order and report the failure rate). Treat it as a sanity-check comparison, not a full baseline. Never load it alongside another model locally.
- ACDC is not included (it discovers edges by recursive pruning, not fixed-budget node rankings).

**Metrics:** recall@k (all `k`'s and both definitions above), recall-vs-cost curves for probe count, layer-steps and wall-clock, AUC of those curves, cost-to-80% and cost-to-90% recall, Spearman between estimated and true effects. Mean and 95% CIs over at least 5 seeds.

Run every comparison in both the denoising and noising settings and report them separately (AtP/IG are computed for the matching direction). Do not assume which setting favours the controller; report what the numbers show.

**Deliverable:** `reports/PHASE_1_REPORT.md`: comparison tables and plots. State which baseline is strongest. That, together with the non-adaptive regressor, is the bar.

### PHASE 2: From-scratch controller

**Architecture:**
- Small permutation-invariant transformer encoder over component tokens (no fixed positional encoding). Default 50k–200k parameters with dropout and weight decay; ablate size from ~25k to 1M.
- Token = linear embedding of the Phase 0 features. No raw head index.
- Heads: next-probe scores (masking probed components) and an importance predictor (final ranking and auxiliary loss). The importance predictor predicts the **signed** effect; take `|effect|` only afterwards for ranking, so negative components are not confused with unimportant ones.
- Direction: train separate controllers for denoising and noising by default (simplest); optionally ablate a shared controller with an `is_noising` input flag.
- Adaptation happens in context: attention over newly probed tokens lets earlier probe results update beliefs about unprobed components. No gradient-based few-shot adaptation stage.
- Optional variant: pairwise structural signals as an attention bias (residual-stream cosine similarity, attention-pattern overlap between heads); ablate it.

**Training (two stages):**
1. **Imitation:** clone an oracle that probes in order of true `|effect|`, plus a noisy-oracle variant.
2. **RL fine-tuning** (PPO, or REINFORCE with baseline if unstable) in offline mode. Reward: (a) terminal = final-ranking recall@k or Spearman after the budget; (b) dense = marginal recall gain per probe (ground truth available in training). Also test `|measured_effect|` and drop in predictor MSE as simpler dense rewards. Include a cost-aware variant that charges layer-steps. Do not use "information gain".

Before any RL, re-read the Phase 0 noise-floor and non-adaptive-regressor results. If the achievable ceiling is low, scale success targets to it (see Section 6) and do not tune PPO to chase an impossible number.

**Memorisation diagnostic (required):** report train vs validation-family performance for every run. Held-out families and held-out models are used only in Phase 3, never during Phase 2 tuning. Break any gap down by axis: (a) new task families on already-seen models and (b) already-seen task families on a validation model (only if one exists), so you know whether tasks or models are what the controller fails to generalise over. A large gap means memorised circuits; counter first with a smaller controller and stronger regularisation, then with more existing tasks/models, and if the gap persists run Phase 2b (diversity expansion). Report what worked. The Phase 2 report must also list the training models grouped by model family.

**Required ablations:** without the AtP feature; without probe-history features; with/without the pairwise attention bias; imitation-only vs imitation+RL vs RL-only; controller size; budget `B`; number of training tasks (effect of task diversity).

**Deliverable:** `reports/PHASE_2_REPORT.md`: main table, cost curves, ablations, memorisation analysis, honest statement.

**Decision gate:** compare against both the strongest attribution baseline and the non-adaptive feature regressor. If the controller fails and the memorisation diagnostic shows a large train-vs-validation gap, run Phase 2b before making the final stop/proceed call (and re-fit the regressor on the expanded data, as Phase 2b requires).
- Beats both: proceed to Phase 3.
- Beats AtP/IG but not the regressor: the benefit comes from features, not adaptivity. Report this as the finding and stop; do not start Phase 3 without my confirmation.
- Beats neither after a serious tuning effort: stop and report (a reproducible benchmark plus a clean negative result is still a valid project).

### PHASE 2b (conditional): Diversity expansion

Run only if the Phase 2 memorisation diagnostic shows a large train-vs-validation-family gap after the cheaper fixes (smaller controller, stronger regularisation, all available tasks, models and Pythia checkpoints). Also run it before the Phase 2 final stop/proceed call if the controller fails the decision gate and such a gap is present. If there is no gap, skip this phase and say so in the report.

**Goal:** add more distinct circuits to the controller's training data without training large models. Use the axis breakdown from the diagnostic: more models fix axis (b); only more task families fix axis (a). Fine-tuning adds model variation, not new task families.

- **Step 0 (free, do first): more independent pretrained models.** Add the other small pretrained models from Stage 0b item 2 that were not yet used (GPT-Neo-125M, OPT-125M, alternate-seed GPT-2-small checkpoints, Pythia variants), under the split rules. Repeat the Stage 0b ground-truth and noise-floor steps for them. These give genuinely independent circuits at no training cost. If axis (a) is the problem, add more task families instead.
- **Step 1: fine-tuned copies (only if Step 0 is not enough).**
  - Fine-tune copies of training-split base models only. Never fine-tune the held-out model, the validation model, or the Phase 3 larger-model targets (GPT-2 medium, Pythia-410M). If Pythia-160M is the held-out model, neither it nor any derivative is touched.
  - Fine-tune only on tasks from the training families, using template and word-list splits disjoint from the prompts later used for probing.
  - Stop when the task metric improves meaningfully over the base while a fixed text-perplexity probe degrades by no more than a configurable amount. Log both.
  - Log the top-`k` circuit overlap (`k = 5, 10, 20`) between each fine-tuned copy and its base model, per task. Brief fine-tuning often leaves most of the circuit unchanged. If overlap exceeds a configurable threshold (default `0.9`), the copy adds little: discard it or down-weight it.
  - Re-run the usability checks, ground-truth sweep and noise-floor report for each kept copy.
- **Step 2: tiny from-scratch models (only if Steps 0–1 are not enough).**
  - Build them directly as `HookedTransformer(HookedTransformerConfig(...))` so every TransformerLens hook name used in this brief works. A plain PyTorch `nn.Module` will not match the hooks.
  - Minimum size: at least 4 layers x 4 heads (`>= 20` components), roughly 1–10M parameters. Smaller models break the `k = 5, 10, 20` metrics.
  - Train on synthetic tasks (copying, induction, modular arithmetic); minutes each on Colab.
  - Caveat: their circuits differ from LLM circuits. Use them as extra training data only, never as validation or held-out models.

**Leakage and counting rules:**
- Every fine-tuned or tiny model inherits its base's split by model family. If the base is held out, all derivatives are held out. A derivative of a training-family model may not appear in validation or held-out sets.
- Report diversity by model family and training run. Ten fine-tunes of one base are not ten independent models.

**Fairness rule:** if Phase 2b runs, re-fit the non-adaptive Ridge/GBR regressor (and any other data-trained baseline) on exactly the same expanded training set before re-checking the decision gate. Never compare an expanded-data controller with a baseline trained on the smaller set.

**Storage (free Google Drive, ~15 GB):** save weights only (fp16/bf16, or LoRA adapters), never optimizer states (a full fp32 checkpoint with AdamW state is roughly 1.5–2.5 GB for GPT-2 small or Pythia-160M). Delete a checkpoint once its ground-truth tensors are saved, but keep its config and seed so it can be recreated, and keep weights-only checkpoints for models used in final results.

**Required ablation:** controller trained with vs. without the Phase 2b additions, evaluated on validation families and (in Phase 3) held-out real models. If expansion does not improve held-out performance, say so and drop it from the final claim.

**Deliverable:** `reports/PHASE_2B_REPORT.md`: what was added, fine-tuning/usability logs, circuit-overlap logs, diversity counts by family, the regressor re-fit results, and the with/without ablation.

### PHASE 3: Final evaluation and write-up
1. Held-out evaluation on held-out families and models; no tuning on these.
2. **Larger-model test (Colab, capped):** GPT-2 medium or Pythia-410M (408 components each). Exhaustively patch only 1–3 tasks, 2–3 batches (at least 2, so scoring against the mean of the other batches is possible), one direction (plus the controller and baselines on those), to fit free-T4 limits. Report cost saved relative to exhaustive. Do not run all held-out tasks x 10 batches x 2 directions.
3. **Faithfulness checks:** keeping only the discovered circuit retains at least a target fraction of performance; removing it destroys performance.
4. **Edges and graph output:** path patching between pairs of top components only; export the directed graph (nodes = components, size/colour = effect, edges = measured dependence) as PNG and JSON.
5. **Statistics:** means with 95% CIs over 5+ seeds; the paired significance gate from Section 6 against the strongest baseline and against the feature regressor.
6. **Write-up:** `reports/FINAL_REPORT.md` in short-paper form (problem, related work incl. AtP, AtP*, EAP-IG, ACDC, activation-patching best practices; method; experiments; results; ablations; limitations; negative results). `README.md` lets someone reproduce everything.

## 6. What counts as success

Targets are relative to the measured noise-floor ceiling from Phase 0: if batch-to-batch top-`k` overlap is below `0.9` for a task, scale the recall targets down to about `0.9 x that overlap` and say so.

| Level | Result |
|---|---|
| **Fail** | No better than random, or worse than attribution/IG |
| **Okay** | Matches the best attribution baseline, no clear efficiency gain |
| **Good** | Recall `>= 0.8` (or the scaled target) using `<= ~20%` of the exhaustive budget in layer-steps as well as probes, beating attribution/IG and the non-adaptive feature regressor under the significance gate below (95% CIs also reported) |
| **Strong** | Good, plus held-out families within `~10%` of in-distribution, and transfer to the held-out model that still beats the best baseline |

**Significance gate:** "beats baseline X" is decided by a paired test across tasks (average seeds within each task first, then Wilcoxon signed-rank or a paired bootstrap, `alpha = 0.05` with Holm correction over two pre-registered primary comparisons: the strongest attribution baseline (AtP or IG, chosen on validation) and the non-adaptive regressor; all other comparisons are secondary and labelled as such), plus the effect size. The test needs enough tasks: with Holm over two comparisons the threshold is `0.025`, and an exact two-sided Wilcoxon test cannot reach it below `n = 7` tasks (`n = 6` gives `p = 0.031`). Guarantee at least 7–8 usable tasks in each evaluation split, or use the paired bootstrap and report `n`. Pairing across seeds alone cannot reach `p < 0.05` with 5 seeds under an exact Wilcoxon test (minimum `p = 0.0625`), which is why the pairing is across tasks. Report 95% CIs in every table; non-overlapping CIs is a conservative extra check, not the gate.

Write thresholds down before running experiments and do not move them afterwards.

## 7. Rules for how you work
1. One phase at a time (and the Phase 0 gate); stop, report, wait for my go-ahead.
2. Test before trusting: Phase 0 tests come first. A patching bug invalidates everything downstream.
3. Commit often with clear messages.
4. Be honest in reports: negative and null results included; no tuning on held-out data; no cherry-picked seeds.
5. Anti-shortcut rule (Section 2) is absolute.
6. Respect the hardware; ask before changing model sizes in this brief.
7. Ask before deviating from the brief; state the problem and your proposed alternative.
8. Keep it simple; no abstraction without a clear need.

## 8. Future work (not part of this brief)
- Circuit editing (ablating, scaling or steering components to improve a task metric) is a separate project with different costs (live multi-component evaluation, multi-objective rewards) and gets its own brief if Phase 2 succeeds.
- Adaptive edge discovery: moving from `N` nodes to `N^2` pairwise edges / sequential path patching, where exhaustive search truly breaks down and an adaptive controller is most valuable.

## 9. First action
Follow the **Kickoff instructions** at the top of this message: save `PROJECT_BRIEF.md`, inspect the environment, reply with your short Stage 0a plan (files, pinned library versions, uncertainties), and wait for my confirmation before installing packages or writing code. Once approved, implement Stage 0a starting with `.gitignore`, the config system, and the patching tests.
