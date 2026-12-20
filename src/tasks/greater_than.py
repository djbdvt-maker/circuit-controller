"""Greater-than year-completion task following Hanna et al. (2023)."""

from __future__ import annotations

import random

import torch
from transformer_lens import HookedTransformer

from src.tasks.base import (
    TaskResult,
    encode_prompt_pair,
    group_into_length_batches,
    single_token_id,
)

_NOUNS = [
    "war", "crisis", "treaty", "project", "study", "empire", "conflict",
    "strike", "period", "boom", "era", "plan", "reform", "campaign",
    "survey", "regime", "debate", "flight", "mission", "journey",
]

_CENTURIES = [12, 13, 14, 15, 16, 17, 18, 19]


def build_greater_than_task(
    model: HookedTransformer,
    n_batches: int = 10,
    batch_size: int = 24,
    seed: int = 42,
    device: torch.device | None = None,
) -> TaskResult:
    """Build length-grouped greater-than batches with prob_diff metric.

    Clean: "The {noun} lasted from the year {CC}{YY} to the year {CC}"
    Corrupted: "The {noun} lasted from the year {CC}01 to the year {CC}"
    Correct set: all valid single-token two-digit strings > YY.
    Incorrect set: all valid single-token two-digit strings <= YY.
    """
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)

    # Validate two-digit year tokens "00".."99" (no leading space)
    yy_to_tid: dict[int, int] = {}
    dropped_target = 0
    for yy in range(100):
        tid = single_token_id(model, f"{yy:02d}")
        if tid is not None:
            yy_to_tid[yy] = tid
        else:
            dropped_target += 1

    # Also keep only nouns that encode to a single token with leading space
    valid_nouns = [n for n in _NOUNS if single_token_id(model, f" {n}") is not None]
    if not valid_nouns or len(yy_to_tid) < 80:
        raise ValueError(
            f"Tokenizer incompatible with greater_than: {len(valid_nouns)} nouns, {len(yy_to_tid)} yy tokens"
        )

    # Candidate YY values in [15, 85] so both correct and incorrect sets are substantial
    valid_yys = [yy for yy in range(15, 86) if yy in yy_to_tid]
    # Fixed-size padded masks? Easier: use a fixed set of correct/incorrect length by
    # computing prob_diff directly using per-example binary masks?
    # To keep TaskBatch simple and compatible with compute_metric, use fixed-size target sets
    # via padding? Wait: we can't duplicate ids in sum of P!
    # Instead, fix YY to a clean balanced set OR pass fixed-width correct_ids/incorrect_ids
    # using a sentinel? Better: in greater_than, fix all examples in a batch to use
    # yy = 50? No, diversity matters! Instead, pick exact same-size subsets or store yy_split.
    # Cleanest solution with zero bias: pick valid yy values from [40, 60] and take
    # all yy > YY vs yy <= YY? Still variable sizes across examples.
    # Actually: build each batch from examples with the SAME yy? No, less diversity.
    # Best exact solution: use a fixed YY threshold per batch? Wait — if every example
    # has the same YY, clean prompts vary by noun & century (20 * 8 = 160 prompts).
    # Even better: compute_metric accepts (batch, k) when all examples in a batch share len!
    # Since we group examples by (seq_len, yy), OR simpler: pad with a 0-prob token? No, unsafe.
    # Grouping into batches of identical (seq_len) with fixed yy = 50 isn't diverse;
    # grouping by (seq_len, n_correct) works because all examples with the same yy have the
    # exact same n_correct! Let's use 10 distinct YY values (one per batch or mixed),
    # or just fix YY per batch in a balanced grid [25, 30, 35, 40, 45, 50, 55, 60, 65, 70].
    all_yy_sorted = sorted(yy_to_tid.keys())
    def _splits_cleanly(cc: int, yy_val: int) -> bool:
        """Return True iff ' {CC}{YY}' splits into exact tokens [' {CC}', '{YY}']."""
        toks = model.to_str_tokens(f" {cc}{yy_val:02d}", prepend_bos=False)
        return len(toks) == 2 and toks[0] == f" {cc}" and toks[1] == f"{yy_val:02d}"

    # Precompute valid (cc, yy) pairs where both {CC}{YY} and {CC}01 split cleanly
    valid_ccs_by_yy: dict[int, list[int]] = {}
    for yy in all_yy_sorted:
        ccs = [
            cc for cc in _CENTURIES
            if _splits_cleanly(cc, yy) and _splits_cleanly(cc, 1)
        ]
        if ccs:
            valid_ccs_by_yy[yy] = ccs

    target_yys = [25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
    target_yys = [yy for yy in target_yys if yy in valid_ccs_by_yy]
    if len(target_yys) < n_batches:
        valid_yys = [yy for yy in valid_yys if yy in valid_ccs_by_yy]
        target_yys = valid_yys[:: max(1, len(valid_yys) // n_batches)]

    batches: list = []
    dropped_len = 0
    total_gen = 0
    from src.tasks.base import TaskBatch

    for b_idx in range(n_batches):
        yy = target_yys[b_idx % len(target_yys)]
        valid_ccs = valid_ccs_by_yy[yy]
        correct_list = [yy_to_tid[y] for y in all_yy_sorted if y > yy]
        incorrect_list = [yy_to_tid[y] for y in all_yy_sorted if y <= yy]

        clean_list: list[torch.Tensor] = []
        corrupt_list: list[torch.Tensor] = []
        ref_len: int | None = None

        attempts = 0
        while len(clean_list) < batch_size and attempts < batch_size * 20:
            attempts += 1
            total_gen += 1
            noun = rng.choice(valid_nouns)
            cc = rng.choice(valid_ccs)
            clean_text = f"The {noun} lasted from the year {cc}{yy:02d} to the year {cc}"
            corrupt_text = f"The {noun} lasted from the year {cc}01 to the year {cc}"
            pair = encode_prompt_pair(model, clean_text, corrupt_text)
            if pair is None:
                dropped_len += 1
                continue
            ct, xt = pair
            if ref_len is None:
                ref_len = int(ct.shape[0])
            elif int(ct.shape[0]) != ref_len:
                dropped_len += 1
                continue
            clean_list.append(ct)
            corrupt_list.append(xt)

        if len(clean_list) < batch_size:
            raise RuntimeError(
                f"greater_than batch {b_idx} (yy={yy}) only produced {len(clean_list)}/{batch_size} examples"
            )

        batches.append(
            TaskBatch(
                task_name="greater_than",
                family="greater_than",
                batch_idx=b_idx,
                metric_type="prob_diff",
                clean_tokens=torch.stack(clean_list, dim=0).to(device),
                corrupted_tokens=torch.stack(corrupt_list, dim=0).to(device),
                correct_ids=torch.tensor(correct_list, dtype=torch.long, device=device),
                incorrect_ids=torch.tensor(incorrect_list, dtype=torch.long, device=device),
                seq_len=int(ref_len),
                metadata={"yy": yy},
            )
        )

    return TaskResult(
        task_name="greater_than",
        family="greater_than",
        metric_type="prob_diff",
        batches=batches,
        dropped_invalid_target=dropped_target,
        dropped_length_mismatch=dropped_len,
        dropped_batch_leftover=0,
        total_generated=total_gen,
    )
