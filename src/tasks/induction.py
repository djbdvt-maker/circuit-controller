"""Induction task on repeated random token sequences."""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from src.tasks.base import TaskBatch, TaskResult


def build_induction_task(
    model: HookedTransformer,
    n_batches: int = 10,
    batch_size: int = 24,
    seq_len: int = 16,
    seed: int = 42,
    device: torch.device | None = None,
) -> TaskResult:
    """Build repeated-token induction batches with logit_diff metric.

    Clean:     [BOS] + A + B + A        -> target token is B[0]
    Corrupted: [BOS] + A + B + A_prime  -> A_prime != A, breaks induction match
    Incorrect token: a distinct random token from the non-target portion of the vocab pool.
    """
    device = device or torch.device(model.cfg.device)
    gen = torch.Generator().manual_seed(seed)
    d_vocab = int(model.cfg.d_vocab)
    bos_id = model.tokenizer.bos_token_id
    if bos_id is None:
        bos_id = 0

    # Sample from well-behaved mid-range token ids (avoid special/control tokens)
    low = min(1000, d_vocab // 10)
    high = min(d_vocab - 1000, 30000)

    batches: list[TaskBatch] = []
    # Half-sequence length L so [BOS] + seg (L) + seg[:-1] (L-1) -> predict seg[last]?
    # Standard induction: [BOS] + rand_seq (L) + rand_seq[:L-1] -> predict rand_seq[L-1]
    # Actually simplest exact match:
    #   prefix = [BOS] + S[0..L-1]
    #   clean  = [BOS] + S[0..L-1] + S[0..L-2]  -> next token is S[L-1]
    #   corrupt = [BOS] + S[0..L-1] + R[0..L-2] -> next token is NOT S[L-1]
    half = seq_len
    total_len = 1 + half + (half - 1)

    for b_idx in range(n_batches):
        seg = torch.randint(low, high, (batch_size, half), generator=gen, dtype=torch.long)
        # Ensure corrupted tail uses tokens distinct from seg
        alt = torch.randint(low, high, (batch_size, half - 1), generator=gen, dtype=torch.long)
        alt = torch.where(alt == seg[:, : half - 1], (alt + 1) % (high - low) + low, alt)

        bos = torch.full((batch_size, 1), bos_id, dtype=torch.long)
        clean_toks = torch.cat([bos, seg, seg[:, : half - 1]], dim=1).to(device)
        corrupt_toks = torch.cat([bos, seg, alt], dim=1).to(device)

        correct_ids = seg[:, half - 1].to(device)
        incorrect_ids = torch.randint(low, high, (batch_size,), generator=gen, dtype=torch.long)
        incorrect_ids = torch.where(
            incorrect_ids == correct_ids.cpu(),
            (incorrect_ids + 7) % (high - low) + low,
            incorrect_ids,
        ).to(device)

        batches.append(
            TaskBatch(
                task_name="induction",
                family="induction",
                batch_idx=b_idx,
                metric_type="logit_diff",
                clean_tokens=clean_toks,
                corrupted_tokens=corrupt_toks,
                correct_ids=correct_ids,
                incorrect_ids=incorrect_ids,
                seq_len=total_len,
            )
        )

    return TaskResult(
        task_name="induction",
        family="induction",
        metric_type="logit_diff",
        batches=batches,
        total_generated=n_batches * batch_size,
    )
