"""Base task definitions, token validity checks, and length-grouped batching."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformer_lens import HookedTransformer


@dataclass
class TaskBatch:
    """A single length-grouped batch with NO left-padding."""

    task_name: str
    family: str
    batch_idx: int
    metric_type: str  # "logit_diff" or "prob_diff"
    clean_tokens: torch.Tensor  # (batch, seq_len)
    corrupted_tokens: torch.Tensor  # (batch, seq_len)
    correct_ids: torch.Tensor  # (batch,) or (batch, n_correct) or (n_correct,)
    incorrect_ids: torch.Tensor  # (batch,) or (batch, n_incorrect) or (n_incorrect,)
    seq_len: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """Collection of batches plus dropped-example accounting."""

    task_name: str
    family: str
    metric_type: str
    batches: list[TaskBatch]
    dropped_invalid_target: int = 0
    dropped_length_mismatch: int = 0
    dropped_batch_leftover: int = 0
    total_generated: int = 0


def single_token_id(model: HookedTransformer, text: str) -> int | None:
    """Return the token id if `text` encodes to exactly 1 token (no BOS), else None."""
    ids = model.to_tokens(text, prepend_bos=False)[0]
    if ids.numel() == 1:
        return int(ids[0].item())
    return None


def encode_prompt_pair(
    model: HookedTransformer,
    clean_text: str,
    corrupted_text: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Tokenize a (clean, corrupted) pair with BOS and check equal length."""
    clean_toks = model.to_tokens(clean_text, prepend_bos=True)[0]
    corrupt_toks = model.to_tokens(corrupted_text, prepend_bos=True)[0]
    if clean_toks.shape[0] != corrupt_toks.shape[0]:
        return None
    return clean_toks, corrupt_toks


def group_into_length_batches(
    examples: list[dict[str, Any]],
    task_name: str,
    family: str,
    metric_type: str,
    n_batches: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[TaskBatch], int]:
    """Group equal-length examples into length-homogeneous batches (no left-padding)."""
    by_len: dict[int, list[dict[str, Any]]] = {}
    for ex in examples:
        seq_len = int(ex["clean_tokens"].shape[0])
        by_len.setdefault(seq_len, []).append(ex)

    # Prefer lengths with more examples first so we use clean full batches
    ordered_lens = sorted(by_len.keys(), key=lambda L: len(by_len[L]), reverse=True)
    batches: list[TaskBatch] = []
    leftover = 0

    for seq_len in ordered_lens:
        bucket = by_len[seq_len]
        n_full = len(bucket) // batch_size
        for b in range(n_full):
            if len(batches) >= n_batches:
                break
            chunk = bucket[b * batch_size : (b + 1) * batch_size]
            clean_t = torch.stack([e["clean_tokens"] for e in chunk], dim=0).to(device)
            corrupt_t = torch.stack([e["corrupted_tokens"] for e in chunk], dim=0).to(device)
            correct_t = torch.stack([e["correct_ids"] for e in chunk], dim=0).to(device)
            incorrect_t = torch.stack([e["incorrect_ids"] for e in chunk], dim=0).to(device)
            batches.append(
                TaskBatch(
                    task_name=task_name,
                    family=family,
                    batch_idx=len(batches),
                    metric_type=metric_type,
                    clean_tokens=clean_t,
                    corrupted_tokens=corrupt_t,
                    correct_ids=correct_t,
                    incorrect_ids=incorrect_t,
                    seq_len=seq_len,
                )
            )
        used = min(n_full, n_batches) * batch_size
        leftover += max(0, len(bucket) - used)
        if len(batches) >= n_batches:
            break

    return batches, leftover
