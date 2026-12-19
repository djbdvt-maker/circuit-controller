"""Indirect Object Identification (IOI) task following Wang et al. (2022)."""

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

# Candidate single-token names (tested against active tokenizer with leading space)
_CANDIDATE_NAMES = [
    "Mary", "John", "Anna", "Paul", "Mark", "Lisa", "Sara", "Mike",
    "Adam", "Alan", "Alex", "Bill", "Carl", "Cole", "Dan", "Dave",
    "Eric", "Evan", "Frank", "Greg", "Jack", "Jake", "Jane", "Jeff",
    "Jill", "Joel", "Kate", "Kyle", "Luke", "Matt", "Nick", "Owen",
    "Ryan", "Sam", "Sean", "Tom", "Will", "Amy", "Ben", "Bob",
    "Chris", "David", "Emma", "Grace", "Helen", "James", "Laura", "Linda",
    "Maria", "Peter", "Rachel", "Robert", "Scott", "Simon", "Steve", "Susan",
]

_TEMPLATES = [
    "When {A} and {B} went to the store, {C} gave a drink to",
    "When {A} and {B} went to the park, {C} gave a bottle to",
    "When {A} and {B} went to the shop, {C} handed the book to",
    "After {A} and {B} left the office, {C} gave a bag to",
    "While {A} and {B} were at the house, {C} gave the letter to",
    "Then, {A} and {B} went to the store. {C} gave a drink to",
]


def build_ioi_task(
    model: HookedTransformer,
    n_batches: int = 10,
    batch_size: int = 24,
    seed: int = 42,
    device: torch.device | None = None,
) -> TaskResult:
    """Build length-grouped IOI batches using ABC corruption (clean: IO, S, S; corrupt: A, B, C)."""
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)

    valid_names: list[tuple[str, int]] = []
    dropped_target = 0
    for name in _CANDIDATE_NAMES:
        tid = single_token_id(model, f" {name}")
        if tid is not None:
            valid_names.append((name, tid))
        else:
            dropped_target += 1

    if len(valid_names) < 5:
        raise ValueError(f"Not enough single-token names for IOI: {len(valid_names)}")

    target_total = n_batches * batch_size
    max_attempts = target_total * 20
    dropped_len = 0
    total_gen = 0
    examples: list[dict] = []

    # Generate examples grouped mostly from templates of matching lengths
    for _ in range(max_attempts):
        if len(examples) >= target_total + batch_size * 4:
            break
        total_gen += 1
        tmpl = rng.choice(_TEMPLATES)
        sampled = rng.sample(valid_names, 5)
        (io_name, io_id), (s_name, s_id), (c1, _), (c2, _), (c3, _) = sampled

        # Randomise order of IO and S in first clause (ABBA vs BABA)
        if rng.random() < 0.5:
            clean_text = tmpl.format(A=io_name, B=s_name, C=s_name)
        else:
            clean_text = tmpl.format(A=s_name, B=io_name, C=s_name)
        corrupt_text = tmpl.format(A=c1, B=c2, C=c3)

        pair = encode_prompt_pair(model, clean_text, corrupt_text)
        if pair is None:
            dropped_len += 1
            continue
        clean_toks, corrupt_toks = pair
        examples.append(
            {
                "clean_tokens": clean_toks,
                "corrupted_tokens": corrupt_toks,
                "correct_ids": torch.tensor(io_id, dtype=torch.long),
                "incorrect_ids": torch.tensor(s_id, dtype=torch.long),
            }
        )

    batches, leftover = group_into_length_batches(
        examples=examples,
        task_name="ioi",
        family="ioi",
        metric_type="logit_diff",
        n_batches=n_batches,
        batch_size=batch_size,
        device=device,
    )
    if len(batches) < n_batches:
        raise RuntimeError(
            f"IOI only produced {len(batches)}/{n_batches} full batches (generated={total_gen})"
        )

    return TaskResult(
        task_name="ioi",
        family="ioi",
        metric_type="logit_diff",
        batches=batches,
        dropped_invalid_target=dropped_target,
        dropped_length_mismatch=dropped_len,
        dropped_batch_leftover=leftover,
        total_generated=total_gen,
    )
