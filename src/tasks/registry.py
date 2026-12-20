"""Central registry mapping Stage 0a/0b task names to (family, split, builder)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from transformer_lens import HookedTransformer

from src.tasks.base import TaskResult
from src.tasks.families import (
    build_antonym_adj,
    build_antonym_dir,
    build_antonym_verb,
    build_bracket_parens,
    build_bracket_quotes,
    build_copy_list_first,
    build_copy_list_last,
    build_copy_word,
    build_docstring_return,
    build_factual_capitals,
    build_factual_currencies,
    build_factual_languages,
    build_greater_than_range,
    build_induction_gap,
    build_induction_short,
    build_ioi_question,
    build_ioi_thanks,
    build_kv_lookup,
    build_pronoun_poss,
    build_pronoun_subj,
    build_sentiment_food,
    build_sentiment_movie,
    build_successor_day,
    build_successor_month,
    build_sv_has_have,
    build_sv_is_are,
    build_sv_was_were,
)
from src.tasks.greater_than import build_greater_than_task
from src.tasks.induction import build_induction_task
from src.tasks.ioi import build_ioi_task


@dataclass(frozen=True)
class TaskSpec:
    name: str
    family: str
    split: str  # "train", "val", or "test" (held-out family)
    builder: Callable[..., TaskResult]


TASK_REGISTRY: dict[str, TaskSpec] = {
    # --- TRAIN FAMILIES (6 families, 16 tasks) ---
    "ioi": TaskSpec("ioi", "ioi", "train", build_ioi_task),
    "ioi_thanks": TaskSpec("ioi_thanks", "ioi", "train", build_ioi_thanks),
    "ioi_question": TaskSpec("ioi_question", "ioi", "train", build_ioi_question),
    "greater_than": TaskSpec("greater_than", "greater_than", "train", build_greater_than_task),
    "greater_than_range": TaskSpec("greater_than_range", "greater_than", "train", build_greater_than_range),
    "induction": TaskSpec("induction", "induction", "train", build_induction_task),
    "induction_short": TaskSpec("induction_short", "induction", "train", build_induction_short),
    "induction_gap": TaskSpec("induction_gap", "induction", "train", build_induction_gap),
    "copy_word": TaskSpec("copy_word", "copying", "train", build_copy_word),
    "copy_list_first": TaskSpec("copy_list_first", "copying", "train", build_copy_list_first),
    "copy_list_last": TaskSpec("copy_list_last", "copying", "train", build_copy_list_last),
    "sv_is_are": TaskSpec("sv_is_are", "sv_agreement", "train", build_sv_is_are),
    "sv_was_were": TaskSpec("sv_was_were", "sv_agreement", "train", build_sv_was_were),
    "sv_has_have": TaskSpec("sv_has_have", "sv_agreement", "train", build_sv_has_have),
    "successor_month": TaskSpec("successor_month", "successor", "train", build_successor_month),
    "successor_day": TaskSpec("successor_day", "successor", "train", build_successor_day),
    # --- VAL FAMILIES (3 families, 7 tasks) ---
    "antonym_adj": TaskSpec("antonym_adj", "antonym", "val", build_antonym_adj),
    "antonym_dir": TaskSpec("antonym_dir", "antonym", "val", build_antonym_dir),
    "antonym_verb": TaskSpec("antonym_verb", "antonym", "val", build_antonym_verb),
    "bracket_parens": TaskSpec("bracket_parens", "bracket_matching", "val", build_bracket_parens),
    "bracket_quotes": TaskSpec("bracket_quotes", "bracket_matching", "val", build_bracket_quotes),
    "sentiment_movie": TaskSpec("sentiment_movie", "sentiment_flip", "val", build_sentiment_movie),
    "sentiment_food": TaskSpec("sentiment_food", "sentiment_flip", "val", build_sentiment_food),
    # --- HELD-OUT FAMILIES (3 families, 7 tasks) ---
    "factual_capitals": TaskSpec("factual_capitals", "factual_recall", "test", build_factual_capitals),
    "factual_languages": TaskSpec("factual_languages", "factual_recall", "test", build_factual_languages),
    "factual_currencies": TaskSpec("factual_currencies", "factual_recall", "test", build_factual_currencies),
    "pronoun_subj": TaskSpec("pronoun_subj", "gender_pronoun", "test", build_pronoun_subj),
    "pronoun_poss": TaskSpec("pronoun_poss", "gender_pronoun", "test", build_pronoun_poss),
    "docstring_return": TaskSpec("docstring_return", "docstring_arg", "test", build_docstring_return),
    "kv_lookup": TaskSpec("kv_lookup", "docstring_arg", "test", build_kv_lookup),
}


def build_task(
    task_name: str,
    model: HookedTransformer,
    n_batches: int = 10,
    batch_size: int = 24,
    seed: int = 42,
    device: torch.device | None = None,
) -> TaskResult:
    if task_name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task {task_name!r}. Known: {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[task_name].builder(
        model,
        n_batches=n_batches,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )


def get_split_summary() -> dict[str, dict[str, list[str]]]:
    summary: dict[str, dict[str, list[str]]] = {"train": {}, "val": {}, "test": {}}
    for spec in TASK_REGISTRY.values():
        summary[spec.split].setdefault(spec.family, []).append(spec.name)
    return summary
