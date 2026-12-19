"""Activation patching in both denoising and noising directions.

Patching directions (literal definitions from PROJECT_BRIEF.md):
- Denoising: run the corrupted prompt and at the chosen component insert the clean activation. (Sufficiency.)
  effect_denoise = (metric_patched - metric_corrupted) / (metric_clean - metric_corrupted)
- Noising: run the clean prompt and at the chosen component insert the corrupted activation. (Necessity.)
  effect_noise = (metric_clean - metric_patched) / (metric_clean - metric_corrupted)
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import torch
from transformer_lens import HookedTransformer

from src.models.loader import ComponentSpec, get_embedding_hook_names


def compute_metric(
    logits: torch.Tensor,
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute per-example task metric at the final (prediction) position.

    Args:
        logits: (batch, seq_len, d_vocab)
        metric_type: "logit_diff" or "prob_diff"
        correct_ids: (batch,) for logit_diff, or (batch, n_correct) / (n_correct,) for prob_diff
        incorrect_ids: (batch,) for logit_diff, or (batch, n_incorrect) / (n_incorrect,) for prob_diff

    Returns:
        Scalar mean metric across the batch.
    """
    final_logits = logits[:, -1, :]
    batch_idx = torch.arange(final_logits.shape[0], device=final_logits.device)

    if metric_type == "logit_diff":
        if correct_ids.ndim == 2:
            c_logits = final_logits[batch_idx.unsqueeze(1), correct_ids].mean(dim=-1)
        else:
            c_logits = final_logits[batch_idx, correct_ids]
        if incorrect_ids.ndim == 2:
            i_logits = final_logits[batch_idx.unsqueeze(1), incorrect_ids].mean(dim=-1)
        else:
            i_logits = final_logits[batch_idx, incorrect_ids]
        return (c_logits - i_logits).mean()

    if metric_type == "prob_diff":
        probs = torch.softmax(final_logits, dim=-1)
        if correct_ids.ndim == 1:
            c_probs = probs[:, correct_ids].sum(dim=-1)
        else:
            c_probs = probs[batch_idx.unsqueeze(1), correct_ids].sum(dim=-1)
        if incorrect_ids.ndim == 1:
            i_probs = probs[:, incorrect_ids].sum(dim=-1)
        else:
            i_probs = probs[batch_idx.unsqueeze(1), incorrect_ids].sum(dim=-1)
        return (c_probs - i_probs).mean()

    raise ValueError(f"Unknown metric_type: {metric_type!r}")


def normalize_effect(
    metric_patched: float,
    metric_clean: float,
    metric_corrupted: float,
    direction: str,
) -> float:
    """Compute normalised signed patching effect."""
    denom = metric_clean - metric_corrupted
    if abs(denom) < 1e-12:
        raise ValueError(f"metric_clean - metric_corrupted is too small: {denom}")
    if direction == "denoise":
        # effect_denoise = (metric_patched - metric_corrupted) / (metric_clean - metric_corrupted)
        return float((metric_patched - metric_corrupted) / denom)
    if direction == "noise":
        # effect_noise = (metric_clean - metric_patched) / (metric_clean - metric_corrupted)
        return float((metric_clean - metric_patched) / denom)
    raise ValueError(f"Unknown direction: {direction!r}")


def _make_component_hook(
    source_act: torch.Tensor,
    head: int | None,
) -> Callable:
    """Build a TransformerLens hook replacing one head (hook_z) or MLP (hook_mlp_out) at all positions."""
    if head is None:

        def hook_mlp(act: torch.Tensor, hook) -> torch.Tensor:
            return source_act.to(device=act.device, dtype=act.dtype)

        return hook_mlp

    def hook_head(act: torch.Tensor, hook) -> torch.Tensor:
        patched = act.clone()
        patched[:, :, head, :] = source_act[:, :, head, :].to(
            device=act.device, dtype=act.dtype
        )
        return patched

    return hook_head


def get_cache_names(
    model: HookedTransformer,
    include_resid_pre: bool = True,
    include_pattern: bool = False,
    include_embeddings: bool = False,
) -> list[str]:
    """Build the minimal list of hook names to cache in memory for one batch."""
    n_layers = int(model.cfg.n_layers)
    names: list[str] = []
    if include_embeddings:
        names.extend(get_embedding_hook_names(model))
    for layer in range(n_layers):
        if include_resid_pre:
            names.append(f"blocks.{layer}.hook_resid_pre")
        names.append(f"blocks.{layer}.attn.hook_z")
        names.append(f"blocks.{layer}.hook_mlp_out")
        if include_pattern:
            names.append(f"blocks.{layer}.attn.hook_pattern")
    return names


@torch.no_grad()
def run_with_cache_and_metric(
    model: HookedTransformer,
    tokens: torch.Tensor,
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
    cache_names: list[str],
) -> tuple[float, dict[str, torch.Tensor]]:
    """Run forward pass and return (metric, minimal_cache_dict)."""
    logits, cache = model.run_with_cache(
        tokens,
        names_filter=cache_names,
        return_type="logits",
    )
    metric = float(compute_metric(logits, metric_type, correct_ids, incorrect_ids).item())
    # Copy to plain dict of tensors and drop ActivationCache wrapper
    cache_dict = {k: v.detach() for k, v in cache.items()}
    return metric, cache_dict


@torch.no_grad()
def patch_single_component(
    model: HookedTransformer,
    base_tokens: torch.Tensor,
    base_cache: dict[str, torch.Tensor],
    source_cache: dict[str, torch.Tensor],
    component: ComponentSpec,
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
    metric_clean: float,
    metric_corrupted: float,
    direction: str,
    use_start_at_layer: bool = True,
) -> float:
    """Patch a single component and return its normalised signed effect."""
    hook_fn = _make_component_hook(source_cache[component.hook_name], component.head)
    fwd_hooks = [(component.hook_name, hook_fn)]

    if use_start_at_layer:
        resid_pre = base_cache[f"blocks.{component.layer}.hook_resid_pre"]
        logits = model.run_with_hooks(
            resid_pre,
            start_at_layer=component.layer,
            fwd_hooks=fwd_hooks,
            return_type="logits",
        )
    else:
        logits = model.run_with_hooks(
            base_tokens,
            fwd_hooks=fwd_hooks,
            return_type="logits",
        )

    metric_patched = float(
        compute_metric(logits, metric_type, correct_ids, incorrect_ids).item()
    )
    return normalize_effect(metric_patched, metric_clean, metric_corrupted, direction)


@torch.no_grad()
def patch_components_multi(
    model: HookedTransformer,
    base_tokens: torch.Tensor,
    source_cache: dict[str, torch.Tensor],
    components: Iterable[ComponentSpec],
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
    metric_clean: float,
    metric_corrupted: float,
    direction: str,
    include_embeddings: bool = False,
) -> float:
    """Patch a set of components (and optionally embeddings) in a single full forward pass."""
    # Group heads by layer so each hook_z tensor is replaced once cleanly
    heads_by_layer: dict[int, list[int]] = {}
    mlp_layers: list[int] = []
    for comp in components:
        if comp.is_mlp:
            mlp_layers.append(comp.layer)
        else:
            assert comp.head is not None
            heads_by_layer.setdefault(comp.layer, []).append(comp.head)

    fwd_hooks = []
    if include_embeddings:
        for emb_name in get_embedding_hook_names(model):
            src = source_cache[emb_name]

            def make_emb_hook(s: torch.Tensor) -> Callable:
                def _h(act: torch.Tensor, hook) -> torch.Tensor:
                    return s.to(device=act.device, dtype=act.dtype)

                return _h

            fwd_hooks.append((emb_name, make_emb_hook(src)))

    for layer, heads in heads_by_layer.items():
        hook_name = f"blocks.{layer}.attn.hook_z"
        src = source_cache[hook_name]

        def make_multi_head_hook(s: torch.Tensor, h_list: list[int]) -> Callable:
            def _h(act: torch.Tensor, hook) -> torch.Tensor:
                patched = act.clone()
                for h in h_list:
                    patched[:, :, h, :] = s[:, :, h, :].to(
                        device=act.device, dtype=act.dtype
                    )
                return patched

            return _h

        fwd_hooks.append((hook_name, make_multi_head_hook(src, heads)))

    for layer in mlp_layers:
        hook_name = f"blocks.{layer}.hook_mlp_out"
        src = source_cache[hook_name]

        def make_mlp_hook(s: torch.Tensor) -> Callable:
            def _h(act: torch.Tensor, hook) -> torch.Tensor:
                return s.to(device=act.device, dtype=act.dtype)

            return _h

        fwd_hooks.append((hook_name, make_mlp_hook(src)))

    logits = model.run_with_hooks(base_tokens, fwd_hooks=fwd_hooks, return_type="logits")
    metric_patched = float(
        compute_metric(logits, metric_type, correct_ids, incorrect_ids).item()
    )
    return normalize_effect(metric_patched, metric_clean, metric_corrupted, direction)


@torch.no_grad()
def compute_exhaustive_effects(
    model: HookedTransformer,
    components: list[ComponentSpec],
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    clean_cache: dict[str, torch.Tensor],
    corrupted_cache: dict[str, torch.Tensor],
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
    metric_clean: float,
    metric_corrupted: float,
    direction: str,
    use_start_at_layer: bool = True,
) -> tuple[np.ndarray, float, int]:
    """Exhaustively patch every component for one batch and direction.

    Returns:
        (effects [n_components], wall_clock_seconds, total_layer_steps)
    """
    n_layers = int(model.cfg.n_layers)
    if direction == "denoise":
        base_tokens, base_cache, source_cache = (
            corrupted_tokens,
            corrupted_cache,
            clean_cache,
        )
    elif direction == "noise":
        base_tokens, base_cache, source_cache = (
            clean_tokens,
            clean_cache,
            corrupted_cache,
        )
    else:
        raise ValueError(f"Unknown direction: {direction!r}")

    effects = np.zeros(len(components), dtype=np.float32)
    total_layer_steps = 0
    t0 = time.perf_counter()

    for comp in components:
        effects[comp.idx] = patch_single_component(
            model=model,
            base_tokens=base_tokens,
            base_cache=base_cache,
            source_cache=source_cache,
            component=comp,
            metric_type=metric_type,
            correct_ids=correct_ids,
            incorrect_ids=incorrect_ids,
            metric_clean=metric_clean,
            metric_corrupted=metric_corrupted,
            direction=direction,
            use_start_at_layer=use_start_at_layer,
        )
        total_layer_steps += n_layers - comp.layer

    elapsed = time.perf_counter() - t0
    return effects, elapsed, total_layer_steps
