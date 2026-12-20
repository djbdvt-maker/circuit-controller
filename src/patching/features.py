"""Per-component feature extraction for Phase 0 (no raw head index, no use_attn_result)."""

from __future__ import annotations

import time

import numpy as np
import torch
from transformer_lens import HookedTransformer

from src.models.loader import ComponentSpec
from src.patching.patch import compute_metric

FEATURE_NAMES: list[str] = [
    "atp_mean",
    "atp_std",
    "act_diff_norm_z",
    "act_cosine_sim",
    "dla_z",
    "attn_entropy",
    "layer_depth",
    "is_mlp",
]


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - float(np.mean(arr))) / std).astype(np.float32)


def _compute_atp_scores(
    model: HookedTransformer,
    components: list[ComponentSpec],
    clean_cache: dict[str, torch.Tensor],
    corrupted_cache: dict[str, torch.Tensor],
    base_tokens: torch.Tensor,
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
    metric_clean: float,
    metric_corrupted: float,
    direction: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed Attribution Patching (AtP) score mean & std across batch.

    For denoising: gradient is evaluated at the corrupted run.
      AtP_denoise = grad_corrupt . (act_clean - act_corrupt) / (metric_clean - metric_corrupted)
    For noising: gradient is evaluated at the clean run.
      AtP_noise = -grad_clean . (act_corrupt - act_clean) / (metric_clean - metric_corrupted)
                = grad_clean . (act_clean - act_corrupt) / (metric_clean - metric_corrupted)
    """
    n_layers = int(model.cfg.n_layers)
    denom = metric_clean - metric_corrupted
    if abs(denom) < 1e-12:
        raise ValueError(f"metric_clean - metric_corrupted is too small: {denom}")

    # Collect activations needing gradients via backward hooks
    hook_names = []
    for layer in range(n_layers):
        hook_names.append(f"blocks.{layer}.attn.hook_z")
        hook_names.append(f"blocks.{layer}.hook_mlp_out")

    grads: dict[str, torch.Tensor] = {}

    def make_bwd_hook(name: str):
        def _bwd(grad: torch.Tensor, hook) -> None:
            grads[name] = grad.detach()

        return _bwd

    bwd_hooks = [(name, make_bwd_hook(name)) for name in hook_names]

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        with model.hooks(fwd_hooks=[], bwd_hooks=bwd_hooks):
            logits = model(base_tokens, return_type="logits")
            # Sum over batch? compute_metric takes mean; multiply by batch_size for per-example gradients
            metric_mean = compute_metric(logits, metric_type, correct_ids, incorrect_ids)
            batch_size = base_tokens.shape[0]
            (metric_mean * batch_size).backward()
    model.zero_grad(set_to_none=True)

    atp_mean = np.zeros(len(components), dtype=np.float32)
    atp_std = np.zeros(len(components), dtype=np.float32)

    for comp in components:
        g = grads[comp.hook_name]
        act_c = clean_cache[comp.hook_name]
        act_x = corrupted_cache[comp.hook_name]
        if comp.is_mlp:
            diff = (act_c - act_x).to(g.dtype)
            # (batch, seq, d_model) -> sum over seq and d_model per example
            per_ex = (g * diff).sum(dim=(1, 2)) / denom
        else:
            assert comp.head is not None
            diff = (act_c[:, :, comp.head, :] - act_x[:, :, comp.head, :]).to(g.dtype)
            gh = g[:, :, comp.head, :]
            # (batch, seq, d_head) -> sum over seq and d_head per example
            per_ex = (gh * diff).sum(dim=(1, 2)) / denom
        per_ex_np = per_ex.detach().cpu().numpy().astype(np.float32)
        atp_mean[comp.idx] = float(per_ex_np.mean())
        atp_std[comp.idx] = float(per_ex_np.std())

    if direction not in ("denoise", "noise"):
        raise ValueError(f"Unknown direction: {direction!r}")
    return atp_mean, atp_std


def compute_ig_atp_scores(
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
    n_steps: int = 5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Integrated-Gradients Attribution Patching (EAP-IG style, embedding interpolation).

    Interpolates input embeddings linearly from the base prompt toward the target prompt:
      - denoising: base = corrupted, target = clean, alpha = k / n_steps for k = 0..n_steps-1
      - noising:   base = clean, target = corrupted, alpha = k / n_steps for k = 0..n_steps-1

    Averages the per-component gradients across all `n_steps` interpolation points and multiplies
    by (act_clean - act_corrupt) / (metric_clean - metric_corrupted).
    Note: when n_steps == 1 (alpha = 0), this reduces identically to standard AtP.

    Returns:
        (ig_atp_mean, ig_atp_std, elapsed_seconds)
    """
    if direction not in ("denoise", "noise"):
        raise ValueError(f"Unknown direction: {direction!r}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")

    t0 = time.perf_counter()
    n_layers = int(model.cfg.n_layers)
    denom = metric_clean - metric_corrupted
    if abs(denom) < 1e-12:
        raise ValueError(f"metric_clean - metric_corrupted is too small: {denom}")

    # Compute clean and corrupted token embeddings once (detached)
    with torch.no_grad():
        embed_clean = model.embed(clean_tokens).detach()
        embed_corrupt = model.embed(corrupted_tokens).detach()

    if direction == "denoise":
        base_tokens = corrupted_tokens
        embed_base, embed_target = embed_corrupt, embed_clean
    else:
        base_tokens = clean_tokens
        embed_base, embed_target = embed_clean, embed_corrupt

    hook_names = []
    for layer in range(n_layers):
        hook_names.append(f"blocks.{layer}.attn.hook_z")
        hook_names.append(f"blocks.{layer}.hook_mlp_out")

    avg_grads: dict[str, torch.Tensor] = {}

    for step in range(n_steps):
        alpha = float(step) / float(n_steps)
        embed_interp = (embed_base + alpha * (embed_target - embed_base)).detach()

        step_grads: dict[str, torch.Tensor] = {}

        def _embed_hook(value: torch.Tensor, hook, _interp=embed_interp) -> torch.Tensor:
            return _interp

        def make_bwd_hook(name: str):
            def _bwd(grad: torch.Tensor, hook) -> None:
                step_grads[name] = grad.detach()

            return _bwd

        fwd_hooks = [("hook_embed", _embed_hook)]
        bwd_hooks = [(name, make_bwd_hook(name)) for name in hook_names]

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with model.hooks(fwd_hooks=fwd_hooks, bwd_hooks=bwd_hooks):
                logits = model(base_tokens, return_type="logits")
                metric_mean = compute_metric(logits, metric_type, correct_ids, incorrect_ids)
                batch_size = base_tokens.shape[0]
                (metric_mean * batch_size).backward()
        model.zero_grad(set_to_none=True)

        for name, g in step_grads.items():
            if name not in avg_grads:
                avg_grads[name] = g.clone()
            else:
                avg_grads[name].add_(g)

    for name in avg_grads:
        avg_grads[name].div_(float(n_steps))

    ig_mean = np.zeros(len(components), dtype=np.float32)
    ig_std = np.zeros(len(components), dtype=np.float32)

    for comp in components:
        g = avg_grads[comp.hook_name]
        act_c = clean_cache[comp.hook_name]
        act_x = corrupted_cache[comp.hook_name]
        if comp.is_mlp:
            diff = (act_c - act_x).to(g.dtype)
            per_ex = (g * diff).sum(dim=(1, 2)) / denom
        else:
            assert comp.head is not None
            diff = (act_c[:, :, comp.head, :] - act_x[:, :, comp.head, :]).to(g.dtype)
            gh = g[:, :, comp.head, :]
            per_ex = (gh * diff).sum(dim=(1, 2)) / denom
        per_ex_np = per_ex.detach().cpu().numpy().astype(np.float32)
        ig_mean[comp.idx] = float(per_ex_np.mean())
        ig_std[comp.idx] = float(per_ex_np.std())

    elapsed = time.perf_counter() - t0
    return ig_mean, ig_std, elapsed


@torch.no_grad()
def _compute_dla(
    model: HookedTransformer,
    components: list[ComponentSpec],
    clean_cache: dict[str, torch.Tensor],
    metric_type: str,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
) -> np.ndarray:
    """Direct Logit Attribution at the final position without `use_attn_result=True`.

    Projects `hook_z[:, -1, head, :]` through `W_O[layer, head]` for the final position only.
    For set-target tasks (`prob_diff`), uses the difference between mean logits of the
    correct and incorrect token sets.
    """
    W_U = model.W_U  # (d_model, d_vocab)
    batch_size = clean_cache[components[0].hook_name].shape[0]
    device = W_U.device

    # Build unembedding direction vector per example: (batch, d_model)
    if correct_ids.ndim == 1 and metric_type == "logit_diff":
        w_diff = (W_U[:, correct_ids] - W_U[:, incorrect_ids]).T  # (batch, d_model)
    else:
        c_ids = correct_ids.unsqueeze(0).expand(batch_size, -1) if correct_ids.ndim == 1 else correct_ids
        i_ids = incorrect_ids.unsqueeze(0).expand(batch_size, -1) if incorrect_ids.ndim == 1 else incorrect_ids
        w_c = W_U[:, c_ids].mean(dim=2).T  # (batch, d_model)
        w_i = W_U[:, i_ids].mean(dim=2).T  # (batch, d_model)
        w_diff = w_c - w_i

    dla = np.zeros(len(components), dtype=np.float32)
    for comp in components:
        if comp.is_mlp:
            vec = clean_cache[comp.hook_name][:, -1, :].to(device=device, dtype=w_diff.dtype)
        else:
            assert comp.head is not None
            z_last = clean_cache[comp.hook_name][:, -1, comp.head, :].to(
                device=device, dtype=w_diff.dtype
            )
            W_O = model.W_O[comp.layer, comp.head].to(device=device, dtype=w_diff.dtype)
            vec = z_last @ W_O  # (batch, d_model)
        scores = (vec * w_diff).sum(dim=-1)
        dla[comp.idx] = float(scores.mean().item())
    return dla


@torch.no_grad()
def _compute_activation_stats(
    components: list[ComponentSpec],
    clean_cache: dict[str, torch.Tensor],
    corrupted_cache: dict[str, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean ||act_clean - act_corrupt||, cosine similarity, and attention entropy."""
    n_comp = len(components)
    diff_norms = np.zeros(n_comp, dtype=np.float32)
    cos_sims = np.zeros(n_comp, dtype=np.float32)
    entropies = np.zeros(n_comp, dtype=np.float32)

    eps = 1e-8
    for comp in components:
        if comp.is_mlp:
            a_c = clean_cache[comp.hook_name]  # (batch, seq, d_model)
            a_x = corrupted_cache[comp.hook_name]
            entropies[comp.idx] = 0.0
        else:
            assert comp.head is not None
            a_c = clean_cache[comp.hook_name][:, :, comp.head, :]  # (batch, seq, d_head)
            a_x = corrupted_cache[comp.hook_name][:, :, comp.head, :]
            pat_key = f"blocks.{comp.layer}.attn.hook_pattern"
            if pat_key in clean_cache:
                p = clean_cache[pat_key][:, comp.head, :, :].clamp(min=eps)  # (batch, q_pos, k_pos)
                ent = -(p * torch.log(p)).sum(dim=-1).mean()
                entropies[comp.idx] = float(ent.item())

        diff_norms[comp.idx] = float((a_c - a_x).norm(dim=-1).mean().item())
        num = (a_c * a_x).sum(dim=-1)
        den = (a_c.norm(dim=-1) * a_x.norm(dim=-1)).clamp(min=eps)
        cos_sims[comp.idx] = float((num / den).mean().item())

    return diff_norms, cos_sims, entropies


def compute_features(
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
) -> tuple[np.ndarray, list[str], float]:
    """Compute (n_components, n_features) feature matrix for one batch and direction.

    Returns:
        (features [n_components, n_features], feature_names, atp_overhead_seconds)
    """
    t0 = time.perf_counter()
    base_tokens = corrupted_tokens if direction == "denoise" else clean_tokens
    atp_mean, atp_std = _compute_atp_scores(
        model=model,
        components=components,
        clean_cache=clean_cache,
        corrupted_cache=corrupted_cache,
        base_tokens=base_tokens,
        metric_type=metric_type,
        correct_ids=correct_ids,
        incorrect_ids=incorrect_ids,
        metric_clean=metric_clean,
        metric_corrupted=metric_corrupted,
        direction=direction,
    )
    atp_elapsed = time.perf_counter() - t0

    dla_raw = _compute_dla(
        model=model,
        components=components,
        clean_cache=clean_cache,
        metric_type=metric_type,
        correct_ids=correct_ids,
        incorrect_ids=incorrect_ids,
    )
    diff_norms, cos_sims, entropies = _compute_activation_stats(
        components=components,
        clean_cache=clean_cache,
        corrupted_cache=corrupted_cache,
    )

    depths = np.array([c.layer_depth for c in components], dtype=np.float32)
    is_mlp = np.array([1.0 if c.is_mlp else 0.0 for c in components], dtype=np.float32)

    features = np.stack(
        [
            atp_mean,
            atp_std,
            _zscore(diff_norms),
            cos_sims,
            _zscore(dla_raw),
            entropies,
            depths,
            is_mlp,
        ],
        axis=-1,
    ).astype(np.float32)

    return features, list(FEATURE_NAMES), atp_elapsed
