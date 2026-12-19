"""Noise-floor and AtP sanity-ceiling evaluation for Phase 0."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def topk_indices(effects: np.ndarray, k: int) -> set[int]:
    """Return indices of the top-k components by |effect|."""
    k = min(max(1, k), len(effects))
    return set(np.argsort(np.abs(effects))[-k:].tolist())


def compute_noise_floor(
    per_batch_effects: np.ndarray,
    ks: list[int],
    top_frac: float = 0.10,
) -> dict[str, dict[str, float]]:
    """Compute batch-to-batch top-k overlap across batches (and leave-one-out ceiling).

    Args:
        per_batch_effects: shape (n_batches, n_components), signed effects.
        ks: fixed k values (e.g. [5, 10, 20]).
        top_frac: fractional k (e.g. 0.10 for top 10%).

    Returns:
        Dict keyed by k label (e.g. "k=5", "k=top10pct(16)") with:
          - pairwise_overlap_mean
          - pairwise_overlap_std
          - loo_recall_ceiling_mean  (batch b's top-k vs mean-of-other-batches top-k)
          - loo_recall_ceiling_std
    """
    n_batches, n_comp = per_batch_effects.shape
    k_entries: list[tuple[str, int]] = [(f"k={k}", k) for k in ks]
    k_frac = max(5, int(round(top_frac * n_comp)))
    k_entries.append((f"top{int(round(top_frac * 100))}pct({k_frac})", k_frac))

    results: dict[str, dict[str, float]] = {}
    for label, k in k_entries:
        batch_sets = [topk_indices(per_batch_effects[b], k) for b in range(n_batches)]
        pair_overlaps: list[float] = []
        for i in range(n_batches):
            for j in range(i + 1, n_batches):
                pair_overlaps.append(len(batch_sets[i] & batch_sets[j]) / float(k))

        loo_recalls: list[float] = []
        for b in range(n_batches):
            others = np.delete(per_batch_effects, b, axis=0)
            pop_gt = others.mean(axis=0)
            pop_set = topk_indices(pop_gt, k)
            loo_recalls.append(len(batch_sets[b] & pop_set) / float(k))

        results[label] = {
            "k": int(k),
            "pairwise_overlap_mean": float(np.mean(pair_overlaps)) if pair_overlaps else 1.0,
            "pairwise_overlap_std": float(np.std(pair_overlaps)) if pair_overlaps else 0.0,
            "loo_recall_ceiling_mean": float(np.mean(loo_recalls)),
            "loo_recall_ceiling_std": float(np.std(loo_recalls)),
        }
    return results


def compute_atp_ceiling(
    per_batch_effects: np.ndarray,
    per_batch_atp: np.ndarray,
    ks: list[int],
    top_frac: float = 0.10,
) -> dict[str, float]:
    """Compute AtP ranking sanity ceiling against leave-one-out population ground truth.

    Reports Spearman correlation (signed & abs) and recall@k of AtP |score| ranking.
    """
    n_batches, n_comp = per_batch_effects.shape
    spearman_signed: list[float] = []
    spearman_abs: list[float] = []
    k_frac = max(5, int(round(top_frac * n_comp)))
    k_map = {f"k={k}": k for k in ks}
    k_map[f"top{int(round(top_frac * 100))}pct({k_frac})"] = k_frac
    recalls: dict[str, list[float]] = {label: [] for label in k_map}

    for b in range(n_batches):
        others = np.delete(per_batch_effects, b, axis=0)
        pop_gt = others.mean(axis=0)
        atp = per_batch_atp[b]
        r_s, _ = spearmanr(atp, pop_gt)
        r_a, _ = spearmanr(np.abs(atp), np.abs(pop_gt))
        spearman_signed.append(float(r_s) if not np.isnan(r_s) else 0.0)
        spearman_abs.append(float(r_a) if not np.isnan(r_a) else 0.0)

        for label, k in k_map.items():
            pred_set = topk_indices(atp, k)
            true_set = topk_indices(pop_gt, k)
            recalls[label].append(len(pred_set & true_set) / float(k))

    out: dict[str, float] = {
        "spearman_signed_mean": float(np.mean(spearman_signed)),
        "spearman_signed_std": float(np.std(spearman_signed)),
        "spearman_abs_mean": float(np.mean(spearman_abs)),
        "spearman_abs_std": float(np.std(spearman_abs)),
    }
    for label, vals in recalls.items():
        out[f"recall_{label}_mean"] = float(np.mean(vals))
        out[f"recall_{label}_std"] = float(np.std(vals))
    return out
