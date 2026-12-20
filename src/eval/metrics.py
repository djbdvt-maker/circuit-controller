"""Phase 1 evaluation metrics, compute accounting, and recall-vs-cost curves."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from src.baselines.baselines import BaselineResult
from src.env.probing_env import EpisodeData


def recall_at_k_combined(
    est_abs: np.ndarray,
    true_abs: np.ndarray,
    k: int,
) -> float:
    """Primary recall@k: overlap of top-k estimated vs top-k true |effect|."""
    k = max(1, min(int(k), len(true_abs)))
    top_true = set(np.argsort(-true_abs)[:k].tolist())
    top_est = set(np.argsort(-est_abs)[:k].tolist())
    return float(len(top_true & top_est)) / float(k)


def recall_at_k_probed_only(
    probed_indices: list[int] | np.ndarray,
    true_abs: np.ndarray,
    k: int,
) -> float:
    """Secondary recall@k: fraction of true top-k contained in the probed set."""
    k = max(1, min(int(k), len(true_abs)))
    top_true = set(np.argsort(-true_abs)[:k].tolist())
    probed_set = set(int(i) for i in probed_indices)
    return float(len(top_true & probed_set)) / float(k)


def evaluate_at_budget(
    res: BaselineResult,
    episode: EpisodeData,
    budget_frac: float,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate a BaselineResult at a fixed probe-count budget fraction (e.g. 0.2)."""
    n = episode.n_components
    b = max(1, min(int(round(budget_frac * n)), n))
    probed = res.probe_order[:b]

    est_abs = res.final_scores.copy()
    batch_abs = np.abs(episode.batch_effects)
    pop_abs = np.abs(episode.population_gt)
    for idx in probed:
        est_abs[idx] = batch_abs[idx]

    sp = float(spearmanr(est_abs, pop_abs).statistic)
    if np.isnan(sp):
        sp = 0.0

    return {
        "recall_combined": recall_at_k_combined(est_abs, pop_abs, k),
        "recall_probed": recall_at_k_probed_only(probed, pop_abs, k),
        "recall_batch_secondary": recall_at_k_combined(est_abs, batch_abs, k),
        "spearman_abs": sp,
        "probes_frac": float(b) / float(n),
        "layer_steps_frac": float(res.cum_layer_steps[b - 1]) / float(episode.exhaustive_layer_steps),
        "wall_sec_frac": float(res.cum_wall_sec[b - 1]) / float(max(episode.timing["exhaustive_sec"], 1e-9)),
    }


def compute_curve(
    res: BaselineResult,
    episode: EpisodeData,
    k: int = 10,
    grid: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute recall-vs-cost curves (combined & probed-only) along probes, layer-steps, wall-clock.

    Overheads are strictly included: a method with overhead shifts right on the cost axis,
    so at cost fraction `x < overhead_frac` its recall is 0.0 (not yet produced).
    """
    if grid is None:
        grid = np.linspace(0.0, 1.0, 21)

    n = episode.n_components
    batch_abs = np.abs(episode.batch_effects)
    pop_abs = np.abs(episode.population_gt)
    k_eff = max(1, min(int(k), n))
    top_true = set(np.argsort(-pop_abs)[:k_eff].tolist())

    # Evaluate recall at every step t = 1..n incrementally
    est_abs = res.final_scores.copy()
    rec_comb = np.zeros(n, dtype=np.float32)
    rec_prob = np.zeros(n, dtype=np.float32)
    hits = 0
    for t, idx in enumerate(res.probe_order):
        est_abs[idx] = batch_abs[idx]
        if idx in top_true:
            hits += 1
        rec_prob[t] = float(hits) / float(k_eff)
        top_est = set(np.argsort(-est_abs)[:k_eff].tolist())
        rec_comb[t] = float(len(top_true & top_est)) / float(k_eff)

    x_probes = res.cum_probes.astype(np.float64) / float(n)
    x_ls = res.cum_layer_steps.astype(np.float64) / float(episode.exhaustive_layer_steps)
    x_wall = res.cum_wall_sec.astype(np.float64) / float(max(episode.timing["exhaustive_sec"], 1e-9))

    def _interp_on_grid(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Before first completed step (including overhead region), recall = 0.0
        # After last step (x > x[-1]), recall stays at y[-1]
        return np.interp(grid, x, y, left=0.0, right=float(y[-1])).astype(np.float32)

    def _cost_to_target(x: np.ndarray, y: np.ndarray, target: float) -> float:
        hits_idx = np.where(y >= target)[0]
        if len(hits_idx) == 0:
            return float("nan")
        return float(x[hits_idx[0]])

    c_probes = _interp_on_grid(x_probes, rec_comb)
    c_ls = _interp_on_grid(x_ls, rec_comb)
    c_wall = _interp_on_grid(x_wall, rec_comb)
    p_ls = _interp_on_grid(x_ls, rec_prob)

    return {
        "grid": grid,
        "comb_probes": c_probes,
        "comb_ls": c_ls,
        "comb_wall": c_wall,
        "probed_ls": p_ls,
        "auc_probes": float(np.trapz(c_probes, grid)),
        "auc_ls": float(np.trapz(c_ls, grid)),
        "auc_wall": float(np.trapz(c_wall, grid)),
        "cost80_probes": _cost_to_target(x_probes, rec_comb, 0.8),
        "cost90_probes": _cost_to_target(x_probes, rec_comb, 0.9),
        "cost80_ls": _cost_to_target(x_ls, rec_comb, 0.8),
        "cost90_ls": _cost_to_target(x_ls, rec_comb, 0.9),
    }


def mean_ci95(values: list[float] | np.ndarray) -> tuple[float, float]:
    """Return (mean, half-width of 95% normal CI) ignoring NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), 0.0
    mu = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    return mu, 1.96 * se
