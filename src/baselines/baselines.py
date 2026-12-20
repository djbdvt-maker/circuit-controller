"""Shared-interface baselines for Phase 1.

Baselines implemented:
1. random           - uniform random probe order (no backward overhead)
2. exhaustive       - probes all components (upper bound)
3. atp              - descending |atp_mean| (includes atp_sec overhead)
4. ig_atp           - descending |ig_atp_mean| (includes ig_atp_sec overhead)
5. act_diff_norm    - descending act_diff_norm_z (no backward overhead)
6. bandit_ucb       - adaptive layer-structured UCB bandit (no backward overhead)
7. ridge            - non-adaptive Ridge regressor on Phase 0 features (includes atp_sec + inference)
8. gbr              - non-adaptive GradientBoostingRegressor on Phase 0 features (includes atp_sec + inference)
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.env.probing_env import EpisodeData, OfflineProbingEnv, ProbingDataset


@dataclass
class BaselineResult:
    """Standardized output for running one baseline on one episode."""

    method: str
    probe_order: list[int]          # length <= n_components
    final_scores: np.ndarray        # (n_components,) signed or |effect| importance estimate
    # Cumulative costs at step t = 1..len(probe_order)
    cum_probes: np.ndarray          # (T,) int32
    cum_layer_steps: np.ndarray     # (T,) float32 (includes overhead_ls shifted right!)
    cum_wall_sec: np.ndarray        # (T,) float32 (includes overhead_sec shifted right!)
    overhead_layer_steps: float
    overhead_sec: float


class FeatureRegressorBaseline:
    """Non-adaptive scikit-learn regressor trained strictly on train models & families."""

    def __init__(self, name: str, estimator) -> None:
        self.name = name
        self.estimator = estimator

    def predict_abs(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        pred = self.estimator.predict(features).astype(np.float32)
        elapsed = time.perf_counter() - t0
        return pred, float(elapsed)


def fit_regressors(
    dataset: ProbingDataset,
    train_models: list[str],
    direction: str,
    seed: int = 42,
) -> dict[str, FeatureRegressorBaseline]:
    """Fit Ridge and GBR strictly on train-split tasks & train models to predict |effect|."""
    X_list, y_list = [], []
    pairs = dataset.list_pairs(models=train_models, task_splits=["train"])
    if not pairs:
        raise ValueError(f"No training pairs found for models={train_models}")

    for m, t in pairs:
        tc = dataset.entries[(m, t)]
        feats = tc.features[direction]  # (B, N, F)
        effs = tc.effects[direction]    # (B, N)
        # Predict |effect| using exact Phase 0 features
        X_list.append(feats.reshape(-1, feats.shape[-1]))
        y_list.append(np.abs(effs).reshape(-1))

    X_train = np.concatenate(X_list, axis=0)
    y_train = np.concatenate(y_list, axis=0)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=seed))
    ridge.fit(X_train, y_train)

    gbr = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=seed,
    )
    gbr.fit(X_train, y_train)

    return {
        "ridge": FeatureRegressorBaseline("ridge", ridge),
        "gbr": FeatureRegressorBaseline("gbr", gbr),
    }


def _layer_ucb_order(env: OfflineProbingEnv, episode: EpisodeData, seed: int, c: float = 0.25) -> tuple[list[int], float]:
    """Adaptive UCB bandit with a layer-structured prior (groups components by layer)."""
    t0 = time.perf_counter()
    # Deterministic independent RNG per (model, task, direction, seed)
    tag = f"{episode.model}|{episode.task}|{episode.direction}|{episode.batch_idx}|{seed}".encode("utf-8")
    rng = np.random.default_rng(zlib.crc32(tag))
    n = episode.n_components
    n_layers = episode.n_layers
    # Parse layer index from cost: cost = n_layers - L => L = n_layers - cost
    layers = (n_layers - episode.layer_step_costs).astype(np.int32)

    # Weak initial prior favoring later layers slightly (cheaper + often higher effect)
    layer_sum = np.zeros(n_layers, dtype=np.float64)
    layer_cnt = np.zeros(n_layers, dtype=np.float64)
    # Use a tiny prior count so real probes dominate quickly
    prior_mu = 0.05 * (np.arange(n_layers) / max(n_layers - 1, 1))
    probed = np.zeros(n, dtype=bool)
    order: list[int] = []

    for t in range(1, n + 1):
        best_a = -1
        best_score = -1e18
        total_t = float(t + 1)
        # Small deterministic noise for tie-breaking
        tie = rng.uniform(0.0, 1e-6, size=n)
        for a in range(n):
            if probed[a]:
                continue
            L = int(layers[a])
            mu = (prior_mu[L] + layer_sum[L]) / (1.0 + layer_cnt[L])
            bonus = c * np.sqrt(np.log(total_t) / (1.0 + layer_cnt[L]))
            score = mu + bonus + tie[a]
            if score > best_score:
                best_score = score
                best_a = a
        _, eff_abs, _, _ = env.step(best_a)
        probed[best_a] = True
        L = int(layers[best_a])
        layer_sum[L] += eff_abs
        layer_cnt[L] += 1.0
        order.append(best_a)

    elapsed = time.perf_counter() - t0
    return order, float(elapsed)


def run_baseline(
    method: str,
    env: OfflineProbingEnv,
    episode: EpisodeData,
    seed: int = 0,
    regressor: FeatureRegressorBaseline | None = None,
) -> BaselineResult:
    """Run one baseline across all n_components (full trajectory) so curves work at any budget."""
    env.reset(
        model=episode.model,
        task=episode.task,
        direction=episode.direction,
        seed=seed,
        batch_idx=episode.batch_idx,
        budget=episode.n_components,
    )
    n = episode.n_components
    fnames = episode.feature_names
    ls_per_sec = float(episode.timing["ls_per_sec"])
    sec_per_probe = float(episode.timing["sec_per_probe"])
    # Deterministic independent RNG per (model, task, direction, seed)
    tag = f"{episode.model}|{episode.task}|{episode.direction}|{episode.batch_idx}|{seed}".encode("utf-8")
    rng = np.random.default_rng(zlib.crc32(tag))

    overhead_sec = 0.0
    fallback_scores: np.ndarray

    if method == "random":
        order = rng.permutation(n).tolist()
        fallback_scores = np.zeros(n, dtype=np.float32)
    elif method == "exhaustive":
        order = list(range(n))
        fallback_scores = np.zeros(n, dtype=np.float32)
    elif method == "atp":
        atp = episode.features[:, fnames.index("atp_mean")]
        overhead_sec = float(episode.timing["atp_sec"])
        order = np.argsort(-np.abs(atp)).tolist()
        fallback_scores = np.abs(atp).astype(np.float32)
    elif method == "ig_atp":
        ig = episode.ig_atp_mean
        overhead_sec = float(episode.timing["ig_atp_sec"])
        order = np.argsort(-np.abs(ig)).tolist()
        fallback_scores = np.abs(ig).astype(np.float32)
    elif method == "act_diff_norm":
        diff_z = episode.features[:, fnames.index("act_diff_norm_z")]
        order = np.argsort(-diff_z).tolist()
        # Shift positive for ranking alongside |measured|
        fallback_scores = np.maximum(diff_z - float(diff_z.min()), 0.0).astype(np.float32)
    elif method == "bandit_ucb":
        order, bandit_sec = _layer_ucb_order(env, episode, seed=seed)
        overhead_sec = bandit_sec
        fallback_scores = np.zeros(n, dtype=np.float32)
    elif method in ("ridge", "gbr"):
        if regressor is None:
            raise ValueError(f"Method {method!r} requires a fitted regressor.")
        pred_abs, inf_sec = regressor.predict_abs(episode.features)
        # Fair overhead: AtP features require 1 fwd+bwd pass + regressor inference time
        overhead_sec = float(episode.timing["atp_sec"]) + inf_sec
        order = np.argsort(-pred_abs).tolist()
        fallback_scores = np.maximum(pred_abs, 0.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown baseline method: {method!r}")

    # For non-bandit methods, step through env in order
    if method != "bandit_ucb":
        for a in order:
            env.step(int(a))

    overhead_ls = overhead_sec * ls_per_sec
    ls_arr = episode.layer_step_costs[np.array(order, dtype=np.int32)]
    cum_probes = np.arange(1, n + 1, dtype=np.int32)
    cum_layer_steps = (np.cumsum(ls_arr) + overhead_ls).astype(np.float32)
    cum_wall_sec = (cum_probes.astype(np.float32) * sec_per_probe + overhead_sec).astype(np.float32)

    return BaselineResult(
        method=method,
        probe_order=order,
        final_scores=fallback_scores,
        cum_probes=cum_probes,
        cum_layer_steps=cum_layer_steps,
        cum_wall_sec=cum_wall_sec,
        overhead_layer_steps=float(overhead_ls),
        overhead_sec=float(overhead_sec),
    )
