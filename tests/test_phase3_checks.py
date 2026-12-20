"""Required sanity tests from Phase 3 follow-up item A1:
(a) uniformly random policy through OfflineProbingEnv gives probed recall ~= probes / n_components
(b) scripted oracle policy gives probed recall == 1.0 (when budget >= k)
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import get_repo_root
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import recall_at_k_probed_only


@pytest.fixture(scope="module")
def dataset() -> ProbingDataset:
    return ProbingDataset(get_repo_root() / "data" / "stage_0b")


def test_random_policy_probed_recall_matches_fraction(dataset: ProbingDataset) -> None:
    env = OfflineProbingEnv(dataset)
    recalls = []
    n_trials = 200
    budget_frac = 0.2
    for s in range(n_trials):
        obs = env.reset("gpt2-small", "ioi", "denoise", batch_idx=s % 10, seed=s)
        ep = env.episode
        assert ep is not None
        b = int(round(budget_frac * ep.n_components))
        rng = np.random.default_rng(10000 + s)
        order = rng.permutation(ep.n_components)[:b].tolist()
        for a in order:
            env.step(int(a))
        recalls.append(recall_at_k_probed_only(order, np.abs(ep.population_gt), k=10))
    expected = b / float(ep.n_components)
    mean_rec = float(np.mean(recalls))
    assert abs(mean_rec - expected) < 0.03, f"expected ~{expected:.3f}, got {mean_rec:.3f}"


def test_oracle_policy_probed_recall_is_one(dataset: ProbingDataset) -> None:
    env = OfflineProbingEnv(dataset)
    for model, task in [("gpt2-small", "ioi"), ("EleutherAI/pythia-70m", "induction")]:
        env.reset(model, task, "denoise", batch_idx=0, seed=0)
        ep = env.episode
        assert ep is not None
        b = int(round(0.2 * ep.n_components))
        oracle_order = np.argsort(-np.abs(ep.population_gt))[:b].tolist()
        for a in oracle_order:
            env.step(int(a))
        rec = recall_at_k_probed_only(oracle_order, np.abs(ep.population_gt), k=10)
        assert rec == 1.0, f"Oracle expected 1.0, got {rec}"
