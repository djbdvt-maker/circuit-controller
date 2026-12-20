"""Fast unit tests for Phase 1 offline env, baselines, LOO scoring, and compute accounting."""

from __future__ import annotations

import numpy as np
import pytest

from src.baselines import fit_regressors, run_baseline
from src.config import get_repo_root
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import compute_curve, evaluate_at_budget


@pytest.fixture(scope="module")
def dataset() -> ProbingDataset:
    return ProbingDataset(get_repo_root() / "data" / "stage_0b")


def test_dataset_loads_all_four_models(dataset: ProbingDataset) -> None:
    assert len(dataset.models) == 4
    assert len(dataset.entries) == 115
    assert dataset.entries[("EleutherAI/pythia-70m", "induction")].n_components == 54
    assert dataset.entries[("gpt2-small", "ioi")].n_components == 156


def test_loo_excludes_sampled_batch(dataset: ProbingDataset) -> None:
    ep = dataset.get_episode("gpt2-small", "ioi", "denoise", batch_idx=3)
    tc = dataset.entries[("gpt2-small", "ioi")]
    all_eff = tc.effects["denoise"]
    expected = np.delete(all_eff, 3, axis=0).mean(axis=0)
    assert np.allclose(ep.population_gt, expected, atol=1e-6)
    assert not np.allclose(ep.population_gt, ep.batch_effects, atol=1e-6)


def test_env_exhaustive_layer_steps_exact(dataset: ProbingDataset) -> None:
    env = OfflineProbingEnv(dataset)
    obs = env.reset("gpt2-small", "ioi", "denoise", batch_idx=0)
    assert obs["n_components"] == 156
    for i in range(156):
        obs, _, done, _ = env.step(i)
    assert done
    assert np.isclose(env.layer_steps_used, env.episode.exhaustive_layer_steps, atol=1e-4)
    with pytest.raises(ValueError, match="already probed"):
        env.step(0)


def test_all_baselines_and_overheads(dataset: ProbingDataset) -> None:
    env = OfflineProbingEnv(dataset)
    regs = fit_regressors(dataset, train_models=["gpt2-small", "EleutherAI/pythia-70m"], direction="denoise", seed=42)

    for model, task in [("EleutherAI/pythia-70m", "induction"), ("gpt2-small", "ioi")]:
        ep = dataset.get_episode(model, task, "denoise", batch_idx=0)
        results = {}
        for m in ("random", "exhaustive", "atp", "ig_atp", "act_diff_norm", "bandit_ucb", "ridge", "gbr"):
            reg = regs.get(m)
            res = run_baseline(m, env, ep, seed=0, regressor=reg)
            results[m] = res
            assert len(res.probe_order) == ep.n_components
            assert np.all(np.isfinite(res.final_scores))
            ev = evaluate_at_budget(res, ep, budget_frac=0.2, k=10)
            assert 0.0 <= ev["recall_combined"] <= 1.0
            curve = compute_curve(res, ep, k=10)
            assert 0.0 <= float(curve["auc_ls"]) <= 1.0

        assert results["random"].overhead_sec == 0.0
        assert results["atp"].overhead_sec > 0.0
        assert results["ig_atp"].overhead_sec > results["atp"].overhead_sec
        assert results["ridge"].overhead_sec >= results["atp"].overhead_sec
        assert results["gbr"].overhead_sec >= results["atp"].overhead_sec
