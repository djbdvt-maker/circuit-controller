"""Unit tests for Phase 2 permutation-invariant controller, masking, and training."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import get_repo_root
from src.controller import CircuitController, ControllerConfig
from src.controller.train import run_controller_episode, train_imitation, train_rl
from src.env import OfflineProbingEnv, ProbingDataset


@pytest.fixture(scope="module")
def dataset() -> ProbingDataset:
    return ProbingDataset(get_repo_root() / "data" / "stage_0b")


def test_permutation_equivariance_and_masking() -> None:
    cfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0)
    model = CircuitController(cfg).eval()
    torch.manual_seed(0)
    x = torch.randn(1, 54, cfg.in_dim)
    mask = torch.zeros(1, 54, dtype=torch.bool)
    mask[0, [0, 5, 10]] = True

    perm = torch.randperm(54)
    x_p = x[:, perm, :]
    mask_p = mask[:, perm]

    with torch.no_grad():
        logits, pred = model(x, mask)
        logits_p, pred_p = model(x_p, mask_p)

    assert torch.allclose(logits[:, perm], logits_p, atol=1e-4)
    assert torch.allclose(pred[:, perm], pred_p, atol=1e-4)
    assert (logits[0, [0, 5, 10]] < -1e8).all()


def test_parameter_count_regimes() -> None:
    tiny = CircuitController(ControllerConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64)).count_parameters()
    default = CircuitController(ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128)).count_parameters()
    large = CircuitController(ControllerConfig(d_model=96, n_heads=4, n_layers=3, d_ff=192)).count_parameters()
    assert 15_000 <= tiny <= 40_000
    assert 50_000 <= default <= 150_000
    assert 200_000 <= large <= 500_000


def test_imitation_rl_and_eval_smoke(dataset: ProbingDataset) -> None:
    pairs = [("EleutherAI/pythia-70m", "induction"), ("gpt2-small", "ioi")]
    model = CircuitController(ControllerConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64))
    h_im = train_imitation(model, dataset, pairs, direction="denoise", epochs=1, budget_frac=0.1, seed=0)
    assert len(h_im) == 1 and np.isfinite(h_im[0]["ce_loss"])

    h_rl = train_rl(model, dataset, pairs, direction="denoise", epochs=1, budget_frac=0.1, seed=0)
    assert len(h_rl) == 1 and np.isfinite(h_rl[0]["mean_return"])

    env = OfflineProbingEnv(dataset)
    ep = dataset.get_episode("gpt2-small", "ioi", "denoise", batch_idx=0)
    res = run_controller_episode(model, env, ep, budget_frac=0.2, seed=0)
    assert len(res.probe_order) == 156
    assert res.overhead_sec > ep.timing["atp_sec"]
