"""Stage 0a patching sanity tests (GPT-2 small).

Anti-shortcut rule: never loosen these assertions or skip failures.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from src.config import resolve_device, seed_everything
from src.models.loader import enumerate_components, load_model, unload_model
from src.patching.features import compute_features
from src.patching.patch import (
    compute_exhaustive_effects,
    get_cache_names,
    patch_components_multi,
    patch_single_component,
    run_with_cache_and_metric,
)
from src.tasks.ioi import build_ioi_task


@pytest.fixture(scope="module")
def gpt2_env():
    seed_everything(42)
    device = resolve_device("auto")
    model = load_model("gpt2-small", device=device, dtype=torch.float32)
    components = enumerate_components(model)
    task = build_ioi_task(model, n_batches=1, batch_size=16, seed=42, device=device)
    batch = task.batches[0]
    cache_names = get_cache_names(
        model,
        include_resid_pre=True,
        include_pattern=True,
        include_embeddings=True,
    )
    m_clean, clean_cache = run_with_cache_and_metric(
        model, batch.clean_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names
    )
    m_corrupt, corrupt_cache = run_with_cache_and_metric(
        model, batch.corrupted_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names
    )
    yield {
        "model": model,
        "components": components,
        "batch": batch,
        "m_clean": m_clean,
        "m_corrupt": m_corrupt,
        "clean_cache": clean_cache,
        "corrupt_cache": corrupt_cache,
    }
    unload_model(model)


def test_clean_exceeds_corrupted(gpt2_env):
    assert gpt2_env["m_clean"] - gpt2_env["m_corrupt"] > 0.5, (
        f"IOI clean-corrupt margin too small: clean={gpt2_env['m_clean']:.4f}, "
        f"corrupt={gpt2_env['m_corrupt']:.4f}"
    )


@pytest.mark.parametrize("direction", ["denoise", "noise"])
def test_self_patch_is_zero(gpt2_env, direction):
    model = gpt2_env["model"]
    batch = gpt2_env["batch"]
    comps = gpt2_env["components"]
    if direction == "denoise":
        base_tokens, base_cache = batch.corrupted_tokens, gpt2_env["corrupt_cache"]
    else:
        base_tokens, base_cache = batch.clean_tokens, gpt2_env["clean_cache"]

    # Check a sample of heads and MLPs across layers (early, middle, late)
    sample = [comps[0], comps[12], comps[50], comps[64], comps[126], comps[-1]]
    for comp in sample:
        eff = patch_single_component(
            model=model,
            base_tokens=base_tokens,
            base_cache=base_cache,
            source_cache=base_cache,  # self-patch
            component=comp,
            metric_type=batch.metric_type,
            correct_ids=batch.correct_ids,
            incorrect_ids=batch.incorrect_ids,
            metric_clean=gpt2_env["m_clean"],
            metric_corrupted=gpt2_env["m_corrupt"],
            direction=direction,
            use_start_at_layer=True,
        )
        assert abs(eff) < 1e-4, f"Self-patch failed for {comp.name} ({direction}): {eff}"


@pytest.mark.parametrize("direction", ["denoise", "noise"])
def test_full_patch_with_embeddings_is_one(gpt2_env, direction):
    model = gpt2_env["model"]
    batch = gpt2_env["batch"]
    if direction == "denoise":
        base_tokens, source_cache = batch.corrupted_tokens, gpt2_env["clean_cache"]
    else:
        base_tokens, source_cache = batch.clean_tokens, gpt2_env["corrupt_cache"]

    eff = patch_components_multi(
        model=model,
        base_tokens=base_tokens,
        source_cache=source_cache,
        components=gpt2_env["components"],
        metric_type=batch.metric_type,
        correct_ids=batch.correct_ids,
        incorrect_ids=batch.incorrect_ids,
        metric_clean=gpt2_env["m_clean"],
        metric_corrupted=gpt2_env["m_corrupt"],
        direction=direction,
        include_embeddings=True,
    )
    assert abs(eff - 1.0) < 1e-4, f"Full-patch ({direction}) expected 1.0, got {eff:.6f}"


@pytest.mark.parametrize("direction", ["denoise", "noise"])
def test_start_at_layer_matches_full_forward(gpt2_env, direction):
    model = gpt2_env["model"]
    batch = gpt2_env["batch"]
    comps = gpt2_env["components"]
    if direction == "denoise":
        base_tokens, base_cache, source_cache = (
            batch.corrupted_tokens,
            gpt2_env["corrupt_cache"],
            gpt2_env["clean_cache"],
        )
    else:
        base_tokens, base_cache, source_cache = (
            batch.clean_tokens,
            gpt2_env["clean_cache"],
            gpt2_env["corrupt_cache"],
        )

    # Test early/mid/late heads and MLPs
    sample = [c for c in comps if c.name in {"L0H0", "L0_MLP", "L5H5", "L9H9", "L10H7", "L11_MLP"}]
    for comp in sample:
        e_fast = patch_single_component(
            model, base_tokens, base_cache, source_cache, comp,
            batch.metric_type, batch.correct_ids, batch.incorrect_ids,
            gpt2_env["m_clean"], gpt2_env["m_corrupt"], direction,
            use_start_at_layer=True,
        )
        e_full = patch_single_component(
            model, base_tokens, base_cache, source_cache, comp,
            batch.metric_type, batch.correct_ids, batch.incorrect_ids,
            gpt2_env["m_clean"], gpt2_env["m_corrupt"], direction,
            use_start_at_layer=False,
        )
        assert abs(e_fast - e_full) < 1e-4, (
            f"start_at_layer mismatch for {comp.name} ({direction}): fast={e_fast:.6f}, full={e_full:.6f}"
        )


def test_determinism_under_seed(gpt2_env):
    model = gpt2_env["model"]
    batch = gpt2_env["batch"]
    comp = next(c for c in gpt2_env["components"] if c.name == "L9H9")
    vals = []
    for _ in range(2):
        seed_everything(123)
        vals.append(
            patch_single_component(
                model, batch.corrupted_tokens, gpt2_env["corrupt_cache"], gpt2_env["clean_cache"],
                comp, batch.metric_type, batch.correct_ids, batch.incorrect_ids,
                gpt2_env["m_clean"], gpt2_env["m_corrupt"], "denoise", use_start_at_layer=True,
            )
        )
    assert vals[0] == vals[1]


def test_ioi_circuit_and_atp_correlation(gpt2_env):
    """Verify Wang et al. (2022) IOI name mover / negative name mover heads & AtP Spearman."""
    model = gpt2_env["model"]
    batch = gpt2_env["batch"]
    comps = gpt2_env["components"]
    by_name = {c.name: c.idx for c in comps}

    for direction in ("denoise", "noise"):
        effects, _, _ = compute_exhaustive_effects(
            model=model,
            components=comps,
            clean_tokens=batch.clean_tokens,
            corrupted_tokens=batch.corrupted_tokens,
            clean_cache=gpt2_env["clean_cache"],
            corrupted_cache=gpt2_env["corrupt_cache"],
            metric_type=batch.metric_type,
            correct_ids=batch.correct_ids,
            incorrect_ids=batch.incorrect_ids,
            metric_clean=gpt2_env["m_clean"],
            metric_corrupted=gpt2_env["m_corrupt"],
            direction=direction,
            use_start_at_layer=True,
        )
        feats, feat_names, _ = compute_features(
            model=model,
            components=comps,
            clean_tokens=batch.clean_tokens,
            corrupted_tokens=batch.corrupted_tokens,
            clean_cache=gpt2_env["clean_cache"],
            corrupted_cache=gpt2_env["corrupt_cache"],
            metric_type=batch.metric_type,
            correct_ids=batch.correct_ids,
            incorrect_ids=batch.incorrect_ids,
            metric_clean=gpt2_env["m_clean"],
            metric_corrupted=gpt2_env["m_corrupt"],
            direction=direction,
        )
        atp = feats[:, feat_names.index("atp_mean")]
        rho, _ = spearmanr(atp, effects)
        print(f"\n[IOI {direction}] AtP Spearman={rho:.4f}")
        for name in ("L9H9", "L9H6", "L10H0", "L10H7", "L11H10"):
            print(f"  {name}: effect={effects[by_name[name]]:+.4f}, atp={atp[by_name[name]]:+.4f}")

        # Name movers should have positive effect and rank in top 25 by |effect|
        top_25 = set(np.argsort(np.abs(effects))[-25:].tolist())
        assert by_name["L9H9"] in top_25, f"L9H9 not in top 25 ({direction})"
        assert effects[by_name["L9H9"]] > 0.0, f"L9H9 expected > 0 ({direction})"
        # Negative name movers should have negative signed effects
        assert effects[by_name["L10H7"]] < 0.0, f"L10H7 expected < 0 ({direction})"
        assert effects[by_name["L11H10"]] < 0.0, f"L11H10 expected < 0 ({direction})"
        # AtP should correlate meaningfully with exact patching
        assert rho > 0.5, f"AtP Spearman too low on IOI ({direction}): {rho:.4f}"
