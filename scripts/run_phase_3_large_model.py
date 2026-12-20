"""Preregistered Phase 3 larger-model sweep: EleutherAI/pythia-410m (408 components).

Tasks: ioi, antonym_adj, factual_capitals | Batches: 3 | Direction: denoise only.
Saves small .npz + .json tensors to data/phase_3_large/EleutherAI__pythia-410m/.
See reports/PREREGISTRATION_large_model.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_repo_root, resolve_device, seed_everything
from src.models.loader import enumerate_components, exhaustive_layer_steps, load_model, unload_model
from src.patching.features import compute_features, compute_ig_atp_scores
from src.patching.patch import compute_exhaustive_effects, get_cache_names, run_with_cache_and_metric
from src.tasks.registry import TASK_REGISTRY, build_task


def main() -> None:
    repo = get_repo_root()
    seed_everything(42)
    model_name = "EleutherAI/pythia-410m"
    tasks = ["ioi", "antonym_adj", "factual_capitals"]
    n_batches = 3
    batch_size = 24
    ig_steps = 5
    direction = "denoise"
    device = resolve_device("auto")

    out_dir = repo / "data" / "phase_3_large" / model_name.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Large Model] Loading {model_name} on {device} (float32)...")
    t0 = time.perf_counter()
    model = load_model(model_name, device=device, dtype=torch.float32)
    print(f"[Large Model] Loaded in {time.perf_counter() - t0:.1f}s")

    components = enumerate_components(model)
    comp_names = [c.name for c in components]
    exh_ls = exhaustive_layer_steps(model)
    cache_names = get_cache_names(model, include_resid_pre=True, include_pattern=True, include_embeddings=False)
    print(f"[Large Model] n_components={len(components)}, n_layers={model.cfg.n_layers}, n_heads={model.cfg.n_heads}, exh_ls={exh_ls}")

    summary: dict = {
        "model": model_name,
        "device": str(device),
        "n_components": len(components),
        "n_layers": int(model.cfg.n_layers),
        "n_heads": int(model.cfg.n_heads),
        "exhaustive_layer_steps": exh_ls,
        "n_batches": n_batches,
        "batch_size": batch_size,
        "direction": direction,
        "ig_steps": ig_steps,
        "tasks": {},
    }

    try:
        for tname in tasks:
            spec = TASK_REGISTRY[tname]
            tdir = out_dir / tname
            tdir.mkdir(parents=True, exist_ok=True)
            print(f"\n--- Task: {tname} ({spec.split}/{spec.family}) ---")
            tres = build_task(tname, model, n_batches=n_batches, batch_size=batch_size, seed=42, device=device)

            cleans, corrupts = [], []
            for batch in tres.batches:
                mc, c_cache = run_with_cache_and_metric(model, batch.clean_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names)
                mx, x_cache = run_with_cache_and_metric(model, batch.corrupted_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names)
                cleans.append(mc); corrupts.append(mx)

                eff, exh_sec, l_steps = compute_exhaustive_effects(
                    model, components, batch.clean_tokens, batch.corrupted_tokens,
                    c_cache, x_cache, batch.metric_type, batch.correct_ids, batch.incorrect_ids,
                    mc, mx, direction=direction, use_start_at_layer=True,
                )
                feats, feat_names, atp_sec = compute_features(
                    model, components, batch.clean_tokens, batch.corrupted_tokens,
                    c_cache, x_cache, batch.metric_type, batch.correct_ids, batch.incorrect_ids,
                    mc, mx, direction=direction,
                )
                ig_m, ig_s, ig_sec = compute_ig_atp_scores(
                    model, components, batch.clean_tokens, batch.corrupted_tokens,
                    c_cache, x_cache, batch.metric_type, batch.correct_ids, batch.incorrect_ids,
                    mc, mx, direction=direction, n_steps=ig_steps,
                )

                np.savez_compressed(
                    tdir / f"batch_{batch.batch_idx:02d}.npz",
                    effects_denoise=eff,
                    features_denoise=feats,
                    ig_atp_mean_denoise=ig_m,
                    ig_atp_std_denoise=ig_s,
                )
                meta = {
                    "model": model_name,
                    "task": tname,
                    "family": spec.family,
                    "split": spec.split,
                    "batch_idx": batch.batch_idx,
                    "batch_size": batch_size,
                    "seq_len": batch.seq_len,
                    "metric_type": batch.metric_type,
                    "metric_clean": float(mc),
                    "metric_corrupted": float(mx),
                    "feature_names": feat_names,
                    "component_names": comp_names,
                    "timing": {
                        "denoise": {
                            "exhaustive_sec": float(exh_sec),
                            "sec_per_probe": float(exh_sec / len(components)),
                            "atp_sec": float(atp_sec),
                            "ig_atp_sec": float(ig_sec),
                            "ig_steps": ig_steps,
                            "layer_steps": int(l_steps),
                        }
                    },
                }
                (tdir / f"batch_{batch.batch_idx:02d}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                del c_cache, x_cache
                print(f"  [done] batch {batch.batch_idx:02d} seq={batch.seq_len} margin={mc - mx:.3f} exh={exh_sec:.1f}s atp={atp_sec:.2f}s ig={ig_sec:.2f}s")

            summary["tasks"][tname] = {
                "family": spec.family,
                "split": spec.split,
                "margin_mean": float(np.mean(cleans) - np.mean(corrupts)),
                "status": "USABLE" if (np.mean(cleans) - np.mean(corrupts)) >= 0.5 else "LOW_MARGIN",
            }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[Large Model] Saved {out_dir / 'summary.json'}")
    finally:
        unload_model(model)


if __name__ == "__main__":
    main()
