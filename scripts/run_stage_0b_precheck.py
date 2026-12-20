"""Stage 0b pre-check: validate all 30 tasks, verify IG-AtP(n_steps=1) == AtP,
and benchmark 1 task x 1 batch x 1 model x both directions before the full sweep.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_repo_root, load_config, resolve_device, resolve_dtype, seed_everything
from src.models.loader import enumerate_components, load_model, unload_model
from src.patching.features import compute_features, compute_ig_atp_scores
from src.patching.patch import (
    compute_exhaustive_effects,
    get_cache_names,
    run_with_cache_and_metric,
)
from src.tasks.registry import TASK_REGISTRY, build_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/stage_0b.yaml")
    parser.add_argument("--model", type=str, default="gpt2-small")
    parser.add_argument("--bench-task", type=str, default="ioi")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(repo_root / args.config)
    seed_everything(int(cfg["seed"]))

    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(cfg["dtype"])
    n_batches = int(cfg["n_batches"])
    batch_size = int(cfg["batch_size"])
    ig_steps = int(cfg["patching"]["ig_steps"])
    min_logit_margin = float(cfg["usability"]["min_margin_logit_diff"])
    min_prob_margin = float(cfg["usability"]["min_margin_prob_diff"])

    print(f"[Pre-check] Loading {args.model} on {device} ({dtype})...")
    model = load_model(args.model, device=device, dtype=dtype)
    components = enumerate_components(model)
    cache_names = get_cache_names(model, include_resid_pre=True, include_pattern=True, include_embeddings=False)

    results: dict = {
        "model": args.model,
        "device": str(device),
        "n_components": len(components),
        "n_tasks_total": len(TASK_REGISTRY),
        "ig_steps": ig_steps,
        "tasks": {},
    }

    usable_count = 0
    try:
        # 1. Task validity & usability check across all 30 tasks (fast: 1 forward per batch? Use batch 0..min(2,n_batches))
        print(f"\n=== Checking validity & usability for {len(TASK_REGISTRY)} tasks on {args.model} ===")
        for task_name, spec in TASK_REGISTRY.items():
            try:
                tres = build_task(task_name, model, n_batches=n_batches, batch_size=batch_size, seed=int(cfg["seed"]), device=device)
                if len(tres.batches) < n_batches:
                    status = "FAIL_BATCHES"
                    mean_margin = 0.0
                    mean_clean = 0.0
                    mean_corrupt = 0.0
                else:
                    # Measure margin across all batches with no_grad (very fast)
                    cleans, corrupts = [], []
                    with torch.no_grad():
                        for b in tres.batches:
                            mc, _ = run_with_cache_and_metric(
                                model, b.clean_tokens, b.metric_type, b.correct_ids, b.incorrect_ids, []
                            )
                            mx, _ = run_with_cache_and_metric(
                                model, b.corrupted_tokens, b.metric_type, b.correct_ids, b.incorrect_ids, []
                            )
                            cleans.append(mc)
                            corrupts.append(mx)
                    mean_clean = float(np.mean(cleans))
                    mean_corrupt = float(np.mean(corrupts))
                    mean_margin = mean_clean - mean_corrupt
                    thresh = min_prob_margin if tres.metric_type == "prob_diff" else min_logit_margin
                    status = "USABLE" if mean_margin >= thresh else "LOW_MARGIN"
                    if status == "USABLE":
                        usable_count += 1

                results["tasks"][task_name] = {
                    "family": spec.family,
                    "split": spec.split,
                    "metric_type": tres.metric_type,
                    "n_batches": len(tres.batches),
                    "seq_lens": sorted(set(b.seq_len for b in tres.batches)),
                    "metric_clean_mean": mean_clean,
                    "metric_corrupt_mean": mean_corrupt,
                    "margin_mean": mean_margin,
                    "dropped_invalid_target": tres.dropped_invalid_target,
                    "dropped_length_mismatch": tres.dropped_length_mismatch,
                    "dropped_batch_leftover": tres.dropped_batch_leftover,
                    "total_generated": tres.total_generated,
                    "status": status,
                }
                print(
                    f"  [{status:12s}] {task_name:20s} ({spec.split:5s}/{spec.family:16s}) "
                    f"batches={len(tres.batches):2d} clean={mean_clean:6.3f} corrupt={mean_corrupt:6.3f} "
                    f"margin={mean_margin:6.3f} drop(t/l/o)={tres.dropped_invalid_target}/{tres.dropped_length_mismatch}/{tres.dropped_batch_leftover}"
                )
            except Exception as e:
                results["tasks"][task_name] = {
                    "family": spec.family,
                    "split": spec.split,
                    "status": "ERROR",
                    "error": str(e),
                }
                print(f"  [ERROR       ] {task_name:20s} -> {e}")

        print(f"\nUsable on {args.model}: {usable_count}/{len(TASK_REGISTRY)}")

        # 2. Verify IG-AtP(n_steps=1) == AtP and benchmark 1 task x 1 batch x both directions
        print(f"\n=== Runtime pre-check: {args.bench_task} x 1 batch x {args.model} x both directions ===")
        tres = build_task(args.bench_task, model, n_batches=1, batch_size=batch_size, seed=int(cfg["seed"]), device=device)
        batch = tres.batches[0]
        m_clean, clean_cache = run_with_cache_and_metric(
            model, batch.clean_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names
        )
        m_corrupt, corrupt_cache = run_with_cache_and_metric(
            model, batch.corrupted_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names
        )

        bench: dict = {"task": args.bench_task, "seq_len": batch.seq_len, "directions": {}}
        total_1x1 = 0.0
        for d in ("denoise", "noise"):
            effects, exh_sec, l_steps = compute_exhaustive_effects(
                model, components, batch.clean_tokens, batch.corrupted_tokens,
                clean_cache, corrupt_cache, batch.metric_type,
                batch.correct_ids, batch.incorrect_ids, m_clean, m_corrupt,
                direction=d, use_start_at_layer=True,
            )
            feats, feat_names, atp_sec = compute_features(
                model, components, batch.clean_tokens, batch.corrupted_tokens,
                clean_cache, corrupt_cache, batch.metric_type,
                batch.correct_ids, batch.incorrect_ids, m_clean, m_corrupt,
                direction=d,
            )
            atp_mean = feats[:, feat_names.index("atp_mean")]
            ig1_mean, _, _ = compute_ig_atp_scores(
                model, components, batch.clean_tokens, batch.corrupted_tokens,
                clean_cache, corrupt_cache, batch.metric_type,
                batch.correct_ids, batch.incorrect_ids, m_clean, m_corrupt,
                direction=d, n_steps=1,
            )
            max_diff_ig1 = float(np.max(np.abs(atp_mean - ig1_mean)))
            _, _, ig_sec = compute_ig_atp_scores(
                model, components, batch.clean_tokens, batch.corrupted_tokens,
                clean_cache, corrupt_cache, batch.metric_type,
                batch.correct_ids, batch.incorrect_ids, m_clean, m_corrupt,
                direction=d, n_steps=ig_steps,
            )
            d_total = exh_sec + atp_sec + ig_sec
            total_1x1 += d_total
            bench["directions"][d] = {
                "exhaustive_sec": float(exh_sec),
                "atp_sec": float(atp_sec),
                "ig_atp_sec": float(ig_sec),
                "ig1_vs_atp_max_diff": max_diff_ig1,
                "total_sec": float(d_total),
                "layer_steps": int(l_steps),
            }
            print(
                f"  {d:8s}: exh={exh_sec:.2f}s atp={atp_sec:.2f}s ig({ig_steps})={ig_sec:.2f}s "
                f"total={d_total:.2f}s | max|IG(1)-AtP|={max_diff_ig1:.2e}"
            )

        n_models = len(cfg["models"]["train"]) + len(cfg["models"]["val"]) + len(cfg["models"]["test"])
        proj_hours_same_speed = (total_1x1 * n_batches * usable_count * n_models) / 3600.0
        bench["total_1x1_both_dirs_sec"] = float(total_1x1)
        bench["projected_full_sweep_hours_local_cpu"] = float(proj_hours_same_speed)
        results["benchmark"] = bench
        print(
            f"\nTotal 1 task x 1 batch x both dirs = {total_1x1:.2f}s\n"
            f"Projected full sweep ({usable_count} usable tasks x {n_batches} batches x {n_models} models, at this device speed): "
            f"{proj_hours_same_speed:.2f} hours"
        )

        safe_name = args.model.replace("/", "__")
        out_path = repo_root / cfg["paths"]["reports_dir"] / f"stage_0b_precheck_{safe_name}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved pre-check report to {out_path}")
    finally:
        unload_model(model)


if __name__ == "__main__":
    main()
