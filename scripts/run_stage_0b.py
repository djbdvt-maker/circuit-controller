"""CLI entry point for Stage 0b ground-truth sweep across tasks and models.

Resumable: writes one .npz (+ .json metadata sidecar) per (model, task, batch) and skips existing files.
Never writes raw activation tensors to disk.
Designed to run unchanged locally or on Google Colab (config-driven paths/device).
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
from src.eval.noise_floor import compute_atp_ceiling, compute_noise_floor
from src.models.loader import (
    enumerate_components,
    exhaustive_layer_steps,
    load_model,
    unload_model,
)
from src.patching.features import compute_features, compute_ig_atp_scores
from src.patching.patch import (
    compute_exhaustive_effects,
    get_cache_names,
    run_with_cache_and_metric,
)
from src.tasks.registry import TASK_REGISTRY, build_task


def _resolve_models(cfg: dict, model_arg: str | None) -> list[str]:
    if model_arg:
        return [m.strip() for m in model_arg.split(",") if m.strip()]
    models: list[str] = []
    for split in ("train", "val", "test"):
        models.extend(cfg["models"].get(split, []))
    return models


def _resolve_tasks(cfg: dict, task_arg: str | None) -> list[str]:
    if task_arg:
        return [t.strip() for t in task_arg.split(",") if t.strip()]
    tasks: list[str] = []
    for split in ("train", "val", "test"):
        for fam_tasks in cfg["task_splits"].get(split, {}).values():
            tasks.extend(fam_tasks)
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0b ground-truth sweep.")
    parser.add_argument("--config", type=str, default="configs/stage_0b.yaml")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model override.")
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated task override.")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional override (e.g. Google Drive path).")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(repo_root / args.config)
    seed_everything(int(cfg["seed"]))

    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(cfg["dtype"])
    n_batches = int(cfg["n_batches"])
    batch_size = int(cfg["batch_size"])
    directions = list(cfg["patching"]["directions"])
    ig_steps = int(cfg["patching"]["ig_steps"])
    tau = float(cfg["patching"]["tau"])
    recall_ks = list(cfg["eval"]["recall_ks"])
    top_frac = float(cfg["eval"]["recall_top_frac"])
    min_logit_margin = float(cfg["usability"]["min_margin_logit_diff"])
    min_prob_margin = float(cfg["usability"]["min_margin_prob_diff"])

    base_data_dir = Path(args.data_dir) if args.data_dir else (repo_root / cfg["paths"]["data_dir"])
    out_root = base_data_dir / cfg["output_subdir"]
    out_root.mkdir(parents=True, exist_ok=True)

    models = _resolve_models(cfg, args.models)
    tasks = _resolve_tasks(cfg, args.tasks)

    print(f"[Stage 0b] device={device} dtype={dtype} ig_steps={ig_steps}")
    print(f"[Stage 0b] models={models}")
    print(f"[Stage 0b] tasks ({len(tasks)})={tasks}")

    for model_name in models:
        safe_model = model_name.replace("/", "__")
        model_out = out_root / safe_model
        model_out.mkdir(parents=True, exist_ok=True)

        print(f"\n================ Model: {model_name} ================")
        t_load = time.perf_counter()
        model = load_model(model_name, device=device, dtype=dtype)
        print(f"Loaded {model_name} in {time.perf_counter() - t_load:.2f}s")

        components = enumerate_components(model)
        comp_names = [c.name for c in components]
        layer_steps_exh = exhaustive_layer_steps(model)
        cache_names = get_cache_names(model, include_resid_pre=True, include_pattern=True, include_embeddings=False)

        model_summary: dict = {
            "model": model_name,
            "device": str(device),
            "dtype": str(dtype),
            "n_components": len(components),
            "n_layers": int(model.cfg.n_layers),
            "n_heads": int(model.cfg.n_heads),
            "exhaustive_layer_steps": layer_steps_exh,
            "n_batches": n_batches,
            "batch_size": batch_size,
            "ig_steps": ig_steps,
            "tau": tau,
            "tasks": {},
        }

        try:
            for task_name in tasks:
                spec = TASK_REGISTRY[task_name]
                print(f"\n--- Task: {task_name} ({spec.split}/{spec.family}) ---")
                task_dir = model_out / task_name
                task_dir.mkdir(parents=True, exist_ok=True)

                try:
                    task_res = build_task(
                        task_name, model, n_batches=n_batches, batch_size=batch_size,
                        seed=int(cfg["seed"]), device=device,
                    )
                except Exception as e:
                    print(f"  [ERROR] build_task failed: {e}")
                    model_summary["tasks"][task_name] = {
                        "family": spec.family, "split": spec.split, "status": "ERROR", "error": str(e)
                    }
                    continue

                if len(task_res.batches) < n_batches:
                    print(f"  [SKIP] only {len(task_res.batches)}/{n_batches} valid batches")
                    model_summary["tasks"][task_name] = {
                        "family": spec.family, "split": spec.split, "status": "FAIL_BATCHES",
                        "n_batches": len(task_res.batches),
                        "dropped_invalid_target": task_res.dropped_invalid_target,
                        "dropped_length_mismatch": task_res.dropped_length_mismatch,
                        "dropped_batch_leftover": task_res.dropped_batch_leftover,
                    }
                    continue

                # Quick usability check before running expensive exhaustive patching
                cleans, corrupts = [], []
                with torch.no_grad():
                    for b in task_res.batches:
                        mc, _ = run_with_cache_and_metric(
                            model, b.clean_tokens, b.metric_type, b.correct_ids, b.incorrect_ids, []
                        )
                        mx, _ = run_with_cache_and_metric(
                            model, b.corrupted_tokens, b.metric_type, b.correct_ids, b.incorrect_ids, []
                        )
                        cleans.append(mc)
                        corrupts.append(mx)
                mean_margin = float(np.mean(cleans) - np.mean(corrupts))
                thresh = min_prob_margin if task_res.metric_type == "prob_diff" else min_logit_margin
                if mean_margin < thresh:
                    print(f"  [LOW_MARGIN] margin={mean_margin:.3f} < {thresh:.3f} -> skipping")
                    model_summary["tasks"][task_name] = {
                        "family": spec.family, "split": spec.split, "status": "LOW_MARGIN",
                        "metric_type": task_res.metric_type,
                        "metric_clean_mean": float(np.mean(cleans)),
                        "metric_corrupt_mean": float(np.mean(corrupts)),
                        "margin_mean": mean_margin,
                        "dropped_invalid_target": task_res.dropped_invalid_target,
                        "dropped_length_mismatch": task_res.dropped_length_mismatch,
                        "dropped_batch_leftover": task_res.dropped_batch_leftover,
                    }
                    continue

                per_batch_effects: dict[str, list[np.ndarray]] = {d: [] for d in directions}
                per_batch_atp: dict[str, list[np.ndarray]] = {d: [] for d in directions}
                per_batch_ig: dict[str, list[np.ndarray]] = {d: [] for d in directions}
                exh_times: dict[str, list[float]] = {d: [] for d in directions}
                atp_times: dict[str, list[float]] = {d: [] for d in directions}
                ig_times: dict[str, list[float]] = {d: [] for d in directions}

                for batch in task_res.batches:
                    npz_path = task_dir / f"batch_{batch.batch_idx:02d}.npz"
                    meta_path = task_dir / f"batch_{batch.batch_idx:02d}.json"

                    if npz_path.exists() and meta_path.exists():
                        data = np.load(npz_path)
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        for d in directions:
                            per_batch_effects[d].append(data[f"effects_{d}"])
                            per_batch_atp[d].append(data[f"features_{d}"][:, 0])
                            per_batch_ig[d].append(data[f"ig_atp_mean_{d}"])
                            exh_times[d].append(meta["timing"][d]["exhaustive_sec"])
                            atp_times[d].append(meta["timing"][d]["atp_sec"])
                            ig_times[d].append(meta["timing"][d]["ig_atp_sec"])
                        print(f"  [skip] batch {batch.batch_idx:02d} already exists")
                        continue

                    m_clean, clean_cache = run_with_cache_and_metric(
                        model, batch.clean_tokens, batch.metric_type,
                        batch.correct_ids, batch.incorrect_ids, cache_names,
                    )
                    m_corrupt, corrupt_cache = run_with_cache_and_metric(
                        model, batch.corrupted_tokens, batch.metric_type,
                        batch.correct_ids, batch.incorrect_ids, cache_names,
                    )

                    save_dict: dict[str, np.ndarray] = {}
                    timing: dict[str, dict[str, float | int]] = {}
                    feat_names: list[str] = []

                    for d in directions:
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
                        ig_mean, ig_std, ig_sec = compute_ig_atp_scores(
                            model, components, batch.clean_tokens, batch.corrupted_tokens,
                            clean_cache, corrupt_cache, batch.metric_type,
                            batch.correct_ids, batch.incorrect_ids, m_clean, m_corrupt,
                            direction=d, n_steps=ig_steps,
                        )
                        save_dict[f"effects_{d}"] = effects
                        save_dict[f"features_{d}"] = feats
                        save_dict[f"ig_atp_mean_{d}"] = ig_mean
                        save_dict[f"ig_atp_std_{d}"] = ig_std

                        per_batch_effects[d].append(effects)
                        per_batch_atp[d].append(feats[:, feat_names.index("atp_mean")])
                        per_batch_ig[d].append(ig_mean)
                        exh_times[d].append(exh_sec)
                        atp_times[d].append(atp_sec)
                        ig_times[d].append(ig_sec)
                        timing[d] = {
                            "exhaustive_sec": float(exh_sec),
                            "sec_per_probe": float(exh_sec / len(components)),
                            "atp_sec": float(atp_sec),
                            "ig_atp_sec": float(ig_sec),
                            "ig_steps": ig_steps,
                            "layer_steps": int(l_steps),
                        }

                    np.savez_compressed(npz_path, **save_dict)
                    meta = {
                        "model": model_name,
                        "task": task_name,
                        "family": spec.family,
                        "split": spec.split,
                        "batch_idx": batch.batch_idx,
                        "batch_size": batch_size,
                        "seq_len": batch.seq_len,
                        "metric_type": batch.metric_type,
                        "metric_clean": float(m_clean),
                        "metric_corrupted": float(m_corrupt),
                        "feature_names": feat_names,
                        "component_names": comp_names,
                        "timing": timing,
                        "batch_metadata": batch.metadata,
                    }
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    del clean_cache, corrupt_cache
                    print(
                        f"  [done] batch {batch.batch_idx:02d} seq={batch.seq_len} "
                        f"margin={m_clean - m_corrupt:.3f} "
                        f"exh={timing['denoise']['exhaustive_sec']:.1f}s "
                        f"ig={timing['denoise']['ig_atp_sec']:.1f}s"
                    )

                task_summary: dict = {
                    "family": spec.family,
                    "split": spec.split,
                    "status": "USABLE",
                    "metric_type": task_res.metric_type,
                    "margin_mean": mean_margin,
                    "dropped_invalid_target": task_res.dropped_invalid_target,
                    "dropped_length_mismatch": task_res.dropped_length_mismatch,
                    "dropped_batch_leftover": task_res.dropped_batch_leftover,
                    "total_generated": task_res.total_generated,
                    "directions": {},
                }
                for d in directions:
                    eff_mat = np.stack(per_batch_effects[d], axis=0)
                    atp_mat = np.stack(per_batch_atp[d], axis=0)
                    ig_mat = np.stack(per_batch_ig[d], axis=0)
                    mean_eff = eff_mat.mean(axis=0)
                    task_summary["directions"][d] = {
                        "exhaustive_sec_mean": float(np.mean(exh_times[d])),
                        "sec_per_probe_mean": float(np.mean(exh_times[d]) / len(components)),
                        "atp_sec_mean": float(np.mean(atp_times[d])),
                        "ig_atp_sec_mean": float(np.mean(ig_times[d])),
                        "circuit_size_tau": int(np.sum(np.abs(mean_eff) >= tau)),
                        "noise_floor": compute_noise_floor(eff_mat, recall_ks, top_frac=top_frac),
                        "atp_ceiling": compute_atp_ceiling(eff_mat, atp_mat, recall_ks, top_frac=top_frac),
                        "ig_atp_ceiling": compute_atp_ceiling(eff_mat, ig_mat, recall_ks, top_frac=top_frac),
                    }
                model_summary["tasks"][task_name] = task_summary

            summary_path = model_out / "stage_0b_summary.json"
            summary_path.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")
            print(f"\n[Stage 0b] Summary saved to {summary_path}")
        finally:
            unload_model(model)


if __name__ == "__main__":
    main()
