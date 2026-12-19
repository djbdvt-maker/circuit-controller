"""CLI entry point for Stage 0a: GPT-2 small, 3 gold-standard tasks.

Resumable: writes one .npz (+ .json metadata sidecar) per (model, task, batch) and skips existing files.
Never writes raw activation tensors to disk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from src.patching.features import compute_features
from src.patching.patch import (
    compute_exhaustive_effects,
    get_cache_names,
    run_with_cache_and_metric,
)
from src.tasks.greater_than import build_greater_than_task
from src.tasks.induction import build_induction_task
from src.tasks.ioi import build_ioi_task


def _build_task(task_name: str, model, n_batches: int, batch_size: int, seed: int, device: torch.device):
    if task_name == "ioi":
        return build_ioi_task(model, n_batches=n_batches, batch_size=batch_size, seed=seed, device=device)
    if task_name == "greater_than":
        return build_greater_than_task(model, n_batches=n_batches, batch_size=batch_size, seed=seed, device=device)
    if task_name == "induction":
        return build_induction_task(model, n_batches=n_batches, batch_size=batch_size, seed=seed, device=device)
    raise ValueError(f"Unknown Stage 0a task: {task_name!r}")


def _save_heatmap(
    effects: np.ndarray,
    components,
    n_layers: int,
    n_heads: int,
    title: str,
    out_path: Path,
) -> None:
    """Save a (n_layers, n_heads + 1) heatmap of signed effects (last col = MLP)."""
    grid = np.zeros((n_layers, n_heads + 1), dtype=np.float32)
    for comp in components:
        col = n_heads if comp.is_mlp else comp.head
        grid[comp.layer, col] = effects[comp.idx]

    vmax = max(0.1, float(np.max(np.abs(grid))))
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xlabel("Head Index (last col = MLP)")
    ax.set_ylabel("Layer")
    ax.set_xticks(range(n_heads + 1))
    ax.set_xticklabels([f"H{h}" for h in range(n_heads)] + ["MLP"], fontsize=8)
    ax.set_yticks(range(n_layers))
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Signed normalised effect")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0a ground-truth sweep.")
    parser.add_argument("--config", type=str, default="configs/stage_0a.yaml")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(repo_root / args.config)
    seed_everything(int(cfg["seed"]))

    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(cfg["dtype"])
    model_name = cfg["model"]
    tasks = list(cfg["tasks"])
    n_batches = int(cfg["n_batches"])
    batch_size = int(cfg["batch_size"])
    directions = list(cfg["patching"]["directions"])
    recall_ks = list(cfg["eval"]["recall_ks"])
    top_frac = float(cfg["eval"]["recall_top_frac"])

    out_dir = repo_root / cfg["paths"]["data_dir"] / cfg["output_subdir"] / model_name
    fig_dir = repo_root / cfg["paths"]["figures_dir"] / cfg["output_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 0a] model={model_name} device={device} dtype={dtype} tasks={tasks}")
    t_load = time.perf_counter()
    model = load_model(model_name, device=device, dtype=dtype)
    print(f"[Stage 0a] loaded in {time.perf_counter() - t_load:.2f}s")

    components = enumerate_components(model)
    comp_names = [c.name for c in components]
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    layer_steps_exh = exhaustive_layer_steps(model)
    cache_names = get_cache_names(model, include_resid_pre=True, include_pattern=True, include_embeddings=False)

    summary: dict = {
        "model": model_name,
        "device": str(device),
        "dtype": str(dtype),
        "n_components": len(components),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "exhaustive_layer_steps": layer_steps_exh,
        "n_batches": n_batches,
        "batch_size": batch_size,
        "tau": float(cfg["patching"]["tau"]),
        "tasks": {},
    }

    try:
        for task_name in tasks:
            print(f"\n=== Task: {task_name} ===")
            task_dir = out_dir / task_name
            task_dir.mkdir(parents=True, exist_ok=True)

            task_res = _build_task(task_name, model, n_batches, batch_size, int(cfg["seed"]), device)
            per_batch_effects: dict[str, list[np.ndarray]] = {d: [] for d in directions}
            per_batch_atp: dict[str, list[np.ndarray]] = {d: [] for d in directions}
            margins: list[float] = []
            probe_times: dict[str, list[float]] = {d: [] for d in directions}
            atp_times: dict[str, list[float]] = {d: [] for d in directions}

            for batch in task_res.batches:
                npz_path = task_dir / f"batch_{batch.batch_idx:02d}.npz"
                meta_path = task_dir / f"batch_{batch.batch_idx:02d}.json"

                if npz_path.exists() and meta_path.exists():
                    data = np.load(npz_path)
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    for d in directions:
                        per_batch_effects[d].append(data[f"effects_{d}"])
                        per_batch_atp[d].append(data[f"features_{d}"][:, 0])
                        probe_times[d].append(meta["timing"][d]["exhaustive_sec"])
                        atp_times[d].append(meta["timing"][d]["atp_sec"])
                    margins.append(meta["metric_clean"] - meta["metric_corrupted"])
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
                margin = m_clean - m_corrupt
                margins.append(margin)

                save_dict: dict[str, np.ndarray] = {}
                timing: dict[str, dict[str, float | int]] = {}
                feat_names: list[str] = []

                for d in directions:
                    effects, exh_sec, l_steps = compute_exhaustive_effects(
                        model=model,
                        components=components,
                        clean_tokens=batch.clean_tokens,
                        corrupted_tokens=batch.corrupted_tokens,
                        clean_cache=clean_cache,
                        corrupted_cache=corrupt_cache,
                        metric_type=batch.metric_type,
                        correct_ids=batch.correct_ids,
                        incorrect_ids=batch.incorrect_ids,
                        metric_clean=m_clean,
                        metric_corrupted=m_corrupt,
                        direction=d,
                        use_start_at_layer=True,
                    )
                    feats, feat_names, atp_sec = compute_features(
                        model=model,
                        components=components,
                        clean_tokens=batch.clean_tokens,
                        corrupted_tokens=batch.corrupted_tokens,
                        clean_cache=clean_cache,
                        corrupted_cache=corrupt_cache,
                        metric_type=batch.metric_type,
                        correct_ids=batch.correct_ids,
                        incorrect_ids=batch.incorrect_ids,
                        metric_clean=m_clean,
                        metric_corrupted=m_corrupt,
                        direction=d,
                    )
                    save_dict[f"effects_{d}"] = effects
                    save_dict[f"features_{d}"] = feats
                    per_batch_effects[d].append(effects)
                    per_batch_atp[d].append(feats[:, feat_names.index("atp_mean")])
                    probe_times[d].append(exh_sec)
                    atp_times[d].append(atp_sec)
                    timing[d] = {
                        "exhaustive_sec": float(exh_sec),
                        "sec_per_probe": float(exh_sec / len(components)),
                        "atp_sec": float(atp_sec),
                        "layer_steps": int(l_steps),
                    }

                np.savez_compressed(npz_path, **save_dict)
                meta = {
                    "model": model_name,
                    "task": task_name,
                    "family": task_res.family,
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
                # Explicitly release caches before next batch
                del clean_cache, corrupt_cache
                print(
                    f"  [done] batch {batch.batch_idx:02d} seq={batch.seq_len} "
                    f"clean={m_clean:.3f} corrupt={m_corrupt:.3f} margin={margin:.3f} "
                    f"denoise={timing['denoise']['exhaustive_sec']:.2f}s"
                )

            task_summary: dict = {
                "metric_type": task_res.metric_type,
                "margin_mean": float(np.mean(margins)),
                "margin_std": float(np.std(margins)),
                "dropped_invalid_target": task_res.dropped_invalid_target,
                "dropped_length_mismatch": task_res.dropped_length_mismatch,
                "dropped_batch_leftover": task_res.dropped_batch_leftover,
                "total_generated": task_res.total_generated,
                "directions": {},
            }

            for d in directions:
                eff_mat = np.stack(per_batch_effects[d], axis=0)
                atp_mat = np.stack(per_batch_atp[d], axis=0)
                mean_eff = eff_mat.mean(axis=0)
                nf = compute_noise_floor(eff_mat, recall_ks, top_frac=top_frac)
                atp_ceil = compute_atp_ceiling(eff_mat, atp_mat, recall_ks, top_frac=top_frac)

                top_idx = np.argsort(np.abs(mean_eff))[-10:][::-1]
                top_comps = [
                    {"name": comp_names[i], "mean_effect": float(mean_eff[i])}
                    for i in top_idx
                ]
                tau = float(cfg["patching"]["tau"])
                circuit_size = int(np.sum(np.abs(mean_eff) >= tau))

                task_summary["directions"][d] = {
                    "exhaustive_sec_mean": float(np.mean(probe_times[d])),
                    "sec_per_probe_mean": float(np.mean(probe_times[d]) / len(components)),
                    "atp_sec_mean": float(np.mean(atp_times[d])),
                    "circuit_size_tau": circuit_size,
                    "top_10_components": top_comps,
                    "noise_floor": nf,
                    "atp_ceiling": atp_ceil,
                }

                _save_heatmap(
                    effects=mean_eff,
                    components=components,
                    n_layers=n_layers,
                    n_heads=n_heads,
                    title=f"GPT-2 small | {task_name} | {d} (mean over {n_batches} batches)",
                    out_path=fig_dir / f"{model_name}_{task_name}_{d}.png",
                )

            summary["tasks"][task_name] = task_summary

        summary_path = out_dir / "stage_0a_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[Stage 0a] Summary written to {summary_path}")
    finally:
        unload_model(model)


if __name__ == "__main__":
    main()
