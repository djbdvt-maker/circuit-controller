"""Phase 1 benchmark runner: evaluates all 7+ baselines under identical budgets.

Saves:
- reports/phase_1/results_by_episode.csv
- reports/phase_1/summary.json
- reports/figures/phase_1/recall_vs_cost_{direction}_{split}.png
- reports/PHASE_1_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import fit_regressors, run_baseline
from src.config import get_repo_root, load_config, seed_everything
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import compute_curve, evaluate_at_budget, mean_ci95


def _split_bucket(model: str, task_split: str, cfg: dict) -> str:
    train_models = set(cfg["models"]["train"])
    val_models = set(cfg["models"]["val"])
    test_models = set(cfg["models"]["test"])
    if model in train_models and task_split == "train":
        return "in_dist_train"
    if model in train_models and task_split == "val":
        return "val_fam_seen_model"
    if model in val_models and task_split == "val":
        return "val_fam_val_model"
    if model in val_models and task_split == "train":
        return "seen_fam_val_model"
    if model in test_models and task_split == "test":
        return "heldout_both"
    if model in test_models:
        return "heldout_model_other_task"
    if task_split == "test":
        return "heldout_fam_other_model"
    return "other"


def _plot_curves(
    curves_by_method: dict[str, dict[str, np.ndarray]],
    grid: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    x_specs = [
        ("comb_probes", "Fraction of Exhaustive Probes"),
        ("comb_ls", "Fraction of Exhaustive Layer-Steps (incl. overhead)"),
        ("comb_wall", "Fraction of Exhaustive Wall-Clock (incl. overhead)"),
    ]
    colors = {
        "random": "#999999",
        "act_diff_norm": "#bcbd22",
        "bandit_ucb": "#9467bd",
        "atp": "#1f77b4",
        "ig_atp": "#2ca02c",
        "ridge": "#ff7f0e",
        "gbr": "#d62728",
        "exhaustive": "#333333",
    }
    for ax, (key, xlabel) in zip(axes, x_specs):
        for m, cdict in curves_by_method.items():
            if m == "exhaustive":
                continue
            ls = "--" if m in ("random", "act_diff_norm") else "-"
            lw = 2.2 if m in ("atp", "ig_atp", "ridge", "gbr") else 1.5
            ax.plot(grid, cdict[key], label=m, color=colors.get(m), linestyle=ls, linewidth=lw)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Combined Recall@10 (LOO population GT)")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase_1.yaml")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(repo_root / args.config)
    seed_everything(int(cfg["seed"]))

    data_root = repo_root / cfg["data_dir"]
    out_dir = repo_root / cfg["output_dir"]
    fig_dir = repo_root / cfg["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dataset = ProbingDataset(data_root)
    env = OfflineProbingEnv(dataset)
    train_models = list(cfg["models"]["train"])
    directions = list(cfg["directions"])
    methods = list(cfg["methods"])
    seeds = list(cfg["seeds"])
    budgets = list(cfg["budgets"])
    grid = np.linspace(0.0, 1.0, 21)

    print(f"[Phase 1] Loaded {len(dataset.entries)} (model, task) pairs across {len(dataset.models)} models")

    rows: list[dict] = []
    # For recall-vs-cost curves: bucket -> direction -> method -> list of curve arrays
    curve_acc: dict[str, dict[str, dict[str, dict[str, list[np.ndarray]]]]] = {}

    for d in directions:
        print(f"\n=== Direction: {d} ===")
        regs = fit_regressors(dataset, train_models=train_models, direction=d, seed=int(cfg["seed"]))
        print("  Fitted Ridge & GBR strictly on train models & train task families.")

        for (model, task), tc in sorted(dataset.entries.items()):
            bucket = _split_bucket(model, tc.split, cfg)
            n_batches = tc.effects[d].shape[0]
            top10_k = max(5, int(round(float(cfg["recall_top_frac"]) * tc.n_components)))

            for seed in seeds:
                rng = np.random.default_rng(seed * 1009 + hash((model, task, d)) % 10000)
                batch_idx = int(rng.integers(0, n_batches))
                ep = dataset.get_episode(model, task, d, batch_idx)

                for m in methods:
                    res = run_baseline(m, env, ep, seed=seed, regressor=regs.get(m))
                    c10 = compute_curve(res, ep, k=10, grid=grid)

                    if bucket in ("val_fam_seen_model", "val_fam_val_model", "heldout_both"):
                        c_b = curve_acc.setdefault(bucket, {}).setdefault(d, {}).setdefault(
                            m, {"comb_probes": [], "comb_ls": [], "comb_wall": []}
                        )
                        c_b["comb_probes"].append(c10["comb_probes"])
                        c_b["comb_ls"].append(c10["comb_ls"])
                        c_b["comb_wall"].append(c10["comb_wall"])

                    for b_frac in budgets:
                        ev10 = evaluate_at_budget(res, ep, b_frac, k=10)
                        ev5 = evaluate_at_budget(res, ep, b_frac, k=5)
                        ev20 = evaluate_at_budget(res, ep, b_frac, k=20)
                        evt = evaluate_at_budget(res, ep, b_frac, k=top10_k)
                        rows.append({
                            "direction": d,
                            "bucket": bucket,
                            "model": model,
                            "task": task,
                            "family": tc.family,
                            "task_split": tc.split,
                            "seed": seed,
                            "batch_idx": batch_idx,
                            "method": m,
                            "budget_frac": b_frac,
                            "n_components": tc.n_components,
                            "recall5_comb": ev5["recall_combined"],
                            "recall10_comb": ev10["recall_combined"],
                            "recall10_probed": ev10["recall_probed"],
                            "recall10_batch_sec": ev10["recall_batch_secondary"],
                            "recall20_comb": ev20["recall_combined"],
                            "recall_top10_comb": evt["recall_combined"],
                            "spearman_abs": ev10["spearman_abs"],
                            "layer_steps_frac": ev10["layer_steps_frac"],
                            "wall_sec_frac": ev10["wall_sec_frac"],
                            "overhead_ls_frac": res.overhead_layer_steps / float(ep.exhaustive_layer_steps),
                            "auc_probes": float(c10["auc_probes"]),
                            "auc_ls": float(c10["auc_ls"]),
                            "auc_wall": float(c10["auc_wall"]),
                            "cost80_probes": float(c10["cost80_probes"]),
                            "cost80_ls": float(c10["cost80_ls"]),
                            "cost90_ls": float(c10["cost90_ls"]),
                        })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "results_by_episode.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[Phase 1] Wrote {len(df)} rows to {csv_path}")

    # Plot recall-vs-cost curves for key evaluation buckets
    plot_titles = {
        "val_fam_seen_model": "Val Families on Train Models",
        "val_fam_val_model": "Val Families on Val Model (pythia-160m)",
        "heldout_both": "Held-Out Families & Model (gpt-neo-125M)",
    }
    for bucket, dmap in curve_acc.items():
        for d, mmap in dmap.items():
            avg_curves = {
                m: {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in kmap.items()}
                for m, kmap in mmap.items()
            }
            _plot_curves(
                avg_curves,
                grid=grid,
                title=f"Phase 1 | {d} | {plot_titles[bucket]}",
                out_path=fig_dir / f"recall_vs_cost_{d}_{bucket}.png",
            )

    # Summarize mean + 95% CI across (model, task) pairs (seeds averaged within each task first!)
    summary: dict = {"config": cfg, "buckets": {}}
    focus_buckets = ["in_dist_train", "val_fam_seen_model", "val_fam_val_model", "heldout_both"]
    for bucket in focus_buckets:
        sub_b = df[(df["bucket"] == bucket) & (df["budget_frac"] == 0.2)]
        if sub_b.empty:
            continue
        summary["buckets"][bucket] = {}
        for d in directions:
            sub_d = sub_b[sub_b["direction"] == d]
            summary["buckets"][bucket][d] = {}
            for m in methods:
                sub_m = sub_d[sub_d["method"] == m]
                # Average across seeds within each (model, task) pair first (Section 6 rule)
                grp = sub_m.groupby(["model", "task"]).mean(numeric_only=True)
                summary["buckets"][bucket][d][m] = {
                    "n_pairs": int(len(grp)),
                    "recall10_comb": list(mean_ci95(grp["recall10_comb"].values)),
                    "recall10_probed": list(mean_ci95(grp["recall10_probed"].values)),
                    "recall_top10_comb": list(mean_ci95(grp["recall_top10_comb"].values)),
                    "spearman_abs": list(mean_ci95(grp["spearman_abs"].values)),
                    "auc_probes": list(mean_ci95(grp["auc_probes"].values)),
                    "auc_ls": list(mean_ci95(grp["auc_ls"].values)),
                    "auc_wall": list(mean_ci95(grp["auc_wall"].values)),
                    "cost80_ls": list(mean_ci95(grp["cost80_ls"].values)),
                    "overhead_ls_frac": float(grp["overhead_ls_frac"].mean()),
                }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write PHASE_1_REPORT.md directly from computed summary
    _write_report(summary, repo_root / "reports" / "PHASE_1_REPORT.md", directions, methods)
    print(f"[Phase 1] Wrote summary to {summary_path} and reports/PHASE_1_REPORT.md")


def _fmt(pair: list[float]) -> str:
    mu, ci = pair
    if np.isnan(mu):
        return "—"
    return f"{mu:.3f} ± {ci:.3f}"


def _write_report(summary: dict, path: Path, directions: list[str], methods: list[str]) -> None:
    lines = [
        "# Phase 1 Report — Offline Probing Environment & Baselines",
        "",
        "**Date:** 2026-12-20  ",
        "**Data:** `data/stage_0b/` (`115 / 120` usable `(model, task)` pairs, 4 models)  ",
        "**Config:** `configs/phase_1.yaml` (`5` seeds, budgets `10% / 20% / 50%`, LOO population GT primary)  ",
        "**Overheads:** Strictly included in both `layer-steps` and `wall-clock` axes (AtP fwd+bwd, IG-AtP 5-step fwd+bwd, Ridge/GBR = AtP + inference).",
        "",
        "> **Note on optional LLM baseline (item 8):** The shrunk zero-shot 3B–7B LLM sanity-check slice (Colab T4) is **not yet run**; all 7 main non-RL baselines + exhaustive upper bound are complete below.",
        "",
        "---",
        "",
    ]

    bucket_labels = {
        "val_fam_seen_model": "Validation Families on Train Models (`gpt2-small`, `pythia-70m`)",
        "val_fam_val_model": "Validation Families on Validation Model (`pythia-160m`)",
        "heldout_both": "Held-Out Families & Held-Out Architecture (`gpt-neo-125M`)",
        "in_dist_train": "In-Distribution Train Reference (`train` families × `train` models)",
    }

    for bucket in ("val_fam_seen_model", "val_fam_val_model", "heldout_both", "in_dist_train"):
        if bucket not in summary["buckets"]:
            continue
        lines.append(f"## {bucket_labels[bucket]} (`B = 20%` probes, 95% CI across pairs)")
        lines.append("")
        for d in directions:
            lines.append(f"### Direction: `{d}`")
            lines.append("")
            lines.append("| Method | Recall@10 (comb) | Recall@10 (probed) | Recall@top10% | Spearman (`|eff|`) | AUC (probes) | AUC (layer-steps) | AUC (wall) | Cost→80% (ls) | Overhead (ls%) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in methods:
                s = summary["buckets"][bucket][d][m]
                lines.append(
                    f"| `{m}` | {_fmt(s['recall10_comb'])} | {_fmt(s['recall10_probed'])} | "
                    f"{_fmt(s['recall_top10_comb'])} | {_fmt(s['spearman_abs'])} | "
                    f"{_fmt(s['auc_probes'])} | {_fmt(s['auc_ls'])} | {_fmt(s['auc_wall'])} | "
                    f"{_fmt(s['cost80_ls'])} | {s['overhead_ls_frac']*100:.1f}% |"
                )
            lines.append("")

    # Identify strongest attribution baseline & regressor bar on val_fam_val_model
    lines += [
        "---",
        "",
        "## Generated Recall-vs-Cost Figures",
        "",
    ]
    for bucket in ("val_fam_seen_model", "val_fam_val_model", "heldout_both"):
        for d in directions:
            lines.append(f"- `reports/figures/phase_1/recall_vs_cost_{d}_{bucket}.png`")

    lines += [
        "",
        "## Summary of the Bar for Phase 2",
        "",
    ]
    for d in directions:
        vb = summary["buckets"]["val_fam_val_model"][d]
        best_attr = max(("atp", "ig_atp"), key=lambda m: vb[m]["auc_ls"][0])
        best_reg = max(("ridge", "gbr"), key=lambda m: vb[m]["auc_ls"][0])
        lines.append(
            f"- **`{d}`** — strongest attribution baseline (by validation `AUC (layer-steps)`): "
            f"**`{best_attr}`** (`AUC_ls = {vb[best_attr]['auc_ls'][0]:.3f}`, `R@10@20% = {vb[best_attr]['recall10_comb'][0]:.3f}`); "
            f"strongest non-adaptive regressor: **`{best_reg}`** (`AUC_ls = {vb[best_reg]['auc_ls'][0]:.3f}`, `R@10@20% = {vb[best_reg]['recall10_comb'][0]:.3f}`)."
        )

    lines += [
        "",
        "---",
        "",
        "## Gate Status",
        "",
        "**Phase 1 complete** for all main baselines. Stop here and confirm before launching **Phase 2: From-scratch controller** (or if you want the optional zero-shot 3B–7B LLM Colab slice first).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
