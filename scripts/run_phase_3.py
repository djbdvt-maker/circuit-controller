"""Phase 3 one-shot held-out evaluation + pre-registered Holm-corrected Wilcoxon gate.

Evaluates frozen Phase 2 checkpoints (ctrl_im_only, ctrl_im_rl_fixed) against
atp, gbr, and random on held-out 'test' families and held-out 'gpt-neo-125M'.
NO tuning is performed on held-out splits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import fit_regressors, run_baseline
from src.config import get_repo_root, seed_everything
from src.controller import CircuitController, ControllerConfig
from src.controller.train import run_controller_episode
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import compute_curve, evaluate_at_budget, mean_ci95


def _bucket(model: str, task_split: str) -> str | None:
    train_models = {"gpt2-small", "EleutherAI/pythia-70m"}
    test_model = "EleutherAI/gpt-neo-125M"
    if model == test_model and task_split == "test":
        return "heldout_both"
    if model == test_model and task_split == "train":
        return "seen_fam_heldout_model"
    if model in train_models and task_split == "test":
        return "heldout_fam_seen_model"
    return None


def _holm_wilcoxon(diff_by_name: dict[str, np.ndarray]) -> dict[str, dict]:
    """Run two-sided Wilcoxon signed-rank with Holm correction over 2 primary comparisons."""
    raw = {}
    for name, diffs in diff_by_name.items():
        diffs = np.asarray(diffs, dtype=np.float64)
        mean_diff = float(np.mean(diffs))
        if np.allclose(diffs, 0.0):
            pval = 1.0
        else:
            pval = float(wilcoxon(diffs, alternative="two-sided", zero_method="wilcox").pvalue)
        raw[name] = {"n": int(len(diffs)), "mean_diff": mean_diff, "p_raw": pval}

    # Holm-Bonferroni step-down over m=2 comparisons
    ordered = sorted(raw.items(), key=lambda kv: kv[1]["p_raw"])
    m = len(ordered)
    out = {}
    for rank, (name, d) in enumerate(ordered):
        alpha_thresh = 0.05 / float(m - rank)
        p_holm = min(1.0, d["p_raw"] * float(m - rank))
        out[name] = {
            **d,
            "p_holm": float(p_holm),
            "alpha_holm": float(alpha_thresh),
            "significant_and_better": bool((d["p_raw"] < alpha_thresh) and (d["mean_diff"] > 0.0)),
        }
    return out


def _plot_heldout(curves: dict[str, dict[str, np.ndarray]], grid: np.ndarray, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    specs = [
        ("comb_probes", "Fraction of Exhaustive Probes"),
        ("comb_ls", "Fraction of Exhaustive Layer-Steps (incl. overhead)"),
        ("comb_wall", "Fraction of Exhaustive Wall-Clock (incl. overhead)"),
    ]
    colors = {
        "random": "#999999",
        "atp": "#1f77b4",
        "gbr": "#d62728",
        "ctrl_im_only": "#2ca02c",
        "ctrl_im_rl_fixed": "#ff7f0e",
    }
    for ax, (key, xlabel) in zip(axes, specs):
        for m, cdict in curves.items():
            ls = "--" if m == "random" else "-"
            ax.plot(grid, cdict[key], label=m, color=colors.get(m), linestyle=ls, linewidth=2.0)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Combined Recall@10 (LOO GT)")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    repo = get_repo_root()
    seed_everything(42)
    ds = ProbingDataset(repo / "data" / "stage_0b")
    env = OfflineProbingEnv(ds)
    train_models = ["gpt2-small", "EleutherAI/pythia-70m"]
    ccfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    grid = np.linspace(0.0, 1.0, 21)
    eval_seeds = [0, 1, 2, 3, 4]

    out_dir = repo / "reports" / "phase_3"
    fig_dir = repo / "reports" / "figures" / "phase_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    summary: dict = {"buckets": {}, "significance": {}}

    for d in ("denoise", "noise"):
        print(f"\n=== Phase 3 Held-Out Evaluation: {d} ===")
        regs = fit_regressors(ds, train_models, d, seed=42)

        m_im = CircuitController(ccfg)
        m_im.load_state_dict(torch.load(repo / f"checkpoints/phase_2/{d}_ctrl_im_only_clean.pt", map_location="cpu", weights_only=True))
        m_rl = CircuitController(ccfg)
        m_rl.load_state_dict(torch.load(repo / f"checkpoints/phase_2/{d}_ctrl_im_rl_fixed.pt", map_location="cpu", weights_only=True))

        methods = {
            "random": lambda ep, s: run_baseline("random", env, ep, seed=s),
            "atp": lambda ep, s: run_baseline("atp", env, ep, seed=s),
            "gbr": lambda ep, s: run_baseline("gbr", env, ep, seed=s, regressor=regs["gbr"]),
            "ctrl_im_only": lambda ep, s: run_controller_episode(m_im, env, ep, "ctrl_im_only", 0.2, seed=s),
            "ctrl_im_rl_fixed": lambda ep, s: run_controller_episode(m_rl, env, ep, "ctrl_im_rl_fixed", 0.2, seed=s),
        }

        curves_both: dict[str, dict[str, list[np.ndarray]]] = {
            m: {"comb_probes": [], "comb_ls": [], "comb_wall": []} for m in methods
        }

        for (model, task), tc in sorted(ds.entries.items()):
            bkt = _bucket(model, tc.split)
            if bkt is None:
                continue
            n_batches = tc.effects[d].shape[0]
            top10_k = max(5, int(round(0.1 * tc.n_components)))
            for s in eval_seeds:
                rng = np.random.default_rng(s * 1009 + hash((model, task, d)) % 10000)
                b_idx = int(rng.integers(0, n_batches))
                ep = ds.get_episode(model, task, d, b_idx)
                for mname, fn in methods.items():
                    res = fn(ep, s)
                    c10 = compute_curve(res, ep, k=10, grid=grid)
                    ev10 = evaluate_at_budget(res, ep, 0.2, k=10)
                    evt = evaluate_at_budget(res, ep, 0.2, k=top10_k)
                    if bkt == "heldout_both":
                        for k in ("comb_probes", "comb_ls", "comb_wall"):
                            curves_both[mname][k].append(c10[k])
                    rows.append({
                        "direction": d,
                        "bucket": bkt,
                        "model": model,
                        "task": task,
                        "seed": s,
                        "method": mname,
                        "recall10_comb": ev10["recall_combined"],
                        "recall10_probed": ev10["recall_probed"],
                        "recall_top10_comb": evt["recall_combined"],
                        "spearman_abs": ev10["spearman_abs"],
                        "auc_probes": float(c10["auc_probes"]),
                        "auc_ls": float(c10["auc_ls"]),
                        "auc_wall": float(c10["auc_wall"]),
                        "overhead_ls_frac": res.overhead_layer_steps / float(ep.exhaustive_layer_steps),
                    })

        avg_curves = {
            m: {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in kmap.items()}
            for m, kmap in curves_both.items()
        }
        _plot_heldout(
            avg_curves, grid,
            title=f"Phase 3 Held-Out | {d} | Unseen Families & Architecture (gpt-neo-125M)",
            out_path=fig_dir / f"heldout_recall_vs_cost_{d}.png",
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "heldout_results.csv", index=False)

    for bkt in ("heldout_both", "seen_fam_heldout_model", "heldout_fam_seen_model"):
        summary["buckets"][bkt] = {}
        summary["significance"][bkt] = {}
        for d in ("denoise", "noise"):
            sub = df[(df["bucket"] == bkt) & (df["direction"] == d)]
            summary["buckets"][bkt][d] = {}
            per_pair: dict[str, pd.DataFrame] = {}
            for m in ("random", "atp", "gbr", "ctrl_im_only", "ctrl_im_rl_fixed"):
                sm = sub[sub["method"] == m]
                grp = sm.groupby(["model", "task"]).mean(numeric_only=True).sort_index()
                per_pair[m] = grp
                summary["buckets"][bkt][d][m] = {
                    "n_pairs": int(len(grp)),
                    "recall10_comb": list(mean_ci95(grp["recall10_comb"].values)),
                    "recall10_probed": list(mean_ci95(grp["recall10_probed"].values)),
                    "recall_top10_comb": list(mean_ci95(grp["recall_top10_comb"].values)),
                    "spearman_abs": list(mean_ci95(grp["spearman_abs"].values)),
                    "auc_probes": list(mean_ci95(grp["auc_probes"].values)),
                    "auc_ls": list(mean_ci95(grp["auc_ls"].values)),
                    "auc_wall": list(mean_ci95(grp["auc_wall"].values)),
                    "overhead_ls_frac": float(grp["overhead_ls_frac"].mean()),
                }

            # Pre-registered Holm-corrected Wilcoxon test (ctrl_im_only vs atp & gbr; ctrl_im_rl_fixed vs atp & gbr)
            summary["significance"][bkt][d] = {
                "ctrl_im_only_r10": _holm_wilcoxon({
                    "vs_atp": per_pair["ctrl_im_only"]["recall10_comb"].values - per_pair["atp"]["recall10_comb"].values,
                    "vs_gbr": per_pair["ctrl_im_only"]["recall10_comb"].values - per_pair["gbr"]["recall10_comb"].values,
                }),
                "ctrl_im_only_auc_ls": _holm_wilcoxon({
                    "vs_atp": per_pair["ctrl_im_only"]["auc_ls"].values - per_pair["atp"]["auc_ls"].values,
                    "vs_gbr": per_pair["ctrl_im_only"]["auc_ls"].values - per_pair["gbr"]["auc_ls"].values,
                }),
                "ctrl_im_rl_fixed_r10": _holm_wilcoxon({
                    "vs_atp": per_pair["ctrl_im_rl_fixed"]["recall10_comb"].values - per_pair["atp"]["recall10_comb"].values,
                    "vs_gbr": per_pair["ctrl_im_rl_fixed"]["recall10_comb"].values - per_pair["gbr"]["recall10_comb"].values,
                }),
                "ctrl_im_rl_fixed_auc_ls": _holm_wilcoxon({
                    "vs_atp": per_pair["ctrl_im_rl_fixed"]["auc_ls"].values - per_pair["atp"]["auc_ls"].values,
                    "vs_gbr": per_pair["ctrl_im_rl_fixed"]["auc_ls"].values - per_pair["gbr"]["auc_ls"].values,
                }),
            }

    (out_dir / "heldout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Phase 3] Saved {out_dir / 'heldout_summary.json'} and figures.")


if __name__ == "__main__":
    main()
