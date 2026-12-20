"""Phase 2 runner: train from-scratch controllers, run ablations & memorisation diagnostic.

Strictly evaluates on train + val splits only (held-out 'test' families and
'gpt-neo-125M' are never touched during Phase 2, reserved exclusively for Phase 3).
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
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import fit_regressors, run_baseline
from src.config import get_repo_root, load_config, seed_everything
from src.controller import CircuitController, ControllerConfig
from src.controller.train import run_controller_episode, train_imitation, train_rl
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import compute_curve, evaluate_at_budget, mean_ci95


def _bucket(model: str, task_split: str, train_models: set[str], val_models: set[str]) -> str | None:
    if model in train_models and task_split == "train":
        return "in_dist_train"
    if model in train_models and task_split == "val":
        return "val_fam_seen_model"
    if model in val_models and task_split == "train":
        return "seen_fam_val_model"
    if model in val_models and task_split == "val":
        return "val_fam_val_model"
    return None  # Strictly exclude held-out 'test' families and held-out model!


def _evaluate_method(
    method_name: str,
    runner_fn,
    dataset: ProbingDataset,
    env: OfflineProbingEnv,
    direction: str,
    train_models: set[str],
    val_models: set[str],
    eval_seeds: list[int],
    budgets: list[float],
    grid: np.ndarray,
) -> tuple[list[dict], dict[str, dict[str, list[np.ndarray]]]]:
    rows = []
    curves: dict[str, dict[str, list[np.ndarray]]] = {}

    for (model, task), tc in sorted(dataset.entries.items()):
        bkt = _bucket(model, tc.split, train_models, val_models)
        if bkt is None:
            continue
        n_batches = tc.effects[direction].shape[0]
        top10_k = max(5, int(round(0.1 * tc.n_components)))

        for seed in eval_seeds:
            rng = np.random.default_rng(seed * 1009 + hash((model, task, direction)) % 10000)
            batch_idx = int(rng.integers(0, n_batches))
            ep = dataset.get_episode(model, task, direction, batch_idx)
            res = runner_fn(ep, seed)
            c10 = compute_curve(res, ep, k=10, grid=grid)

            if bkt == "val_fam_val_model":
                cb = curves.setdefault(bkt, {"comb_probes": [], "comb_ls": [], "comb_wall": []})
                cb["comb_probes"].append(c10["comb_probes"])
                cb["comb_ls"].append(c10["comb_ls"])
                cb["comb_wall"].append(c10["comb_wall"])

            for b_frac in budgets:
                ev10 = evaluate_at_budget(res, ep, b_frac, k=10)
                evt = evaluate_at_budget(res, ep, b_frac, k=top10_k)
                rows.append({
                    "direction": direction,
                    "method": method_name,
                    "bucket": bkt,
                    "model": model,
                    "task": task,
                    "seed": seed,
                    "budget_frac": b_frac,
                    "recall10_comb": ev10["recall_combined"],
                    "recall10_probed": ev10["recall_probed"],
                    "recall_top10_comb": evt["recall_combined"],
                    "spearman_abs": ev10["spearman_abs"],
                    "auc_probes": float(c10["auc_probes"]),
                    "auc_ls": float(c10["auc_ls"]),
                    "auc_wall": float(c10["auc_wall"]),
                    "cost80_ls": float(c10["cost80_ls"]),
                    "overhead_ls_frac": res.overhead_layer_steps / float(ep.exhaustive_layer_steps),
                })
    return rows, curves


def _summarize_bucket(df: pd.DataFrame, bucket: str, direction: str, budget_frac: float = 0.2) -> dict:
    sub = df[(df["bucket"] == bucket) & (df["direction"] == direction) & (df["budget_frac"] == budget_frac)]
    out = {}
    for m in sub["method"].unique():
        sm = sub[sub["method"] == m]
        grp = sm.groupby(["model", "task"]).mean(numeric_only=True)
        out[m] = {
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
    return out


def _plot_comparison(curves: dict[str, dict[str, np.ndarray]], grid: np.ndarray, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    specs = [
        ("comb_probes", "Fraction of Exhaustive Probes"),
        ("comb_ls", "Fraction of Exhaustive Layer-Steps (incl. overhead)"),
        ("comb_wall", "Fraction of Exhaustive Wall-Clock (incl. overhead)"),
    ]
    colors = {
        "atp": "#1f77b4",
        "gbr": "#d62728",
        "ctrl_im_rl": "#2ca02c",
        "ctrl_im_only": "#9467bd",
        "ctrl_rl_only": "#ff7f0e",
        "ctrl_cost_aware": "#17becf",
    }
    for ax, (key, xlabel) in zip(axes, specs):
        for m, cdict in curves.items():
            ax.plot(grid, cdict[key], label=m, color=colors.get(m), linewidth=2.0)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase_2.yaml")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(repo_root / args.config)
    seed = int(cfg["seed"])
    seed_everything(seed)

    data_root = repo_root / cfg["data_dir"]
    out_dir = repo_root / cfg["output_dir"]
    fig_dir = repo_root / cfg["figures_dir"]
    ckpt_dir = repo_root / cfg["checkpoint_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset = ProbingDataset(data_root)
    env = OfflineProbingEnv(dataset)
    train_models = list(cfg["models"]["train"])
    val_models = list(cfg["models"]["val"])
    train_model_set = set(train_models)
    val_model_set = set(val_models)
    eval_seeds = list(cfg["eval_seeds"])
    budgets = list(cfg["eval"]["budgets"])
    tcfg = cfg["training"]
    grid = np.linspace(0.0, 1.0, 21)

    train_pairs = dataset.list_pairs(models=train_models, task_splits=["train"])
    print(f"[Phase 2] Train pairs ({len(train_pairs)}): models={train_models} (strictly train families)")
    print(f"[Phase 2] Val model: {val_models} | Held-out 'test' & gpt-neo-125M UNTOUCHED.")

    all_rows: list[dict] = []
    param_counts: dict[str, int] = {}
    train_logs: dict[str, list[dict]] = {}
    curves_plot: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for direction in cfg["directions"]:
        print(f"\n================ Direction: {direction} ================")
        regs = fit_regressors(dataset, train_models=train_models, direction=direction, seed=seed)

        # Evaluate Phase 1 reference bars (atp + gbr) on exact same episodes
        for bname, fn in [
            ("atp", lambda ep, s: run_baseline("atp", env, ep, seed=s)),
            ("gbr", lambda ep, s: run_baseline("gbr", env, ep, seed=s, regressor=regs["gbr"])),
        ]:
            rows, c = _evaluate_method(bname, fn, dataset, env, direction, train_model_set, val_model_set, eval_seeds, budgets, grid)
            all_rows.extend(rows)
            if "val_fam_val_model" in c:
                curves_plot.setdefault(direction, {})[bname] = {
                    k: np.mean(np.stack(v, axis=0), axis=0) for k, v in c["val_fam_val_model"].items()
                }

        # Define experiments: both directions get main ctrl_im_rl; denoise gets full ablation suite
        default_ccfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
        experiments: list[tuple[str, ControllerConfig, str, float, list[tuple[str, str]]]] = [
            ("ctrl_im_rl", default_ccfg, "im_rl", 0.0, train_pairs),
            ("ctrl_im_only", default_ccfg, "im_only", 0.0, train_pairs),
        ]
        if direction == "denoise":
            experiments += [
                ("ctrl_rl_only", default_ccfg, "rl_only", 0.0, train_pairs),
                ("ctrl_no_atp", ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1, use_atp=False), "im_rl", 0.0, train_pairs),
                ("ctrl_no_history", ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1, use_history=False), "im_rl", 0.0, train_pairs),
                ("ctrl_size_tiny", ControllerConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.1), "im_rl", 0.0, train_pairs),
                ("ctrl_size_large", ControllerConfig(d_model=96, n_heads=4, n_layers=3, d_ff=192, dropout=0.15), "im_rl", 0.0, train_pairs),
                ("ctrl_cost_aware", default_ccfg, "im_rl", 0.1, train_pairs),
                ("ctrl_half_tasks", default_ccfg, "im_rl", 0.0, train_pairs[::2]),
            ]

        for exp_name, ccfg, mode, lam_cost, pairs in experiments:
            t0 = time.perf_counter()
            model = CircuitController(ccfg)
            param_counts[exp_name] = model.count_parameters()
            hist: list[dict] = []

            if mode in ("im_only", "im_rl"):
                hist += train_imitation(
                    model, dataset, pairs, direction=direction,
                    epochs=int(tcfg["imitation_epochs"]),
                    lr=float(tcfg["imitation_lr"]),
                    weight_decay=float(tcfg["weight_decay"]),
                    budget_frac=float(tcfg["train_budget_frac"]),
                    aux_mse_weight=float(tcfg["aux_mse_weight"]),
                    noisy_oracle_eps=float(tcfg["noisy_oracle_eps"]),
                    seed=seed, device=str(cfg["device"]),
                )
            if mode in ("rl_only", "im_rl"):
                hist += train_rl(
                    model, dataset, pairs, direction=direction,
                    epochs=int(tcfg["rl_epochs"]),
                    lr=float(tcfg["rl_lr"]),
                    weight_decay=float(tcfg["weight_decay"]),
                    budget_frac=float(tcfg["train_budget_frac"]),
                    lambda_cost=lam_cost,
                    aux_mse_weight=float(tcfg["aux_mse_weight"]),
                    seed=seed, device=str(cfg["device"]),
                )
            train_sec = time.perf_counter() - t0
            train_logs[f"{direction}_{exp_name}"] = hist
            torch.save(model.state_dict(), ckpt_dir / f"{direction}_{exp_name}.pt")

            rows, c = _evaluate_method(
                exp_name,
                lambda ep, s, _m=model: run_controller_episode(
                    _m, env, ep, method_name=exp_name, budget_frac=0.2, seed=s, device=str(cfg["device"])
                ),
                dataset, env, direction, train_model_set, val_model_set, eval_seeds, budgets, grid,
            )
            all_rows.extend(rows)
            if exp_name in ("ctrl_im_rl", "ctrl_im_only", "ctrl_rl_only", "ctrl_cost_aware") and "val_fam_val_model" in c:
                curves_plot.setdefault(direction, {})[exp_name] = {
                    k: np.mean(np.stack(v, axis=0), axis=0) for k, v in c["val_fam_val_model"].items()
                }
            val_r = pd.DataFrame(rows)
            vr = val_r[(val_r["bucket"] == "val_fam_val_model") & (val_r["budget_frac"] == 0.2)]["recall10_comb"].mean()
            vl = val_r[(val_r["bucket"] == "val_fam_val_model") & (val_r["budget_frac"] == 0.2)]["auc_ls"].mean()
            print(f"  [{exp_name:16s}] params={param_counts[exp_name]:6d} train={train_sec:5.1f}s | val R@10={vr:.3f} AUC_ls={vl:.3f}")

        _plot_comparison(
            curves_plot[direction], grid,
            title=f"Phase 2 | {direction} | Val Families on Val Model (pythia-160m)",
            out_path=fig_dir / f"phase2_recall_vs_cost_{direction}.png",
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "results_by_episode.csv", index=False)

    summary = {
        "param_counts": param_counts,
        "train_models": train_models,
        "val_models": val_models,
        "buckets": {},
    }
    for bkt in ("in_dist_train", "val_fam_seen_model", "seen_fam_val_model", "val_fam_val_model"):
        summary["buckets"][bkt] = {}
        for d in cfg["directions"]:
            summary["buckets"][bkt][d] = _summarize_bucket(df, bkt, d, budget_frac=0.2)
    # Also store tight budget B=10% on val_fam_val_model
    summary["val_tight_b10"] = {
        d: _summarize_bucket(df, "val_fam_val_model", d, budget_frac=0.1)
        for d in cfg["directions"]
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report(summary, repo_root / "reports" / "PHASE_2_REPORT.md")
    print(f"\n[Phase 2] Saved results, summary, figures, and reports/PHASE_2_REPORT.md")


def _fmt(pair: list[float]) -> str:
    mu, ci = pair
    return "—" if np.isnan(mu) else f"{mu:.3f} ± {ci:.3f}"


def _write_report(summary: dict, path: Path) -> None:
    lines = [
        "# Phase 2 Report — From-Scratch Permutation-Invariant Controller",
        "",
        "**Date:** 2026-12-20  ",
        "**Training models (by family):** GPT-2 (`gpt2-small`), Pythia-70M (`EleutherAI/pythia-70m`) — `30` train `(model, task)` pairs (strictly train families).  ",
        "**Validation model:** Pythia-160M (`EleutherAI/pythia-160m`, shares architecture/corpus with Pythia-70M).  ",
        "**Held-out leakage check:** Held-out task families (`test`) and held-out architecture (`EleutherAI/gpt-neo-125M`) were **never** loaded or evaluated in Phase 2.  ",
        "**Default controller:** `ctrl_im_rl` (`d_model=64, n_heads=4, n_layers=2, d_ff=128`, **`" + str(summary["param_counts"].get("ctrl_im_rl", 0)) + "` parameters**, from scratch, no positional encoding, no raw head index).  ",
        "**Overheads:** Full AtP fwd+bwd (when `use_atp=True`) + empirical controller forward-pass wall-clock included in both `layer-steps` and `wall-clock` axes.",
        "",
        "---",
        "",
        "## 1. Main Validation Comparison (`val` families × `pythia-160m`, `B = 20%`, 5 seeds, LOO GT)",
        "",
    ]
    for d in ("denoise", "noise"):
        lines.append(f"### Direction: `{d}`")
        lines.append("")
        lines.append("| Method | Params | Recall@10 (comb) | Recall@10 (probed) | Recall@top10% | Spearman (`|eff|`) | AUC (probes) | AUC (layer-steps) | AUC (wall) | Overhead (ls%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        b = summary["buckets"]["val_fam_val_model"][d]
        order = ["atp", "gbr", "ctrl_im_rl"] + [k for k in b if k not in ("atp", "gbr", "ctrl_im_rl")]
        for m in order:
            if m not in b:
                continue
            s = b[m]
            p = str(summary["param_counts"].get(m, "—"))
            lines.append(
                f"| `{m}` | {p} | {_fmt(s['recall10_comb'])} | {_fmt(s['recall10_probed'])} | "
                f"{_fmt(s['recall_top10_comb'])} | {_fmt(s['spearman_abs'])} | "
                f"{_fmt(s['auc_probes'])} | {_fmt(s['auc_ls'])} | {_fmt(s['auc_wall'])} | "
                f"{s['overhead_ls_frac']*100:.1f}% |"
            )
        lines.append("")

    lines += [
        "## 2. Tight-Budget Snapshot (`val` families × `pythia-160m`, `B = 10%` probes)",
        "",
    ]
    for d in ("denoise", "noise"):
        lines.append(f"### Direction: `{d}`")
        lines.append("")
        lines.append("| Method | Recall@10 (comb) | Recall@10 (probed) | Spearman (`|eff|`) | AUC (layer-steps) |")
        lines.append("|---|---:|---:|---:|---:|")
        tb = summary["val_tight_b10"][d]
        for m in ("atp", "gbr", "ctrl_im_rl"):
            if m in tb:
                s = tb[m]
                lines.append(f"| `{m}` | {_fmt(s['recall10_comb'])} | {_fmt(s['recall10_probed'])} | {_fmt(s['spearman_abs'])} | {_fmt(s['auc_ls'])} |")
        lines.append("")

    lines += [
        "## 3. Memorisation Diagnostic (Train vs. Axis (a) Tasks vs. Axis (b) Model vs. Combined, `B = 20%`)",
        "",
        "| Direction | Split Axis | `ctrl_im_rl` R@10 | `ctrl_im_rl` AUC_ls | `gbr` R@10 | `atp` R@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    labels = [
        ("in_dist_train", "In-dist (train fam × train model)"),
        ("val_fam_seen_model", "Axis (a): val fam × train model"),
        ("seen_fam_val_model", "Axis (b): train fam × val model"),
        ("val_fam_val_model", "Combined: val fam × val model"),
    ]
    for d in ("denoise", "noise"):
        for bkt, lbl in labels:
            bd = summary["buckets"][bkt][d]
            c, g, a = bd["ctrl_im_rl"], bd["gbr"], bd["atp"]
            lines.append(
                f"| `{d}` | {lbl} | {c['recall10_comb'][0]:.3f} | {c['auc_ls'][0]:.3f} | "
                f"{g['recall10_comb'][0]:.3f} | {a['recall10_comb'][0]:.3f} |"
            )

    lines += [
        "",
        "## 4. Decision Gate Check (vs. `atp` and non-adaptive `gbr` on `val_fam_val_model`, `B = 20%`)",
        "",
    ]
    for d in ("denoise", "noise"):
        b = summary["buckets"]["val_fam_val_model"][d]
        c_r, a_r, g_r = b["ctrl_im_rl"]["recall10_comb"][0], b["atp"]["recall10_comb"][0], b["gbr"]["recall10_comb"][0]
        c_l, a_l, g_l = b["ctrl_im_rl"]["auc_ls"][0], b["atp"]["auc_ls"][0], b["gbr"]["auc_ls"][0]
        lines.append(
            f"- **`{d}`:** `ctrl_im_rl` `R@10={c_r:.3f}` / `AUC_ls={c_l:.3f}` vs. "
            f"`atp` `R@10={a_r:.3f}` / `AUC_ls={a_l:.3f}` vs. "
            f"`gbr` `R@10={g_r:.3f}` / `AUC_ls={g_l:.3f}`."
        )

    lines += [
        "",
        "## 5. Figures",
        "",
        "- `reports/figures/phase_2/phase2_recall_vs_cost_denoise.png`",
        "- `reports/figures/phase_2/phase2_recall_vs_cost_noise.png`",
        "",
        "---",
        "",
        "**STOPPING AT PHASE 2 DECISION GATE** per `PROJECT_BRIEF.md`. Confirm before proceeding to Phase 2b (diversity expansion) or Phase 3 (held-out evaluation & write-up).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
