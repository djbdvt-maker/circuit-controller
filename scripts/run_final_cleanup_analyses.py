"""Final cleanup analyses:
1. Item 1 (exploratory, post-hoc): Independent/disjoint-batch stratification for D11.
   - Measure AtP's mean R@10 (B=20%, k=10, denoise) per (model, task) on batches 0-4 ONLY.
   - Assign stratum: hard_atp_lt_085 if AtP R@10(b=0..4) < 0.85, else easy_atp_ge_085.
   - Evaluate ALL methods (random, atp, gbr, ctrl_im_only_atp_fb) ONLY on disjoint batches 5-9.
   - Also report unstratified results across batches 5-9 right next to them.
2. Item 2: Full clean imitation-only ablations (no RL) on pythia-160m val (denoise, B=20%):
   - im_default, im_no_atp, im_no_history, im_size_tiny, im_size_large, im_half_tasks
   - Metrics: R@10 (comb & probed), Spearman, AUC (probes, layer-steps, wall-clock), overhead (ls%),
     each reported with std over seeds AND mean across tasks.
   - Paired Wilcoxon test of im_no_atp vs im_default across the 7 validation tasks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import fit_regressors, run_baseline
from src.config import get_repo_root, seed_everything
from src.controller import CircuitController, ControllerConfig
from src.controller.train import run_controller_episode, train_imitation
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import compute_curve, evaluate_at_budget, mean_ci95


def _bucket(model: str, task_split: str) -> str:
    train_models = {"gpt2-small", "EleutherAI/pythia-70m"}
    val_model = "EleutherAI/pythia-160m"
    test_model = "EleutherAI/gpt-neo-125M"
    if model in train_models and task_split == "train":
        return "in_dist_train"
    if model in train_models and task_split == "val":
        return "val_fam_seen_model"
    if model == val_model and task_split == "train":
        return "seen_fam_val_model"
    if model == val_model and task_split == "val":
        return "val_fam_val_model"
    if model == test_model and task_split == "test":
        return "heldout_both"
    if model == test_model and task_split == "train":
        return "seen_fam_heldout_model"
    if model in train_models and task_split == "test":
        return "heldout_fam_seen_model"
    return "other"


def main() -> None:
    repo = get_repo_root()
    seed_everything(42)
    ds = ProbingDataset(repo / "data/stage_0b")
    env = OfflineProbingEnv(ds)
    train_models = ["gpt2-small", "EleutherAI/pythia-70m"]
    ccfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    eval_seeds = [0, 1, 2, 3, 4]

    out: dict = {"item1_disjoint_d11": {}, "item2_full_im_ablations": {}}

    # ------------------------------------------------------------------
    # Item 1: Disjoint-batch stratification (batches 0-4 -> strata, 5-9 -> eval)
    # ------------------------------------------------------------------
    print("=== Item 1: Disjoint-batch stratification (batches 0-4 -> strata, 5-9 -> eval) ===")
    d = "denoise"
    regs = fit_regressors(ds, train_models, d, seed=42)
    m_im = CircuitController(ccfg)
    m_im.load_state_dict(torch.load(repo / "checkpoints/phase_2/denoise_ctrl_im_only_clean.pt", map_location="cpu", weights_only=True))
    m_im.eval()

    eval_buckets = {"val_fam_val_model", "heldout_both", "seen_fam_heldout_model", "heldout_fam_seen_model"}
    eval_pairs = [(m, t) for (m, t), tc in sorted(ds.entries.items()) if _bucket(m, tc.split) in eval_buckets]

    # Step 1a: Measure AtP R@10 on batches 0-4 ONLY
    strata: dict[tuple[str, str], str] = {}
    strata_scores: dict[str, float] = {}
    for m, t in eval_pairs:
        r_b04 = []
        for b in range(5):
            ep = ds.get_episode(m, t, d, b)
            res = run_baseline("atp", env, ep, seed=b)
            r_b04.append(evaluate_at_budget(res, ep, 0.2, k=10)["recall_combined"])
        mu = float(np.mean(r_b04))
        strata[(m, t)] = "hard_atp_lt_085" if mu < 0.85 else "easy_atp_ge_085"
        strata_scores[f"{m}|{t}"] = mu

    n_hard = sum(1 for v in strata.values() if v == "hard_atp_lt_085")
    n_easy = sum(1 for v in strata.values() if v == "easy_atp_ge_085")
    print(f"  Strata from batches 0-4: hard={n_hard}, easy={n_easy} (total={len(eval_pairs)})")

    # Step 1b: Evaluate ALL methods ONLY on disjoint batches 5-9
    rows_d11 = []
    methods = {
        "random": lambda ep, s: run_baseline("random", env, ep, seed=s),
        "atp": lambda ep, s: run_baseline("atp", env, ep, seed=s),
        "gbr": lambda ep, s: run_baseline("gbr", env, ep, seed=s, regressor=regs["gbr"]),
        "ctrl_im_only_atp_fb": lambda ep, s: run_controller_episode(m_im, env, ep, "ctrl_im_only_atp_fb", 0.2, seed=s, fallback_mode="atp"),
    }
    for m, t in eval_pairs:
        st = strata[(m, t)]
        for b in range(5, 10):
            ep = ds.get_episode(m, t, d, b)
            for mname, fn in methods.items():
                res = fn(ep, b)
                for bf in (0.02, 0.05):
                    for kk in (3, 5):
                        ev = evaluate_at_budget(res, ep, bf, k=kk)
                        rows_d11.append({
                            "model": m, "task": t, "batch_idx": b, "stratum": st,
                            "method": mname, "budget_frac": bf, "k": kk, "recall_comb": ev["recall_combined"],
                        })
    df11 = pd.DataFrame(rows_d11)
    d11_summary = {"n_hard": n_hard, "n_easy": n_easy, "n_total": len(eval_pairs), "strata_scores_b04": strata_scores, "tables": {}}
    for st_key in ("unstratified", "hard_atp_lt_085", "easy_atp_ge_085"):
        sub = df11 if st_key == "unstratified" else df11[df11["stratum"] == st_key]
        d11_summary["tables"][st_key] = {}
        for bf in (0.02, 0.05):
            for kk in (3, 5):
                cell = f"B{int(bf*100)}_k{kk}"
                d11_summary["tables"][st_key][cell] = {}
                for mname in ("random", "atp", "gbr", "ctrl_im_only_atp_fb"):
                    vals = sub[(sub["budget_frac"] == bf) & (sub["k"] == kk) & (sub["method"] == mname)]["recall_comb"].values
                    d11_summary["tables"][st_key][cell][mname] = float(np.mean(vals)) if len(vals) else float("nan")
        print(f"  [{st_key:16s}]", {k: {m: round(v, 3) for m, v in vm.items()} for k, vm in d11_summary["tables"][st_key].items()})
    out["item1_disjoint_d11"] = d11_summary

    # ------------------------------------------------------------------
    # Item 2: Full clean imitation-only ablations + paired im_no_atp vs im_default
    # ------------------------------------------------------------------
    print("\n=== Item 2: Full clean imitation-only ablations (pythia-160m val, denoise, B=20%) ===")
    tp = ds.list_pairs(models=train_models, task_splits=["train"])
    val_pairs = ds.list_pairs(models=["EleutherAI/pythia-160m"], task_splits=["val"])
    abls = [
        ("im_default", ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1), tp),
        ("im_no_atp", ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1, use_atp=False), tp),
        ("im_no_history", ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1, use_history=False), tp),
        ("im_size_tiny", ControllerConfig(d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.1), tp),
        ("im_size_large", ControllerConfig(d_model=96, n_heads=4, n_layers=3, d_ff=192, dropout=0.15), tp),
        ("im_half_tasks", ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1), tp[::2]),
    ]

    per_task_abl: dict[str, dict[str, list[float]]] = {}
    for name, acfg, pairs in abls:
        t0 = time.perf_counter()
        mdl = CircuitController(acfg)
        train_imitation(mdl, ds, pairs, "denoise", epochs=20, lr=1e-3, weight_decay=1e-2, budget_frac=0.2, aux_mse_weight=0.5, noisy_oracle_eps=0.1, seed=42)
        mdl.eval()
        train_sec = time.perf_counter() - t0

        seed_rows = []
        task_r10, task_auc_ls = [], []
        for m, t in val_pairs:
            tc = ds.entries[(m, t)]
            tr, ta = [], []
            for s in eval_seeds:
                rng = np.random.default_rng(s * 1009 + sum(ord(c) for c in f"{m}|{t}|denoise"))
                ep = ds.get_episode(m, t, "denoise", int(rng.integers(0, tc.effects["denoise"].shape[0])))
                res = run_controller_episode(mdl, env, ep, name, 0.2, seed=s, fallback_mode="effect_head")
                ev = evaluate_at_budget(res, ep, 0.2, k=10)
                cv = compute_curve(res, ep, k=10)
                seed_rows.append({
                    "task": t, "seed": s,
                    "r10_comb": ev["recall_combined"], "r10_probed": ev["recall_probed"],
                    "spearman": ev["spearman_abs"],
                    "auc_probes": float(cv["auc_probes"]), "auc_ls": float(cv["auc_ls"]), "auc_wall": float(cv["auc_wall"]),
                    "overhead_ls_frac": res.overhead_layer_steps / float(ep.exhaustive_layer_steps),
                })
                tr.append(ev["recall_combined"]); ta.append(float(cv["auc_ls"]))
            task_r10.append(float(np.mean(tr))); task_auc_ls.append(float(np.mean(ta)))

        per_task_abl[name] = {"r10_comb": task_r10, "auc_ls": task_auc_ls}
        sdf = pd.DataFrame(seed_rows)
        # Std over seeds (after averaging tasks per seed)
        by_seed = sdf.groupby("seed").mean(numeric_only=True)
        # Mean & 95% CI across tasks (after averaging seeds per task)
        by_task = sdf.groupby("task").mean(numeric_only=True)
        metrics_out = {}
        for col in ("r10_comb", "r10_probed", "spearman", "auc_probes", "auc_ls", "auc_wall", "overhead_ls_frac"):
            mu, ci = mean_ci95(by_task[col].values)
            metrics_out[col] = {"mean": mu, "ci95_tasks": ci, "std_seeds": float(by_seed[col].std(ddof=1))}
        out["item2_full_im_ablations"][name] = {"params": mdl.count_parameters(), "train_sec": round(train_sec, 1), "metrics": metrics_out}
        print(
            f"  {name:14s} p={mdl.count_parameters():6d} | "
            f"R@10={metrics_out['r10_comb']['mean']:.3f} (sd={metrics_out['r10_comb']['std_seeds']:.3f}) "
            f"prob={metrics_out['r10_probed']['mean']:.3f} Sp={metrics_out['spearman']['mean']:.3f} "
            f"AUCp={metrics_out['auc_probes']['mean']:.3f} AUCl={metrics_out['auc_ls']['mean']:.3f} "
            f"AUCw={metrics_out['auc_wall']['mean']:.3f} ov={metrics_out['overhead_ls_frac']['mean']*100:.1f}%"
        )

    # Paired Wilcoxon: im_no_atp vs im_default across 7 validation tasks
    diff_r10 = np.array(per_task_abl["im_no_atp"]["r10_comb"]) - np.array(per_task_abl["im_default"]["r10_comb"])
    diff_auc = np.array(per_task_abl["im_no_atp"]["auc_ls"]) - np.array(per_task_abl["im_default"]["auc_ls"])
    p_r10 = 1.0 if np.allclose(diff_r10, 0.0) else float(wilcoxon(diff_r10, alternative="two-sided", zero_method="wilcox").pvalue)
    p_auc = 1.0 if np.allclose(diff_auc, 0.0) else float(wilcoxon(diff_auc, alternative="two-sided", zero_method="wilcox").pvalue)
    out["item2_paired_no_atp_vs_default"] = {
        "n_tasks": len(val_pairs),
        "r10_comb": {"mean_diff": float(diff_r10.mean()), "p_raw": p_r10, "per_task_diffs": diff_r10.tolist()},
        "auc_ls": {"mean_diff": float(diff_auc.mean()), "p_raw": p_auc, "per_task_diffs": diff_auc.tolist()},
    }
    print(f"\n  Paired im_no_atp - im_default (n=7): R@10 diff={diff_r10.mean():+.3f} (p={p_r10:.3f}) | AUC_ls diff={diff_auc.mean():+.3f} (p={p_auc:.3f})")

    out_path = repo / "reports/phase_3/final_cleanup_analyses.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
