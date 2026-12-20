"""Phase 3 follow-up Section D + regenerated A2/A3 held-out tables (local CPU).

Covers:
- D8: Phase 0 LOO noise-floor ceilings next to every split bucket
- A2/A3: Regenerated held-out results with FIXED per-episode random seeding AND
  both effect_head and validation-selected atp fallback for ctrl_im_only
- D9: Train vs validation-family memorisation diagnostic for ctrl_im_only (NOT RL)
- D10: Clean imitation-only ablations (no_atp, no_history, size_tiny, size_large, half_tasks)
- D11 (POST-HOC): Exploratory B = 2% and 5%, k = 3 and 5, stratified by AtP accuracy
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
from src.eval.metrics import compute_curve, evaluate_at_budget, mean_ci95, recall_at_k_combined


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


def _noise_ceiling(ds: ProbingDataset, pairs: list[tuple[str, str]], direction: str, k: int) -> float:
    vals = []
    for m, t in pairs:
        eff = ds.entries[(m, t)].effects[direction]
        B = eff.shape[0]
        recs = []
        for b in range(B):
            mask = np.ones(B, dtype=bool); mask[b] = False
            pop = np.abs(eff[mask].mean(axis=0))
            recs.append(recall_at_k_combined(np.abs(eff[b]), pop, k=k))
        vals.append(float(np.mean(recs)))
    return float(np.mean(vals)) if vals else float("nan")


def _holm(diff_map: dict[str, np.ndarray]) -> dict:
    raw = {}
    for name, diffs in diff_map.items():
        diffs = np.asarray(diffs, dtype=np.float64)
        p = 1.0 if np.allclose(diffs, 0.0) else float(wilcoxon(diffs, alternative="two-sided", zero_method="wilcox").pvalue)
        raw[name] = {"n": int(len(diffs)), "mean_diff": float(np.mean(diffs)), "p_raw": p}
    ordered = sorted(raw.items(), key=lambda kv: kv[1]["p_raw"])
    m = len(ordered)
    out = {}
    for r, (name, info) in enumerate(ordered):
        thresh = 0.05 / float(m - r)
        out[name] = {
            **info,
            "p_holm": float(min(1.0, info["p_raw"] * (m - r))),
            "alpha_holm": float(thresh),
            "significant_and_better": bool((info["p_raw"] < thresh) and (info["mean_diff"] > 0.0)),
        }
    return out


def main() -> None:
    repo = get_repo_root()
    seed_everything(42)
    ds = ProbingDataset(repo / "data/stage_0b")
    env = OfflineProbingEnv(ds)
    train_models = ["gpt2-small", "EleutherAI/pythia-70m"]
    ccfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    eval_seeds = [0, 1, 2, 3, 4]

    out: dict = {"ceilings": {}, "regenerated": {}, "significance": {}, "d9_diagnostic": {}, "d10_ablations": {}, "d11_posthoc": {}}

    # D8: LOO noise ceilings per bucket
    print("=== D8: Noise-floor ceilings ===")
    pairs_by_bkt: dict[str, list[tuple[str, str]]] = {}
    for (m, t), tc in sorted(ds.entries.items()):
        pairs_by_bkt.setdefault(_bucket(m, tc.split), []).append((m, t))
    for bkt in ("in_dist_train", "val_fam_seen_model", "seen_fam_val_model", "val_fam_val_model", "heldout_both", "seen_fam_heldout_model", "heldout_fam_seen_model"):
        out["ceilings"][bkt] = {}
        for d in ("denoise", "noise"):
            out["ceilings"][bkt][d] = {
                "n_pairs": len(pairs_by_bkt.get(bkt, [])),
                "loo_k3": _noise_ceiling(ds, pairs_by_bkt.get(bkt, []), d, 3),
                "loo_k5": _noise_ceiling(ds, pairs_by_bkt.get(bkt, []), d, 5),
                "loo_k10": _noise_ceiling(ds, pairs_by_bkt.get(bkt, []), d, 10),
            }
        print(f"  {bkt:24s} denoise k10={out['ceilings'][bkt]['denoise']['loo_k10']:.3f} | noise k10={out['ceilings'][bkt]['noise']['loo_k10']:.3f}")

    # A2/A3 + D9 + D11
    all_rows = []
    posthoc_rows = []
    for d in ("denoise", "noise"):
        print(f"\n=== A2/A3 + D9 + D11 ({d}) ===")
        regs = fit_regressors(ds, train_models, d, seed=42)
        m_im = CircuitController(ccfg)
        m_im.load_state_dict(torch.load(repo / f"checkpoints/phase_2/{d}_ctrl_im_only_clean.pt", map_location="cpu", weights_only=True))
        m_im.eval()

        methods = {
            "random": lambda ep, s: run_baseline("random", env, ep, seed=s),
            "atp": lambda ep, s: run_baseline("atp", env, ep, seed=s),
            "gbr": lambda ep, s: run_baseline("gbr", env, ep, seed=s, regressor=regs["gbr"]),
            "ctrl_im_only_head": lambda ep, s: run_controller_episode(m_im, env, ep, "ctrl_im_only_head", 0.2, seed=s, fallback_mode="effect_head"),
            "ctrl_im_only_atp_fb": lambda ep, s: run_controller_episode(m_im, env, ep, "ctrl_im_only_atp_fb", 0.2, seed=s, fallback_mode="atp"),
        }

        for (m, t), tc in sorted(ds.entries.items()):
            bkt = _bucket(m, tc.split)
            if bkt == "other":
                continue
            B = tc.effects[d].shape[0]
            for s in eval_seeds:
                rng = np.random.default_rng(s * 1009 + sum(ord(c) for c in f"{m}|{t}|{d}"))
                b_idx = int(rng.integers(0, B))
                ep = ds.get_episode(m, t, d, b_idx)
                for mname, fn in methods.items():
                    res = fn(ep, s)
                    c10 = compute_curve(res, ep, k=10)
                    ev10 = evaluate_at_budget(res, ep, 0.2, k=10)
                    all_rows.append({
                        "direction": d, "bucket": bkt, "model": m, "task": t, "seed": s, "method": mname,
                        "r10_comb": ev10["recall_combined"], "r10_probed": ev10["recall_probed"],
                        "spearman": ev10["spearman_abs"], "auc_probes": float(c10["auc_probes"]),
                        "auc_ls": float(c10["auc_ls"]), "overhead_ls_frac": res.overhead_layer_steps / float(ep.exhaustive_layer_steps),
                    })
                    # D11 POST-HOC: B = 2%, 5%, k = 3, 5
                    for bf in (0.02, 0.05):
                        for kk in (3, 5):
                            evp = evaluate_at_budget(res, ep, bf, k=kk)
                            posthoc_rows.append({
                                "direction": d, "bucket": bkt, "model": m, "task": t, "seed": s, "method": mname,
                                "budget_frac": bf, "k": kk, "recall_comb": evp["recall_combined"],
                                "recall_probed": evp["recall_probed"],
                            })

    df = pd.DataFrame(all_rows)
    for bkt in ("in_dist_train", "val_fam_seen_model", "seen_fam_val_model", "val_fam_val_model", "heldout_both", "seen_fam_heldout_model", "heldout_fam_seen_model"):
        out["regenerated"][bkt] = {}
        out["significance"][bkt] = {}
        for d in ("denoise", "noise"):
            sub = df[(df["bucket"] == bkt) & (df["direction"] == d)]
            out["regenerated"][bkt][d] = {}
            per_pair = {}
            for mname in ("random", "atp", "gbr", "ctrl_im_only_head", "ctrl_im_only_atp_fb"):
                grp = sub[sub["method"] == mname].groupby(["model", "task"]).mean(numeric_only=True).sort_index()
                per_pair[mname] = grp
                out["regenerated"][bkt][d][mname] = {
                    "n": int(len(grp)),
                    "r10_comb": list(mean_ci95(grp["r10_comb"].values)),
                    "r10_probed": list(mean_ci95(grp["r10_probed"].values)),
                    "spearman": list(mean_ci95(grp["spearman"].values)),
                    "auc_probes": list(mean_ci95(grp["auc_probes"].values)),
                    "auc_ls": list(mean_ci95(grp["auc_ls"].values)),
                    "overhead_ls_frac": float(grp["overhead_ls_frac"].mean()),
                }
            if bkt in ("heldout_both", "seen_fam_heldout_model", "heldout_fam_seen_model"):
                out["significance"][bkt][d] = {
                    "ctrl_atp_fb_r10": _holm({
                        "vs_atp": per_pair["ctrl_im_only_atp_fb"]["r10_comb"].values - per_pair["atp"]["r10_comb"].values,
                        "vs_gbr": per_pair["ctrl_im_only_atp_fb"]["r10_comb"].values - per_pair["gbr"]["r10_comb"].values,
                    }),
                    "ctrl_atp_fb_auc_ls": _holm({
                        "vs_atp": per_pair["ctrl_im_only_atp_fb"]["auc_ls"].values - per_pair["atp"]["auc_ls"].values,
                        "vs_gbr": per_pair["ctrl_im_only_atp_fb"]["auc_ls"].values - per_pair["gbr"]["auc_ls"].values,
                    }),
                }

    # Print key A2 check: fixed random on heldout_both
    print("\n  [A2 FIXED] random heldout_both denoise R@10:", out["regenerated"]["heldout_both"]["denoise"]["random"]["r10_comb"])
    print("  [A3 HELD-OUT] ctrl_im_only_atp_fb heldout_both denoise:", out["regenerated"]["heldout_both"]["denoise"]["ctrl_im_only_atp_fb"]["r10_comb"], "Sp:", out["regenerated"]["heldout_both"]["denoise"]["ctrl_im_only_atp_fb"]["spearman"])
    print("  [A3 HELD-OUT] ctrl_im_only_atp_fb heldout_both noise  :", out["regenerated"]["heldout_both"]["noise"]["ctrl_im_only_atp_fb"]["r10_comb"], "Sp:", out["regenerated"]["heldout_both"]["noise"]["ctrl_im_only_atp_fb"]["spearman"])

    # D11 Post-hoc summary stratified by per-(model, task) AtP R@10 (hard: < 0.85, easy: >= 0.85) on held-out + val
    dfp = pd.DataFrame(posthoc_rows)
    atp_acc = df[(df["method"] == "atp")].groupby(["direction", "model", "task"])["r10_comb"].mean().reset_index()
    atp_acc["stratum"] = np.where(atp_acc["r10_comb"] < 0.85, "hard_atp_lt_085", "easy_atp_ge_085")
    dfp = dfp.merge(atp_acc[["direction", "model", "task", "stratum"]], on=["direction", "model", "task"])
    dfp_eval = dfp[dfp["bucket"].isin(["val_fam_val_model", "heldout_both", "seen_fam_heldout_model", "heldout_fam_seen_model"])]
    for strat in ("hard_atp_lt_085", "easy_atp_ge_085"):
        out["d11_posthoc"][strat] = {}
        sub_s = dfp_eval[(dfp_eval["stratum"] == strat) & (dfp_eval["direction"] == "denoise")]
        n_pairs = int(sub_s[["model", "task"]].drop_duplicates().shape[0])
        out["d11_posthoc"][strat]["n_pairs_denoise"] = n_pairs
        for bf in (0.02, 0.05):
            for kk in (3, 5):
                key = f"B{int(bf*100)}_k{kk}"
                out["d11_posthoc"][strat][key] = {}
                for mname in ("atp", "gbr", "ctrl_im_only_atp_fb", "random"):
                    vals = sub_s[(sub_s["budget_frac"] == bf) & (sub_s["k"] == kk) & (sub_s["method"] == mname)]["recall_comb"].values
                    out["d11_posthoc"][strat][key][mname] = float(np.mean(vals)) if len(vals) else float("nan")

    # D10: Clean imitation-only ablations (denoise, val_fam_val_model pythia-160m)
    print("\n=== D10: Clean imitation-only ablations (denoise, pythia-160m val) ===")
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
    for name, acfg, pairs in abls:
        t0 = time.perf_counter()
        mdl = CircuitController(acfg)
        train_imitation(mdl, ds, pairs, "denoise", epochs=20, lr=1e-3, weight_decay=1e-2, budget_frac=0.2, aux_mse_weight=0.5, noisy_oracle_eps=0.1, seed=42)
        mdl.eval()
        r10_h, r10_a, auc_h, auc_a, rp_list = [], [], [], [], []
        for m, t in val_pairs:
            tc = ds.entries[(m, t)]
            sr_h, sr_a, sa_h, sa_a, sp_l = [], [], [], [], []
            for s in eval_seeds:
                rng = np.random.default_rng(s * 1009 + sum(ord(c) for c in f"{m}|{t}|denoise"))
                ep = ds.get_episode(m, t, "denoise", int(rng.integers(0, tc.effects["denoise"].shape[0])))
                rh = run_controller_episode(mdl, env, ep, name, 0.2, seed=s, fallback_mode="effect_head")
                sr_h.append(evaluate_at_budget(rh, ep, 0.2, k=10)["recall_combined"])
                sp_l.append(evaluate_at_budget(rh, ep, 0.2, k=10)["recall_probed"])
                sa_h.append(float(compute_curve(rh, ep, k=10)["auc_ls"]))
                if acfg.use_atp:
                    ra = run_controller_episode(mdl, env, ep, name, 0.2, seed=s, fallback_mode="atp")
                    sr_a.append(evaluate_at_budget(ra, ep, 0.2, k=10)["recall_combined"])
                    sa_a.append(float(compute_curve(ra, ep, k=10)["auc_ls"]))
            r10_h.append(np.mean(sr_h)); rp_list.append(np.mean(sp_l)); auc_h.append(np.mean(sa_h))
            if sr_a:
                r10_a.append(np.mean(sr_a)); auc_a.append(np.mean(sa_a))
        out["d10_ablations"][name] = {
            "params": mdl.count_parameters(),
            "train_sec": round(time.perf_counter() - t0, 1),
            "r10_comb_head": list(mean_ci95(r10_h)),
            "r10_probed": list(mean_ci95(rp_list)),
            "auc_ls_head": list(mean_ci95(auc_h)),
            "r10_comb_atp_fb": list(mean_ci95(r10_a)) if r10_a else None,
            "auc_ls_atp_fb": list(mean_ci95(auc_a)) if auc_a else None,
        }
        print(f"  {name:14s} params={mdl.count_parameters():6d} | R@10(head)={np.mean(r10_h):.3f} probed={np.mean(rp_list):.3f} AUC_ls={np.mean(auc_h):.3f}")

    out_path = repo / "reports/phase_3/followup_d.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
