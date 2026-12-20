"""Phase 3 follow-up diagnostics: A3 (val fallback check), B4 (induction top-10),
and B5 (IOI 8-node edge graph vs 8-random-node null).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_repo_root, seed_everything
from src.controller import CircuitController, ControllerConfig
from src.controller.train import run_controller_episode
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import compute_curve, evaluate_at_budget, mean_ci95
from src.models.loader import enumerate_components, load_model, unload_model
from src.patching.patch import compute_metric, get_cache_names, run_with_cache_and_metric
from src.tasks.registry import build_task


def _compute_edge_graph(model, batch, components, node_idxs, c_cache, x_cache, mc, mx, denom):
    """Exact same first-order causal edge intervention pipeline for any node subset."""
    chosen = sorted([components[i] for i in node_idxs], key=lambda c: (c.layer, c.idx))
    grads: dict[str, torch.Tensor] = {}
    bwd_hooks = []
    for c in chosen:
        def _mk(n=c.hook_name):
            def _b(g, hook):
                grads[n] = g.detach()
            return _b
        bwd_hooks.append((c.hook_name, _mk()))
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        with model.hooks(fwd_hooks=[], bwd_hooks=bwd_hooks):
            logits = model(batch.clean_tokens, return_type="logits")
            mval = compute_metric(logits, batch.metric_type, batch.correct_ids, batch.incorrect_ids)
            (mval * batch.clean_tokens.shape[0]).backward()
    model.zero_grad(set_to_none=True)

    edges = []
    n_possible = 0
    for src in chosen:
        dst_list = [d for d in chosen if d.layer > src.layer]
        n_possible += len(dst_list)
        if not dst_list:
            continue
        def _src_hook(val, hook, _src=src):
            out = val.clone()
            if _src.is_mlp:
                out[:] = x_cache[_src.hook_name]
            else:
                out[:, :, _src.head, :] = x_cache[_src.hook_name][:, :, _src.head, :]
            return out
        cap: dict[str, torch.Tensor] = {}
        fwd = [(src.hook_name, _src_hook)]
        for d in dst_list:
            def _cap(val, hook, _k=d.hook_name):
                cap[_k] = val.detach()
            fwd.append((d.hook_name, _cap))
        with torch.no_grad():
            with model.hooks(fwd_hooks=fwd):
                _ = model(batch.clean_tokens, return_type="logits")
        for d in dst_list:
            g = grads[d.hook_name]
            if d.is_mlp:
                delta = c_cache[d.hook_name] - cap[d.hook_name]
                w = float((g * delta).sum(dim=(1, 2)).mean().item() / denom)
            else:
                delta = c_cache[d.hook_name][:, :, d.head, :] - cap[d.hook_name][:, :, d.head, :]
                gh = g[:, :, d.head, :]
                w = float((gh * delta).sum(dim=(1, 2)).mean().item() / denom)
            edges.append({"src": src.name, "dst": d.name, "weight": w})

    abs_w = np.array([abs(e["weight"]) for e in edges], dtype=np.float64)
    # Pre-stated threshold rule: |edge weight| >= 0.05 (matching circuit membership tau=0.05)
    kept_tau = [e for e in edges if abs(e["weight"]) >= 0.05]
    return {
        "nodes": [c.name for c in chosen],
        "n_possible_forward_edges": n_possible,
        "n_edges_raw": len(edges),
        "n_edges_abs_ge_005": len(kept_tau),
        "density_abs_ge_005": float(len(kept_tau)) / float(max(n_possible, 1)),
        "weight_abs_min": float(abs_w.min()) if len(abs_w) else 0.0,
        "weight_abs_median": float(np.median(abs_w)) if len(abs_w) else 0.0,
        "weight_abs_max": float(abs_w.max()) if len(abs_w) else 0.0,
        "weight_abs_mean": float(abs_w.mean()) if len(abs_w) else 0.0,
        "kept_edges_ge_005": sorted(kept_tau, key=lambda e: -abs(e["weight"])),
        "top10_edges": sorted(edges, key=lambda e: -abs(e["weight"]))[:10],
    }


def main() -> None:
    repo = get_repo_root()
    seed_everything(42)
    ds = ProbingDataset(repo / "data/stage_0b")
    env = OfflineProbingEnv(ds)
    ccfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    out: dict = {}

    # A3: Compare fallback_mode='effect_head' vs 'atp' STRICTLY on validation (pythia-160m val)
    print("=== A3: Fallback selection on VALIDATION only (pythia-160m val, B=20%) ===")
    out["a3_val_fallback"] = {}
    for d in ("denoise", "noise"):
        mdl = CircuitController(ccfg)
        mdl.load_state_dict(torch.load(repo / f"checkpoints/phase_2/{d}_ctrl_im_only_clean.pt", map_location="cpu", weights_only=True))
        mdl.eval()
        val_pairs = ds.list_pairs(models=["EleutherAI/pythia-160m"], task_splits=["val"])
        out["a3_val_fallback"][d] = {}
        for fmode in ("effect_head", "atp"):
            r10, sp, als = [], [], []
            for m, t in val_pairs:
                tc = ds.entries[(m, t)]
                sr, ss, sa = [], [], []
                for s in range(5):
                    rng = np.random.default_rng(s * 1009 + hash((m, t, d)) % 10000)
                    b_idx = int(rng.integers(0, tc.effects[d].shape[0]))
                    ep = ds.get_episode(m, t, d, b_idx)
                    res = run_controller_episode(mdl, env, ep, f"ctrl_{fmode}", 0.2, seed=s, fallback_mode=fmode)
                    ev = evaluate_at_budget(res, ep, 0.2, k=10)
                    cv = compute_curve(res, ep, k=10)
                    sr.append(ev["recall_combined"]); ss.append(ev["spearman_abs"]); sa.append(float(cv["auc_ls"]))
                r10.append(np.mean(sr)); sp.append(np.mean(ss)); als.append(np.mean(sa))
            out["a3_val_fallback"][d][fmode] = {
                "r10_comb": list(mean_ci95(r10)),
                "spearman_abs": list(mean_ci95(sp)),
                "auc_ls": list(mean_ci95(als)),
            }
            print(f"  {d:8s} fallback={fmode:11s} | R@10={np.mean(r10):.3f} | Spearman={np.mean(sp):.3f} | AUC_ls={np.mean(als):.3f}")

    # B4: Induction top-10 comparison on gpt2-small (denoise, batch 0)
    print("\n=== B4: Induction top-10 (gpt2-small, denoise; IN TRAINING SPLIT) ===")
    m_im = CircuitController(ccfg)
    m_im.load_state_dict(torch.load(repo / "checkpoints/phase_2/denoise_ctrl_im_only_clean.pt", map_location="cpu", weights_only=True))
    m_im.eval()
    ep_ind = ds.get_episode("gpt2-small", "induction", "denoise", 0)
    atp_ind = ep_ind.features[:, ep_ind.feature_names.index("atp_mean")]
    top_atp = np.argsort(-np.abs(atp_ind))[:10].tolist()
    res_ctrl = run_controller_episode(m_im, env, ep_ind, "ctrl_im_only", 0.2, seed=0)
    top_ctrl = res_ctrl.probe_order[:10]

    b4 = {
        "in_training_split": True,
        "overlap_count": len(set(top_atp) & set(top_ctrl)),
        "ctrl_im_only": [
            {"name": ep_ind.component_names[i], "pop_effect": float(ep_ind.population_gt[i]), "atp": float(atp_ind[i])}
            for i in top_ctrl
        ],
        "atp": [
            {"name": ep_ind.component_names[i], "pop_effect": float(ep_ind.population_gt[i]), "atp": float(atp_ind[i])}
            for i in top_atp
        ],
    }
    print(f"  Overlap: {b4['overlap_count']}/10")
    print("  ctrl_im_only:", [(x["name"], round(x["pop_effect"], 3)) for x in b4["ctrl_im_only"]])
    print("  atp         :", [(x["name"], round(x["pop_effect"], 3)) for x in b4["atp"]])
    out["b4_induction_top10"] = b4

    # B5: IOI edge graph vs 8 randomly chosen components null
    print("\n=== B5: IOI edge graph vs 8-random-node null (rule: |weight| >= 0.05) ===")
    model = load_model("gpt2-small", device=torch.device("cpu"), dtype=torch.float32)
    try:
        comps = enumerate_components(model)
        cache_names = get_cache_names(model, include_resid_pre=True, include_pattern=False, include_embeddings=False)
        tres = build_task("ioi", model, n_batches=1, batch_size=24, seed=42, device=torch.device("cpu"))
        batch = tres.batches[0]
        mc, c_cache = run_with_cache_and_metric(model, batch.clean_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names)
        mx, x_cache = run_with_cache_and_metric(model, batch.corrupted_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names)

        ep_ioi = ds.get_episode("gpt2-small", "ioi", "denoise", 0)
        top8_ctrl = run_controller_episode(m_im, env, ep_ioi, "ctrl_im_only", 0.2, seed=0).probe_order[:8]
        ioi_g = _compute_edge_graph(model, batch, comps, top8_ctrl, c_cache, x_cache, mc, mx, mc - mx)

        rng = np.random.default_rng(123)
        rand8 = rng.choice(len(comps), size=8, replace=False).tolist()
        null_g = _compute_edge_graph(model, batch, comps, rand8, c_cache, x_cache, mc, mx, mc - mx)

        print(f"  IOI top-8  : raw={ioi_g['n_edges_raw']} | >=0.05: {ioi_g['n_edges_abs_ge_005']}/{ioi_g['n_possible_forward_edges']} (density={ioi_g['density_abs_ge_005']:.3f}) | |w| med={ioi_g['weight_abs_median']:.4f} max={ioi_g['weight_abs_max']:.4f}")
        print(f"  Random-8   : raw={null_g['n_edges_raw']} | >=0.05: {null_g['n_edges_abs_ge_005']}/{null_g['n_possible_forward_edges']} (density={null_g['density_abs_ge_005']:.3f}) | |w| med={null_g['weight_abs_median']:.4f} max={null_g['weight_abs_max']:.4f}")
        out["b5_ioi_vs_null"] = {"rule": "|weight| >= 0.05", "ioi_top8": ioi_g, "random_null_8": null_g}
    finally:
        unload_model(model)

    out_path = repo / "reports/phase_3/followup_ab.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
