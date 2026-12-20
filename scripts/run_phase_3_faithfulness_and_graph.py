"""Phase 3 faithfulness checks + top-component edge graph on gpt2-small (local CPU).

1. Faithfulness (IOI, greater_than, induction):
   - Keep-only (sufficiency): run corrupted prompt, patch ONLY top-10 discovered components.
   - Remove-only (necessity): run clean prompt, patch ONLY top-10 discovered components with corrupted.
   Compares ctrl_im_only vs atp vs random (k=10).
2. Edges & graph output (IOI):
   - Measures pairwise directed dependence among the top-8 components via clean->corrupt
     activation intervention at source and gradient-weighted delta at target (fast, exact to
     first order in target output). Exports JSON + PNG.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_repo_root, seed_everything
from src.controller import CircuitController, ControllerConfig
from src.controller.train import run_controller_episode
from src.env import OfflineProbingEnv, ProbingDataset
from src.models.loader import enumerate_components, load_model, unload_model
from src.patching.patch import compute_metric, get_cache_names, patch_components_multi, run_with_cache_and_metric
from src.tasks.registry import build_task


def _plot_graph(nodes: list[dict], edges: list[dict], out_path: Path) -> None:
    """Clean layered directed graph plot of the top IOI circuit components."""
    fig, ax = plt.subplots(figsize=(9, 6))
    # Position nodes by layer (y = layer) and evenly spaced x within layer
    by_layer: dict[int, list[dict]] = {}
    for nd in nodes:
        by_layer.setdefault(nd["layer"], []).append(nd)
    pos: dict[str, tuple[float, float]] = {}
    for layer, lnodes in sorted(by_layer.items()):
        xs = np.linspace(-1.0, 1.0, len(lnodes)) if len(lnodes) > 1 else [0.0]
        for x, nd in zip(xs, lnodes):
            pos[nd["name"]] = (float(x), float(layer))

    # Draw edges first
    max_w = max((abs(e["weight"]) for e in edges), default=1.0)
    for e in edges:
        if abs(e["weight"]) < 0.05 * max_w:
            continue
        x0, y0 = pos[e["src"]]
        x1, y1 = pos[e["dst"]]
        lw = 0.6 + 3.2 * (abs(e["weight"]) / max_w)
        col = "#c0392b" if e["weight"] < 0 else "#2980b9"
        ax.annotate(
            "",
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color=col, lw=lw, alpha=0.65, shrinkA=16, shrinkB=16),
        )

    # Draw nodes
    for nd in nodes:
        x, y = pos[nd["name"]]
        eff = nd["mean_effect"]
        col = "#2ecc71" if eff >= 0 else "#e74c3c"
        size = 380 + 900 * min(abs(eff), 1.0)
        ax.scatter([x], [y], s=size, color=col, edgecolors="#222222", linewidths=1.2, zorder=5)
        ax.text(x, y, nd["name"], ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

    ax.set_ylabel("Layer (0 = earliest)")
    ax.set_xticks([])
    ax.set_xlim(-1.4, 1.4)
    ax.set_title("GPT-2 small IOI Circuit — Top-8 Components & Directed Dependence\n(green=+effect, red=-effect; blue=+edge, red=-edge)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    repo = get_repo_root()
    seed_everything(42)
    out_dir = repo / "reports" / "phase_3"
    fig_dir = repo / "reports" / "figures" / "phase_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ds = ProbingDataset(repo / "data" / "stage_0b")
    env = OfflineProbingEnv(ds)
    ccfg = ControllerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    m_im = CircuitController(ccfg)
    m_im.load_state_dict(torch.load(repo / "checkpoints/phase_2/denoise_ctrl_im_only_clean.pt", map_location="cpu", weights_only=True))
    m_im.eval()

    device = torch.device("cpu")
    model = load_model("gpt2-small", device=device, dtype=torch.float32)
    components = enumerate_components(model)
    cache_names = get_cache_names(model, include_resid_pre=True, include_pattern=False, include_embeddings=False)
    k = 10

    faithfulness = {}
    graph_data = {}

    try:
        for task in ("ioi", "greater_than", "induction"):
            print(f"\n=== Faithfulness: gpt2-small / {task} (k={k}, denoise) ===")
            tres = build_task(task, model, n_batches=1, batch_size=24, seed=42, device=device)
            batch = tres.batches[0]
            mc, c_cache = run_with_cache_and_metric(
                model, batch.clean_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names
            )
            mx, x_cache = run_with_cache_and_metric(
                model, batch.corrupted_tokens, batch.metric_type, batch.correct_ids, batch.incorrect_ids, cache_names
            )

            ep = ds.get_episode("gpt2-small", task, "denoise", batch_idx=0)
            atp = ep.features[:, ep.feature_names.index("atp_mean")]
            top_atp = np.argsort(-np.abs(atp))[:k].tolist()
            res_ctrl = run_controller_episode(m_im, env, ep, "ctrl_im_only", 0.2, seed=0)
            top_ctrl = res_ctrl.probe_order[:k]
            rng = np.random.default_rng(42)
            top_rand = rng.choice(ep.n_components, size=k, replace=False).tolist()

            task_f = {}
            for name, idxs in [("ctrl_im_only", top_ctrl), ("atp", top_atp), ("random", top_rand)]:
                specs = [components[i] for i in idxs]
                # Keep-only (sufficiency): run corrupted, patch ONLY top-k with clean
                keep_eff = patch_components_multi(
                    model, batch.corrupted_tokens, c_cache, specs,
                    batch.metric_type, batch.correct_ids, batch.incorrect_ids,
                    mc, mx, direction="denoise",
                )
                # Remove-only (necessity): run clean, patch ONLY top-k with corrupted
                rem_eff = patch_components_multi(
                    model, batch.clean_tokens, x_cache, specs,
                    batch.metric_type, batch.correct_ids, batch.incorrect_ids,
                    mc, mx, direction="noise",
                )
                task_f[name] = {
                    "keep_only_retained": float(keep_eff),
                    "remove_only_destroyed": float(rem_eff),
                    "top_k_names": [components[i].name for i in idxs],
                }
                print(f"  {name:14s}: keep_retained={keep_eff:+.3f} | remove_destroyed={rem_eff:+.3f}")
            faithfulness[task] = task_f

            # Build directed edge graph for IOI among top-8 discovered components
            if task == "ioi":
                print("\n=== Edge Graph: gpt2-small / ioi (top-8 components) ===")
                top8_idx = top_ctrl[:8]
                top8 = [components[i] for i in top8_idx]
                top8_sorted = sorted(top8, key=lambda c: (c.layer, c.idx))
                nodes = [
                    {"name": c.name, "layer": c.layer, "is_mlp": c.is_mlp, "mean_effect": float(ep.population_gt[c.idx])}
                    for c in top8_sorted
                ]

                # Compute clean metric gradient wrt each top-8 component's activation
                grads: dict[str, torch.Tensor] = {}
                bwd_hooks = []
                for c in top8_sorted:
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

                denom = mc - mx
                edges = []
                for src in top8_sorted:
                    # Intervene ONLY at src (insert corrupted activation) and capture dst activations
                    dst_list = [d for d in top8_sorted if d.layer > src.layer]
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

                graph_data = {"model": "gpt2-small", "task": "ioi", "nodes": nodes, "edges": edges}
                (out_dir / "ioi_circuit_graph.json").write_text(json.dumps(graph_data, indent=2), encoding="utf-8")
                _plot_graph(nodes, edges, fig_dir / "ioi_circuit_graph.png")
                print(f"  Saved graph JSON ({len(nodes)} nodes, {len(edges)} edges) and PNG.")

            del c_cache, x_cache

        (out_dir / "faithfulness.json").write_text(json.dumps(faithfulness, indent=2), encoding="utf-8")
        print(f"\n[Phase 3] Saved {out_dir / 'faithfulness.json'}")
    finally:
        unload_model(model)


if __name__ == "__main__":
    main()
