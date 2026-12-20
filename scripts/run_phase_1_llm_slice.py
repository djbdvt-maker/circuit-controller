"""Phase 1 optional baseline item 8: shrunk zero-shot 3B LLM controller on Colab T4.

Runs on 3 representative validation tasks x 3 seeds (denoise, B=20%) using
Qwen/Qwen2.5-3B-Instruct (ungated, fp16). Uses a robust fallback parser that
never crashes on invalid/duplicate indices and reports the exact fallback rate.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_repo_root
from src.env import OfflineProbingEnv, ProbingDataset
from src.eval.metrics import evaluate_at_budget, mean_ci95
from src.baselines.baselines import BaselineResult


_INT_RE = re.compile(r"\d+")


def _build_prompt(
    episode,
    probed: np.ndarray,
    measured: np.ndarray,
    step: int,
    budget: int,
    top_n: int = 20,
) -> str:
    """Compact prompt listing top-N unprobed candidates by |atp_mean| and recent probes."""
    fnames = episode.feature_names
    atp_idx = fnames.index("atp_mean")
    diff_idx = fnames.index("act_diff_norm_z")
    dla_idx = fnames.index("dla_z")
    atp = episode.features[:, atp_idx]

    unprobed = np.where(~probed)[0]
    cand_order = unprobed[np.argsort(-np.abs(atp[unprobed]))[:top_n]]

    lines = [
        f"You are selecting the next transformer component to activation-patch (step {step}/{budget}).",
        "Goal: find the top-10 components with the largest |measured_effect|.",
        "Available unprobed candidates (id | name | atp | diff_z | dla_z | cost_ls):",
    ]
    for i in cand_order:
        lines.append(
            f"  {int(i)} | {episode.component_names[i]} | {atp[i]:+.3f} | "
            f"{episode.features[i, diff_idx]:+.2f} | {episode.features[i, dla_idx]:+.2f} | "
            f"{int(episode.layer_step_costs[i])}"
        )

    probed_idx = np.where(probed)[0]
    if len(probed_idx) > 0:
        recent = probed_idx[np.argsort(-np.abs(measured[probed_idx]))[:8]]
        lines.append("Top probed so far (id | name | measured_effect):")
        for i in recent:
            lines.append(f"  {int(i)} | {episode.component_names[i]} | {measured[i]:+.3f}")

    lines.append("Reply with ONLY the integer component id of the best next component to probe.")
    return "\n".join(lines)


def _parse_action(text: str, probed: np.ndarray, atp: np.ndarray) -> tuple[int, bool]:
    """Return (action_id, used_fallback)."""
    for tok in _INT_RE.findall(text.strip()):
        idx = int(tok)
        if 0 <= idx < len(probed) and not probed[idx]:
            return idx, False
    # Fallback: highest |atp| unprobed component
    unprobed = np.where(~probed)[0]
    best = int(unprobed[np.argmax(np.abs(atp[unprobed]))])
    return best, True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--target-model", type=str, default="EleutherAI/pythia-160m")
    parser.add_argument("--tasks", type=str, default="antonym_adj,bracket_parens,sentiment_movie")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--direction", type=str, default="denoise")
    parser.add_argument("--budget-frac", type=float, default=0.2)
    parser.add_argument("--out", type=str, default="reports/phase_1/llm_slice.json")
    args = parser.parse_args()

    repo_root = get_repo_root()
    dataset = ProbingDataset(repo_root / "data" / "stage_0b")
    env = OfflineProbingEnv(dataset)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print(f"[LLM Slice] Loading {args.model_id} in fp16 on CUDA...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_id)
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    llm.eval()
    print(f"[LLM Slice] Loaded in {time.perf_counter() - t0:.1f}s")

    episodes_out = []
    total_steps = 0
    total_fallbacks = 0

    for task in tasks:
        tc = dataset.entries[(args.target_model, task)]
        n_batches = tc.effects[args.direction].shape[0]
        for seed in seeds:
            rng = np.random.default_rng(seed * 1009 + hash((args.target_model, task, args.direction)) % 10000)
            batch_idx = int(rng.integers(0, n_batches))
            obs = env.reset(args.target_model, task, args.direction, seed=seed, batch_idx=batch_idx)
            ep = env.episode
            assert ep is not None
            n = ep.n_components
            budget = max(1, int(round(args.budget_frac * n)))
            atp = ep.features[:, ep.feature_names.index("atp_mean")]

            order: list[int] = []
            fallbacks = 0
            t_ep = time.perf_counter()

            for step in range(1, budget + 1):
                prompt = _build_prompt(ep, env.probed, env.measured, step, budget)
                msgs = [{"role": "user", "content": prompt}]
                text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = tok(text_in, return_tensors="pt").to(llm.device)
                with torch.no_grad():
                    gen = llm.generate(
                        **inputs,
                        max_new_tokens=8,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                reply = tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                action, fb = _parse_action(reply, env.probed, atp)
                if fb:
                    fallbacks += 1
                env.step(action)
                order.append(action)

            llm_sec = time.perf_counter() - t_ep
            total_steps += budget
            total_fallbacks += fallbacks

            # Pad remaining order with AtP fallback so evaluate_at_budget works
            remaining = [i for i in np.argsort(-np.abs(atp)).tolist() if i not in set(order)]
            full_order = order + remaining
            ls_arr = ep.layer_step_costs[np.array(full_order, dtype=np.int32)]
            overhead_sec = float(ep.timing["atp_sec"]) + llm_sec
            ls_per_sec = float(ep.timing["ls_per_sec"])
            res = BaselineResult(
                method="llm_zero_shot",
                probe_order=full_order,
                final_scores=np.abs(atp).astype(np.float32),
                cum_probes=np.arange(1, n + 1, dtype=np.int32),
                cum_layer_steps=(np.cumsum(ls_arr) + overhead_sec * ls_per_sec).astype(np.float32),
                cum_wall_sec=(np.arange(1, n + 1, dtype=np.float32) * float(ep.timing["sec_per_probe"]) + overhead_sec).astype(np.float32),
                overhead_layer_steps=overhead_sec * ls_per_sec,
                overhead_sec=overhead_sec,
            )
            ev10 = evaluate_at_budget(res, ep, args.budget_frac, k=10)
            episodes_out.append({
                "task": task,
                "seed": seed,
                "batch_idx": batch_idx,
                "budget": budget,
                "fallbacks": fallbacks,
                "fallback_rate": float(fallbacks) / float(budget),
                "llm_wall_sec": float(llm_sec),
                "recall10_comb": ev10["recall_combined"],
                "recall10_probed": ev10["recall_probed"],
                "spearman_abs": ev10["spearman_abs"],
            })
            print(
                f"  task={task:16s} seed={seed} R@10(comb)={ev10['recall_combined']:.3f} "
                f"R@10(probed)={ev10['recall_probed']:.3f} fb={fallbacks}/{budget} time={llm_sec:.1f}s"
            )

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_id": args.model_id,
        "target_model": args.target_model,
        "direction": args.direction,
        "budget_frac": args.budget_frac,
        "tasks": tasks,
        "seeds": seeds,
        "total_steps": total_steps,
        "total_fallbacks": total_fallbacks,
        "fallback_rate": float(total_fallbacks) / float(max(total_steps, 1)),
        "recall10_comb": list(mean_ci95([e["recall10_comb"] for e in episodes_out])),
        "recall10_probed": list(mean_ci95([e["recall10_probed"] for e in episodes_out])),
        "spearman_abs": list(mean_ci95([e["spearman_abs"] for e in episodes_out])),
        "llm_wall_sec_mean": float(np.mean([e["llm_wall_sec"] for e in episodes_out])),
        "episodes": episodes_out,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[LLM Slice] Saved {out_path} | fallback_rate={summary['fallback_rate']:.3f}")


if __name__ == "__main__":
    main()
