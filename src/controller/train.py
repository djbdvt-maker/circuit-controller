"""Imitation learning, REINFORCE RL fine-tuning, and episode evaluation for CircuitController."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.baselines import BaselineResult
from src.controller.model import CircuitController, build_token_features
from src.env.probing_env import EpisodeData, OfflineProbingEnv, ProbingDataset
from src.eval.metrics import recall_at_k_combined


def _sample_budget(n_components: int, budget_frac: float) -> int:
    return max(1, min(int(round(budget_frac * n_components)), n_components))


def train_imitation(
    model: CircuitController,
    dataset: ProbingDataset,
    train_pairs: list[tuple[str, str]],
    direction: str,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    budget_frac: float = 0.25,
    aux_mse_weight: float = 0.5,
    noisy_oracle_eps: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
    log_fn: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Stage 1: Clone oracle descending |effect| probe order + auxiliary signed-effect MSE."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        order_pairs = list(train_pairs)
        rng.shuffle(order_pairs)
        ep_ce = 0.0
        ep_mse = 0.0
        n_steps = 0

        for m_name, t_name in order_pairs:
            tc = dataset.entries[(m_name, t_name)]
            b_idx = int(rng.integers(0, tc.effects[direction].shape[0]))
            ep = dataset.get_episode(m_name, t_name, direction, b_idx)

            n = ep.n_components
            budget = _sample_budget(n, budget_frac)
            # Oracle target uses training batch's true |population_gt| (available strictly in train split)
            oracle_scores = np.abs(ep.population_gt).copy()
            if noisy_oracle_eps > 0.0:
                oracle_scores += rng.normal(0.0, noisy_oracle_eps * float(np.std(oracle_scores) + 1e-6), size=n)
            oracle_order = np.argsort(-oracle_scores).tolist()

            probed = np.zeros(n, dtype=bool)
            measured = np.zeros(n, dtype=np.float32)
            target_signed = torch.tensor(ep.population_gt, dtype=torch.float32, device=device)

            opt.zero_grad()
            traj_loss = torch.tensor(0.0, device=device)
            traj_ce = 0.0
            traj_mse = 0.0

            for step in range(budget):
                rem_frac = float(budget - step) / float(budget)
                tok = build_token_features(
                    ep.features, probed, measured, ep.layer_step_costs,
                    ep.n_layers, rem_frac,
                    use_atp=model.cfg.use_atp,
                    use_history=model.cfg.use_history,
                )
                x_t = torch.from_numpy(tok).unsqueeze(0).to(device)
                # For cross-entropy masking, always use true probed mask so oracle target is never masked
                mask_t = torch.from_numpy(probed).unsqueeze(0).to(device)
                logits, pred_signed = model(x_t, probed_mask=mask_t)

                # Next unprobed oracle component
                target_a = next(a for a in oracle_order if not probed[a])
                target_t = torch.tensor([target_a], dtype=torch.long, device=device)
                ce = F.cross_entropy(logits, target_t)
                mse = F.mse_loss(pred_signed.squeeze(0), target_signed)
                traj_loss = traj_loss + (ce + aux_mse_weight * mse)
                traj_ce += float(ce.item())
                traj_mse += float(mse.item())

                probed[target_a] = True
                measured[target_a] = float(ep.batch_effects[target_a])

            (traj_loss / float(budget)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_ce += traj_ce / float(budget)
            ep_mse += traj_mse / float(budget)
            n_steps += 1

        row = {
            "stage": "imitation",
            "epoch": epoch,
            "ce_loss": ep_ce / max(n_steps, 1),
            "mse_loss": ep_mse / max(n_steps, 1),
        }
        history.append(row)
        if log_fn is not None:
            log_fn(row)

    return history


def train_rl(
    model: CircuitController,
    dataset: ProbingDataset,
    train_pairs: list[tuple[str, str]],
    direction: str,
    epochs: int = 20,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    budget_frac: float = 0.2,
    lambda_cost: float = 0.0,
    aux_mse_weight: float = 0.5,
    gamma: float = 0.99,
    seed: int = 42,
    device: str = "cpu",
    log_fn: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Stage 2: REINFORCE with running baseline using dense marginal recall@10 gain.

    Can be called after train_imitation (imitation+RL) or on a freshly initialized
    model (RL-only).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict] = []
    baseline_ret = 0.0
    baseline_init = False

    for epoch in range(1, epochs + 1):
        order_pairs = list(train_pairs)
        rng.shuffle(order_pairs)
        ep_rewards = []
        ep_recalls = []
        ep_mse = 0.0

        for m_name, t_name in order_pairs:
            tc = dataset.entries[(m_name, t_name)]
            b_idx = int(rng.integers(0, tc.effects[direction].shape[0]))
            ep = dataset.get_episode(m_name, t_name, direction, b_idx)

            n = ep.n_components
            budget = _sample_budget(n, budget_frac)
            pop_abs = np.abs(ep.population_gt)
            target_signed = torch.tensor(ep.population_gt, dtype=torch.float32, device=device)

            probed = np.zeros(n, dtype=bool)
            measured = np.zeros(n, dtype=np.float32)

            log_probs = []
            rewards = []
            mses = []
            top10_true = set(np.argsort(-pop_abs)[:10].tolist())
            scale_eff = float(np.max(pop_abs) + 1e-6)

            for step in range(budget):
                rem_frac = float(budget - step) / float(budget)
                tok = build_token_features(
                    ep.features, probed, measured, ep.layer_step_costs,
                    ep.n_layers, rem_frac,
                    use_atp=model.cfg.use_atp,
                    use_history=model.cfg.use_history,
                )
                x_t = torch.from_numpy(tok).unsqueeze(0).to(device)
                mask_t = torch.from_numpy(probed).unsqueeze(0).to(device)
                logits, pred_signed = model(x_t, probed_mask=mask_t)
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs=probs.squeeze(0))
                action_t = dist.sample()
                action = int(action_t.item())
                log_probs.append(dist.log_prob(action_t))

                probed[action] = True
                measured[action] = float(ep.batch_effects[action])

                # Dense reward: hit on true top-10 (probed recall gain) + normalized |effect|
                hit = 0.1 if action in top10_true else 0.0
                r = hit + 0.2 * (abs(float(ep.population_gt[action])) / scale_eff)
                if lambda_cost > 0.0:
                    norm_c = float(ep.layer_step_costs[action]) / float(max(ep.n_layers, 1))
                    r -= lambda_cost * norm_c

                rewards.append(r)
                mses.append(F.mse_loss(pred_signed.squeeze(0), target_signed))

            prev_rec = float(len(top10_true & set(np.where(probed)[0].tolist()))) / 10.0

            # Discounted returns
            returns = []
            G = 0.0
            for r in reversed(rewards):
                G = r + gamma * G
                returns.insert(0, G)
            ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
            ep_ret = float(ret_t[0].item())

            if not baseline_init:
                baseline_ret = ep_ret
                baseline_init = True
            else:
                baseline_ret = 0.9 * baseline_ret + 0.1 * ep_ret

            # Use cross-episode running baseline (NOT within-episode time-step mean,
            # which biases early steps positive and late steps negative for positive rewards).
            adv = ret_t - baseline_ret
            pg_loss = -(torch.stack(log_probs) * adv).mean()
            mse_loss = torch.stack(mses).mean()
            loss = pg_loss + aux_mse_weight * mse_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_rewards.append(ep_ret)
            ep_recalls.append(prev_rec)
            ep_mse += float(mse_loss.item())

        row = {
            "stage": "rl",
            "epoch": epoch,
            "mean_return": float(np.mean(ep_rewards)),
            "mean_final_recall10": float(np.mean(ep_recalls)),
            "mse_loss": ep_mse / max(len(order_pairs), 1),
        }
        history.append(row)
        if log_fn is not None:
            log_fn(row)

    return history


@torch.no_grad()
def run_controller_episode(
    model: CircuitController,
    env: OfflineProbingEnv,
    episode: EpisodeData,
    method_name: str = "controller",
    budget_frac: float = 0.2,
    seed: int = 0,
    device: str = "cpu",
    fallback_mode: str = "effect_head",
) -> BaselineResult:
    """Run trained controller greedily and return a standardized BaselineResult.

    Counts FULL overhead: AtP fwd+bwd (when use_atp=True) + controller forward passes.

    Args:
        fallback_mode: "effect_head" (uses controller's predicted |effect| for unprobed
            components) or "atp" (uses |atp_mean| fallback for unprobed components, per brief).
    """
    if fallback_mode not in ("effect_head", "atp"):
        raise ValueError(f"Unknown fallback_mode: {fallback_mode!r}")
    model.eval()
    env.reset(
        model=episode.model,
        task=episode.task,
        direction=episode.direction,
        seed=seed,
        batch_idx=episode.batch_idx,
        budget=episode.n_components,
    )
    n = episode.n_components
    budget = _sample_budget(n, budget_frac)
    probed = np.zeros(n, dtype=bool)
    measured = np.zeros(n, dtype=np.float32)

    order: list[int] = []
    last_pred_abs = np.zeros(n, dtype=np.float32)
    t0 = time.perf_counter()

    # Roll out greedily for the active budget, then continue ranking by final predicted |effect|
    # so full recall-vs-cost curves can be plotted cleanly across 0..100%.
    for step in range(budget):
        rem_frac = float(budget - step) / float(budget)
        tok = build_token_features(
            episode.features, probed, measured, episode.layer_step_costs,
            episode.n_layers, rem_frac,
            use_atp=model.cfg.use_atp,
            use_history=model.cfg.use_history,
        )
        x_t = torch.from_numpy(tok).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(probed).unsqueeze(0).to(device)
        logits, pred_signed = model(x_t, probed_mask=mask_t)
        action = int(torch.argmax(logits, dim=-1).item())
        last_pred_abs = np.abs(pred_signed.squeeze(0).cpu().numpy()).astype(np.float32)

        env.step(action)
        probed[action] = True
        measured[action] = float(episode.batch_effects[action])
        order.append(action)

    ctrl_sec = time.perf_counter() - t0

    # Choose final unprobed ranking scores: effect_head (default) or AtP fallback
    if fallback_mode == "atp":
        atp_abs = np.abs(episode.features[:, episode.feature_names.index("atp_mean")]).astype(np.float32)
        final_scores = atp_abs
    else:
        final_scores = last_pred_abs

    # Complete remaining probe order using the chosen unprobed ranking (for curve plotting)
    rem_indices = [i for i in np.argsort(-final_scores).tolist() if not probed[i]]
    full_order = order + rem_indices
    for a in rem_indices:
        env.step(a)

    # Overhead = AtP (if used) + empirical controller forward-pass wall-clock
    atp_overhead = float(episode.timing["atp_sec"]) if model.cfg.use_atp else 0.0
    overhead_sec = atp_overhead + ctrl_sec
    ls_per_sec = float(episode.timing["ls_per_sec"])
    overhead_ls = overhead_sec * ls_per_sec

    ls_arr = episode.layer_step_costs[np.array(full_order, dtype=np.int32)]
    cum_probes = np.arange(1, n + 1, dtype=np.int32)
    cum_layer_steps = (np.cumsum(ls_arr) + overhead_ls).astype(np.float32)
    cum_wall_sec = (cum_probes.astype(np.float32) * float(episode.timing["sec_per_probe"]) + overhead_sec).astype(np.float32)

    return BaselineResult(
        method=method_name,
        probe_order=full_order,
        final_scores=final_scores,
        cum_probes=cum_probes,
        cum_layer_steps=cum_layer_steps,
        cum_wall_sec=cum_wall_sec,
        overhead_layer_steps=float(overhead_ls),
        overhead_sec=float(overhead_sec),
    )
