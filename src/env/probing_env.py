"""Gym-style offline probing environment backed by cached Stage 0b tensors.

Follows PROJECT_BRIEF.md Section 4 & Phase 1:
- Variable component count across models (e.g., 54 for Pythia-70M, 156 for GPT-2/Pythia-160M/GPT-Neo-125M)
- Episode draws probe results from one batch `b`; primary evaluation scores against
  population ground truth = mean effect over the OTHER batches (excluding `b`).
- Layer-step cost per probe at 0-indexed layer L is (n_layers - L).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_LAYER_RE = re.compile(r"^L(\d+)")


def parse_component_layers(component_names: list[str]) -> np.ndarray:
    """Extract 0-indexed integer layer for each component name (e.g. 'L9H9' -> 9, 'L0_MLP' -> 0)."""
    layers = []
    for name in component_names:
        m = _LAYER_RE.match(name)
        if not m:
            raise ValueError(f"Cannot parse layer from component name: {name!r}")
        layers.append(int(m.group(1)))
    return np.array(layers, dtype=np.int32)


@dataclass
class TaskCache:
    """All cached batches for one (model, task) pair."""

    model: str
    safe_model: str
    task: str
    family: str
    split: str
    n_components: int
    n_layers: int
    exhaustive_layer_steps: int
    component_names: list[str]
    component_layers: np.ndarray  # (N,) int32
    layer_step_costs: np.ndarray  # (N,) float32 = (n_layers - L)
    feature_names: list[str]
    effects: dict[str, np.ndarray]      # dir -> (B, N) float32
    features: dict[str, np.ndarray]     # dir -> (B, N, F) float32
    ig_atp_mean: dict[str, np.ndarray]  # dir -> (B, N) float32
    ig_atp_std: dict[str, np.ndarray]   # dir -> (B, N) float32
    timing: dict[str, dict[str, float]] # dir -> averaged timing dict


@dataclass
class EpisodeData:
    """Immutable ground-truth + metadata bundle for one episode."""

    model: str
    task: str
    family: str
    split: str
    direction: str
    batch_idx: int
    n_components: int
    n_layers: int
    exhaustive_layer_steps: int
    component_names: list[str]
    layer_step_costs: np.ndarray  # (N,)
    feature_names: list[str]
    features: np.ndarray          # (N, F)
    ig_atp_mean: np.ndarray       # (N,)
    ig_atp_std: np.ndarray        # (N,)
    batch_effects: np.ndarray     # (N,) — probe lookup target for batch b
    population_gt: np.ndarray     # (N,) — mean of other B-1 batches (PRIMARY)
    timing: dict[str, float]      # empirically measured sec & layer-steps


class ProbingDataset:
    """Loads all usable cached (model, task) pairs from data/stage_0b/."""

    def __init__(self, data_root: Path | str) -> None:
        self.data_root = Path(data_root)
        self.entries: dict[tuple[str, str], TaskCache] = {}
        self.models: list[str] = []
        self._load_all()

    def _load_all(self) -> None:
        if not self.data_root.exists():
            raise FileNotFoundError(f"Stage 0b data directory not found: {self.data_root}")

        for model_dir in sorted(self.data_root.iterdir()):
            if not model_dir.is_dir():
                continue
            summary_path = model_dir / "stage_0b_summary.json"
            if not summary_path.exists():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            model_name = summary["model"]
            n_layers = int(summary["n_layers"])
            exh_ls = int(summary["exhaustive_layer_steps"])
            if model_name not in self.models:
                self.models.append(model_name)

            for task_name, tinfo in summary["tasks"].items():
                if tinfo.get("status") != "USABLE":
                    continue
                task_dir = model_dir / task_name
                npz_files = sorted(task_dir.glob("batch_*.npz"))
                if len(npz_files) < 2:
                    continue

                eff: dict[str, list[np.ndarray]] = {"denoise": [], "noise": []}
                feat: dict[str, list[np.ndarray]] = {"denoise": [], "noise": []}
                ig_m: dict[str, list[np.ndarray]] = {"denoise": [], "noise": []}
                ig_s: dict[str, list[np.ndarray]] = {"denoise": [], "noise": []}
                t_acc: dict[str, dict[str, list[float]]] = {
                    d: {"exhaustive_sec": [], "sec_per_probe": [], "atp_sec": [], "ig_atp_sec": []}
                    for d in ("denoise", "noise")
                }
                comp_names: list[str] = []
                feat_names: list[str] = []
                meta_split = tinfo.get("split", "train")
                meta_family = tinfo.get("family", task_name)

                for npz_path in npz_files:
                    meta_path = npz_path.with_suffix(".json")
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    data = np.load(npz_path)
                    if not comp_names:
                        comp_names = list(meta["component_names"])
                        feat_names = list(meta["feature_names"])
                    for d in ("denoise", "noise"):
                        eff[d].append(data[f"effects_{d}"].astype(np.float32))
                        feat[d].append(data[f"features_{d}"].astype(np.float32))
                        ig_m[d].append(data[f"ig_atp_mean_{d}"].astype(np.float32))
                        ig_s[d].append(data[f"ig_atp_std_{d}"].astype(np.float32))
                        td = meta["timing"][d]
                        for k in ("exhaustive_sec", "sec_per_probe", "atp_sec", "ig_atp_sec"):
                            t_acc[d][k].append(float(td[k]))

                layers = parse_component_layers(comp_names)
                ls_costs = (n_layers - layers).astype(np.float32)
                avg_timing = {
                    d: {k: float(np.mean(v)) for k, v in t_acc[d].items()}
                    for d in ("denoise", "noise")
                }
                for d in ("denoise", "noise"):
                    avg_timing[d]["layer_steps"] = float(exh_ls)
                    avg_timing[d]["ls_per_sec"] = float(exh_ls / max(avg_timing[d]["exhaustive_sec"], 1e-9))

                self.entries[(model_name, task_name)] = TaskCache(
                    model=model_name,
                    safe_model=model_dir.name,
                    task=task_name,
                    family=meta_family,
                    split=meta_split,
                    n_components=len(comp_names),
                    n_layers=n_layers,
                    exhaustive_layer_steps=exh_ls,
                    component_names=comp_names,
                    component_layers=layers,
                    layer_step_costs=ls_costs,
                    feature_names=feat_names,
                    effects={d: np.stack(eff[d], axis=0) for d in ("denoise", "noise")},
                    features={d: np.stack(feat[d], axis=0) for d in ("denoise", "noise")},
                    ig_atp_mean={d: np.stack(ig_m[d], axis=0) for d in ("denoise", "noise")},
                    ig_atp_std={d: np.stack(ig_s[d], axis=0) for d in ("denoise", "noise")},
                    timing=avg_timing,
                )

    def get_episode(self, model: str, task: str, direction: str, batch_idx: int) -> EpisodeData:
        tc = self.entries[(model, task)]
        eff_all = tc.effects[direction]
        n_batches = eff_all.shape[0]
        if not (0 <= batch_idx < n_batches):
            raise IndexError(f"batch_idx {batch_idx} out of range [0, {n_batches})")
        mask = np.ones(n_batches, dtype=bool)
        mask[batch_idx] = False
        pop_gt = eff_all[mask].mean(axis=0).astype(np.float32)
        return EpisodeData(
            model=tc.model,
            task=tc.task,
            family=tc.family,
            split=tc.split,
            direction=direction,
            batch_idx=batch_idx,
            n_components=tc.n_components,
            n_layers=tc.n_layers,
            exhaustive_layer_steps=tc.exhaustive_layer_steps,
            component_names=tc.component_names,
            layer_step_costs=tc.layer_step_costs,
            feature_names=tc.feature_names,
            features=tc.features[direction][batch_idx].copy(),
            ig_atp_mean=tc.ig_atp_mean[direction][batch_idx].copy(),
            ig_atp_std=tc.ig_atp_std[direction][batch_idx].copy(),
            batch_effects=eff_all[batch_idx].copy(),
            population_gt=pop_gt,
            timing=dict(tc.timing[direction]),
        )

    def list_pairs(
        self,
        models: list[str] | None = None,
        task_splits: list[str] | None = None,
    ) -> list[tuple[str, str]]:
        out = []
        for (m, t), tc in sorted(self.entries.items()):
            if models is not None and m not in models:
                continue
            if task_splits is not None and tc.split not in task_splits:
                continue
            out.append((m, t))
        return out


class OfflineProbingEnv:
    """Sequential probing environment supporting variable component counts."""

    def __init__(self, dataset: ProbingDataset) -> None:
        self.dataset = dataset
        self.episode: EpisodeData | None = None
        self.probed: np.ndarray | None = None
        self.measured: np.ndarray | None = None
        self.probe_order: list[int] = []
        self.budget: int = 0
        self.layer_steps_used: float = 0.0

    def reset(
        self,
        model: str,
        task: str,
        direction: str = "denoise",
        seed: int = 0,
        batch_idx: int | None = None,
        budget: int | None = None,
    ) -> dict[str, Any]:
        tc = self.dataset.entries[(model, task)]
        rng = np.random.default_rng(seed)
        if batch_idx is None:
            batch_idx = int(rng.integers(0, tc.effects[direction].shape[0]))
        self.episode = self.dataset.get_episode(model, task, direction, batch_idx)
        n = self.episode.n_components
        self.budget = n if budget is None else min(int(budget), n)
        self.probed = np.zeros(n, dtype=bool)
        self.measured = np.zeros(n, dtype=np.float32)
        self.probe_order = []
        self.layer_steps_used = 0.0
        return self._get_obs()

    def _get_obs(self) -> dict[str, Any]:
        assert self.episode is not None and self.probed is not None and self.measured is not None
        return {
            "features": self.episode.features,
            "feature_names": self.episode.feature_names,
            "probed": self.probed.copy(),
            "measured_effects": self.measured.copy(),
            "layer_step_costs": self.episode.layer_step_costs,
            "n_components": self.episode.n_components,
            "probes_used": len(self.probe_order),
            "budget": self.budget,
            "layer_steps_used": self.layer_steps_used,
        }

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        assert self.episode is not None and self.probed is not None and self.measured is not None
        if action < 0 or action >= self.episode.n_components:
            raise IndexError(f"Action {action} out of range [0, {self.episode.n_components})")
        if self.probed[action]:
            raise ValueError(f"Component {action} already probed.")

        eff = float(self.episode.batch_effects[action])
        ls_cost = float(self.episode.layer_step_costs[action])
        self.probed[action] = True
        self.measured[action] = eff
        self.probe_order.append(int(action))
        self.layer_steps_used += ls_cost

        done = len(self.probe_order) >= self.budget
        info = {
            "action": int(action),
            "measured_effect": eff,
            "layer_step_cost": ls_cost,
            "total_layer_steps": self.layer_steps_used,
        }
        return self._get_obs(), abs(eff), done, info

    def combine_ranking(self, predicted_effects: np.ndarray) -> np.ndarray:
        """Return signed importance estimate: measured for probed, predicted for unprobed."""
        assert self.probed is not None and self.measured is not None
        out = np.asarray(predicted_effects, dtype=np.float32).copy()
        out[self.probed] = self.measured[self.probed]
        return out
