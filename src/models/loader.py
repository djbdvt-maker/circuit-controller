"""Model loading, component enumeration, and memory cleanup utilities."""

from __future__ import annotations

import gc
from dataclasses import dataclass

import torch
from transformer_lens import HookedTransformer


@dataclass(frozen=True)
class ComponentSpec:
    """Metadata for a single patchable component (attention head or MLP block)."""

    idx: int
    name: str
    layer: int
    head: int | None
    hook_name: str
    is_mlp: bool
    layer_depth: float


def load_model(
    model_name: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> HookedTransformer:
    """Load a HookedTransformer in eval mode without `use_attn_result=True`.

    Never enable `use_attn_result=True` as it caches per-head result tensors
    that exceed 4 GB VRAM on local hardware.
    """
    model = HookedTransformer.from_pretrained(
        model_name,
        device=str(device),
        dtype=dtype,
    )
    model.eval()
    model.set_use_attn_result(False)
    model.set_use_split_qkv_input(False)
    return model


def unload_model(model: HookedTransformer | None) -> None:
    """Explicitly release a model from RAM/VRAM."""
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def enumerate_components(model: HookedTransformer) -> list[ComponentSpec]:
    """Enumerate all probeable components: attention heads (hook_z) and MLPs (hook_mlp_out).

    Embeddings are intentionally excluded from probe candidates.
    """
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    denom = float(max(n_layers - 1, 1))

    components: list[ComponentSpec] = []
    idx = 0
    for layer in range(n_layers):
        depth = layer / denom
        for head in range(n_heads):
            components.append(
                ComponentSpec(
                    idx=idx,
                    name=f"L{layer}H{head}",
                    layer=layer,
                    head=head,
                    hook_name=f"blocks.{layer}.attn.hook_z",
                    is_mlp=False,
                    layer_depth=depth,
                )
            )
            idx += 1
        components.append(
            ComponentSpec(
                idx=idx,
                name=f"L{layer}_MLP",
                layer=layer,
                head=None,
                hook_name=f"blocks.{layer}.hook_mlp_out",
                is_mlp=True,
                layer_depth=depth,
            )
        )
        idx += 1
    return components


def get_embedding_hook_names(model: HookedTransformer) -> list[str]:
    """Return embedding hook names included in the full-patch verification test.

    `hook_embed` always, and `hook_pos_embed` only when
    `model.cfg.positional_embedding_type == "standard"`.
    """
    hooks = ["hook_embed"]
    if getattr(model.cfg, "positional_embedding_type", None) == "standard":
        hooks.append("hook_pos_embed")
    return hooks


def exhaustive_layer_steps(model: HookedTransformer) -> int:
    """Exhaustive probe cost in layer-steps: sum over components of (n_layers - L).

    Equals (n_heads + 1) * n_layers * (n_layers + 1) / 2 for 0-indexed layers L.
    """
    n_layers = int(model.cfg.n_layers)
    n_heads = int(model.cfg.n_heads)
    return (n_heads + 1) * n_layers * (n_layers + 1) // 2
