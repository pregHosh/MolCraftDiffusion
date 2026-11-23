"""Lightweight LoRA (Low-Rank Adaptation) utilities for parameter-efficient fine-tuning.

`LoRALinear` subclasses `nn.Linear` and keeps the original `weight`/`bias` parameter
names, so a pretrained checkpoint loads into the base weights by name (the freshly
initialized `lora_A`/`lora_B` simply appear as missing keys under `strict=False`). The
adapter is zero-initialized on `lora_B`, so an injected model is numerically identical to
the original at step 0 (safe warm start from pretrained weights).

All targeted layers in the EGNN backbone operate on invariant scalar channels (node/edge
features, attention logits), so adapting them preserves E(n) equivariance.
"""

import math
import re
from contextlib import contextmanager
from typing import Iterator, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Attention + node/edge MLP Linear layers in the EGNN GCL blocks (suffix patterns).
# coord_mlp (coordinate-update head) and the in/out embeddings are intentionally excluded.
DEFAULT_EGNN_TARGETS: List[str] = [
    "node_mlp.0",
    "node_mlp.2",
    "edge_mlp.0",
    "edge_mlp.2",
    "att_q",
    "att_k",
    "att_v",
    "att_out",
    "att_mlp.0",
]


class LoRALinear(nn.Linear):
    """`nn.Linear` with an additive low-rank adapter: y = Wx + b + (alpha/r) B A x."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()
        self._merged = False
        # Bypass switch (see `lora_disabled`). Unlike `merge`, this does NOT touch
        # `weight`: the forward simply skips the adapter, so the layer reproduces the
        # pretrained base model exactly. RL uses it to evaluate the frozen prior
        # policy without keeping a second copy of the backbone.
        self._disabled = False

        self.lora_A = nn.Parameter(self.weight.new_empty((r, in_features)))
        self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B stays zero -> adapter is identity at init.

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ) -> "LoRALinear":
        """Build a LoRALinear that reuses the weights/bias of an existing nn.Linear."""
        new = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            new.weight.copy_(linear.weight)
            if linear.bias is not None:
                new.bias.copy_(linear.bias)
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        if self._merged or self._disabled:
            return base
        lora = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base + self.scaling * lora

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the base weight for inference/deployment."""
        if not self._merged:
            self.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
            self._merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self._merged:
            self.weight.sub_(self.scaling * (self.lora_B @ self.lora_A))
            self._merged = False


@contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Temporarily bypass every `LoRALinear` adapter in `model`.

    Inside the block the model reproduces its pretrained base weights bitwise, which
    is what makes a single network serve as both the RL agent (adapters on) and the
    frozen prior (adapters off) without a second copy in memory.

    Restores the previous per-layer state on exit, including on exception.
    """
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    previous = [m._disabled for m in layers]
    try:
        for m in layers:
            m._disabled = True
        yield
    finally:
        for m, was in zip(layers, previous):
            m._disabled = was


def _matches(name: str, patterns: Sequence[str]) -> bool:
    for p in patterns:
        if name == p or name.endswith("." + p) or re.search(p, name):
            return True
    return False


def apply_lora(
    root_module: nn.Module,
    target_suffixes: Sequence[str] = DEFAULT_EGNN_TARGETS,
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    exclude: Sequence[str] = (),
) -> Tuple[int, List[str]]:
    """Replace matching nn.Linear modules with LoRALinear in-place.

    A module is adapted when its fully-qualified name matches a target pattern (exact,
    dotted-suffix, or regex) and matches no `exclude` pattern. Returns (count, names).
    """
    to_replace: List[Tuple[nn.Module, str, nn.Linear]] = []
    for name, module in root_module.named_modules():
        if not isinstance(module, nn.Linear) or isinstance(module, LoRALinear):
            continue
        if not _matches(name, target_suffixes):
            continue
        if exclude and _matches(name, exclude):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = root_module.get_submodule(parent_name) if parent_name else root_module
        to_replace.append((parent, child_name, module))

    adapted_names: List[str] = []
    for parent, child_name, module in to_replace:
        lora_mod = LoRALinear.from_linear(module, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        setattr(parent, child_name, lora_mod)
        adapted_names.append(child_name)
    return len(to_replace), [n for _, n, _ in to_replace]


def merge_lora(model: nn.Module) -> int:
    """Fold every LoRALinear adapter into its base weight (for inference/deployment).

    After merging, each adapted layer behaves as a plain Linear with
    weight = W + (alpha/r) * B @ A. Returns the number of modules merged.
    """
    n = 0
    for module in model.modules():
        if isinstance(module, LoRALinear) and not module._merged:
            module.merge()
            n += 1
    return n


def mark_only_lora_trainable(
    model: nn.Module,
    train_bias: bool = False,
    train_norm: bool = False,
    keep_trainable: Sequence[str] = (),
) -> Tuple[int, int]:
    """Freeze everything except LoRA params. Returns (trainable, total) param counts.

    `keep_trainable` is a list of name patterns to leave unfrozen (e.g. a newly added
    context-adapter projection that must still learn).
    """
    norm_types = (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)
    norm_param_ids = set()
    if train_norm:
        for module in model.modules():
            if isinstance(module, norm_types):
                norm_param_ids.update(id(p) for p in module.parameters(recurse=False))

    for name, param in model.named_parameters():
        is_lora = "lora_A" in name or "lora_B" in name
        is_bias = train_bias and name.endswith(".bias")
        is_norm = id(param) in norm_param_ids
        is_kept = bool(keep_trainable) and _matches(name, keep_trainable)
        param.requires_grad = is_lora or is_bias or is_norm or is_kept

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
