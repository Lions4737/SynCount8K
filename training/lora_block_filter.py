from __future__ import annotations

from fnmatch import fnmatch
from typing import Iterable, List, Optional, Tuple

import torch
from peft.tuners.lora.layer import LoraLayer

# Blocks grouped by their spatial scale / role in SDXL U-Net
COMPOSITION_PREFIXES: List[str] = [
    "down_blocks.2",  # 32x32
    "down_blocks.3",  # 16x16
    "mid_block",  # 8x8 bottleneck
    "up_blocks.0",  # 16x16
    "up_blocks.1",  # 32x32
]

STYLE_PREFIXES: List[str] = [
    "down_blocks.0",  # 64x64
    "down_blocks.1",  # ~64/32
    "up_blocks.2",  # ~64x64
    "up_blocks.3",  # final 64x64
]

MID_PREFIXES: List[str] = [
    # Focus only on the bottleneck attention layers
    "mid_block.attentions",
    "mid_blocks.0.attentions",  # alt naming seen in some builds
]


def _resolve_prefixes(scope: str) -> Optional[List[str]]:
    if scope == "composition":
        return COMPOSITION_PREFIXES
    if scope == "style":
        return STYLE_PREFIXES
    if scope == "mid":
        return MID_PREFIXES
    if scope in {"all", "custom"}:
        return None
    raise ValueError(f"Unknown unet LoRA block scope: {scope}")


def mask_unet_lora_layers(
    unet,
    scope: str,
    adapter_name: str = "default",
    logger=None,
    allow_patterns: Optional[Iterable[str]] = None,
    deny_patterns: Optional[Iterable[str]] = None,
) -> Tuple[int, int]:
    """
    Freeze and zero LoRA parameters outside the selected block scope.

    Args:
        scope: Preset block scope name ('all', 'composition', 'style', or 'custom').
        allow_patterns: Optional iterable of prefix/glob patterns to mark trainable
            LoRA layers. When provided, this overrides the preset scope.
        deny_patterns: Optional iterable of prefix/glob patterns to force-freeze
            LoRA layers even if allowed by scope/allow_patterns.

    Returns:
        (kept, total) counts.
    """
    prefixes = None if allow_patterns else _resolve_prefixes(scope)

    def _normalize(patterns: Optional[Iterable[str]]) -> List[str]:
        if patterns is None:
            return []
        if isinstance(patterns, str):
            patterns = patterns.split(",")
        return [p.strip() for p in patterns if p is not None and p.strip()]

    allow = _normalize(allow_patterns)
    deny = _normalize(deny_patterns)
    total = 0
    kept = 0

    def _fetch(module_dict, name):
        # ModuleDict does not implement .get, so fall back to underlying _modules
        if hasattr(module_dict, "get"):
            return module_dict.get(name)
        if hasattr(module_dict, "_modules"):
            return module_dict._modules.get(name)
        try:
            return module_dict[name]
        except Exception:
            return None

    def _as_params(obj) -> List[torch.nn.Parameter]:
        if obj is None:
            return []
        if isinstance(obj, torch.nn.Module):
            return list(obj.parameters())
        if hasattr(obj, "parameters"):
            return list(obj.parameters())
        return [obj]

    def _matches(name: str, patterns: List[str]) -> bool:
        for pattern in patterns:
            if name.startswith(pattern) or fnmatch(name, pattern):
                return True
        return False

    def _toggle(params: Iterable[torch.nn.Parameter], trainable: bool):
        for p in params:
            p.requires_grad_(trainable)
            if not trainable:
                if p.grad is not None:
                    p.grad.zero_()
                p.data.zero_()

    for name, module in unet.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        total += 1
        if allow:
            trainable = _matches(name, allow)
        else:
            trainable = prefixes is None or _matches(name, prefixes)
        if deny and _matches(name, deny):
            trainable = False

        lora_A = _fetch(module.lora_A, adapter_name)
        lora_B = _fetch(module.lora_B, adapter_name)
        params = _as_params(lora_A) + _as_params(lora_B)
        _toggle(params, trainable)
        if trainable:
            kept += 1

    if logger is not None:
        scope_desc = f"{scope} (custom allow list)" if allow else scope
        logger.info(
            f"UNet LoRA block scope '{scope_desc}': trainable {kept}/{total} attention projections."
            f"{f' deny={deny}' if deny else ''}"
        )
    return kept, total
