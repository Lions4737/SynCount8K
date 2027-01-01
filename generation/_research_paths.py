"""Path and offline adapters for the recovered research generation entry points.

This module does not construct prompts, choose seeds, or implement sampling.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import sys

GENERATION_ROOT = Path(__file__).resolve().parent
REPO_ROOT = GENERATION_ROOT.parent


def offline_enabled() -> bool:
    return any(os.environ.get(key, "").strip().lower() in {"1", "true", "yes", "on"}
               for key in ("SYNCOUNT8K_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def compbench_root() -> Path:
    value = os.environ.get("T2I_COMPBENCH_ROOT") or os.environ.get("COMPBENCH_ROOT")
    return Path(value).expanduser().resolve() if value else REPO_ROOT / "third_party" / "T2I-CompBench"


def research_path(relative: str) -> str:
    """Relocate a path from the original workspace without changing its suffix."""
    if relative.startswith(".cache/hf/hub/"):
        override = os.environ.get("SYNCOUNT8K_MODEL_SOURCE")
        if override:
            return override
        hub = os.environ.get("HF_HUB_CACHE")
        if not hub:
            hf_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
            hub = str(hf_home / "hub")
        cache_relative = relative.removeprefix(".cache/hf/hub/")
        cached_source = Path(hub).expanduser() / cache_relative
        if cached_source.is_dir():
            return str(cached_source)
        # Let the pipeline use the Hub on a fresh machine. This helper performs
        # no downloads; existing caches and explicit source overrides still win.
        repository = Path(cache_relative).parts[0]
        if repository.startswith("models--"):
            return repository.removeprefix("models--").replace("--", "/", 1)
        return str(cached_source)
    if relative.startswith("lora/generated_img_countgen_style_prompts"):
        root = Path(os.environ.get("SYNCOUNT8K_PROMPT_DIR", str(GENERATION_ROOT / "prompts")))
        return str(root / Path(relative).name)
    if relative.startswith("lora/outputs/"):
        root = Path(os.environ.get("SYNCOUNT8K_OUTPUTS_DIR", str(REPO_ROOT / "outputs")))
        return str(root / relative.removeprefix("lora/outputs/"))
    if relative.startswith("geneval/prompts/"):
        root = Path(os.environ.get("GENEVAL_ROOT", str(REPO_ROOT / "evaluation" / "geneval")))
        return str(root / relative.removeprefix("geneval/"))
    if relative.startswith("geneval/outputs/"):
        return str(REPO_ROOT / "outputs" / relative)
    if relative.startswith("T2I-CompBench/"):
        return str(compbench_root() / relative.removeprefix("T2I-CompBench/"))
    if relative.startswith("generated_img_"):
        return str(REPO_ROOT / "outputs" / relative)
    if relative.startswith("dataset") or relative.startswith("gpt-image"):
        return str(REPO_ROOT / "data" / relative)
    raise ValueError(f"No portable mapping defined for research path: {relative}")


def configure_entrypoint(script: str, environment_options: list[str]) -> None:
    # The native FLUX base generator must keep its own implementation. Do not
    # replace it with the Diffusers LoRA pipeline just to unify interfaces.
    vendor = str(GENERATION_ROOT / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    if offline_enabled():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if "--help" not in sys.argv and "-h" not in sys.argv:
        return
    source = Path(script)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    flags = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            names = [arg.value for arg in node.args if isinstance(arg, ast.Constant)
                     and isinstance(arg.value, str) and arg.value.startswith("-")]
            if names:
                flags.append(" / ".join(names))
    print(f"Recovered research entry point: {source.name}")
    print("Run from the repository root in the matching model environment.")
    print("Sampling, prompt selection, seed rules, batching, and timing are retained from the source file.")
    if flags:
        print("Original command-line options (see source for defaults):")
        for flag in flags:
            print("  " + flag)
    if environment_options:
        print("Original environment options:")
        for key in environment_options:
            print("  " + key)
    print("Portable path controls: SYNCOUNT8K_MODEL_SOURCE, HF_HUB_CACHE, HF_HOME,")
    print("  SYNCOUNT8K_OUTPUTS_DIR, SYNCOUNT8K_PROMPT_DIR, GENEVAL_ROOT, T2I_COMPBENCH_ROOT.")
    print("Set SYNCOUNT8K_OFFLINE=1 for cache-only operation. Legacy --allow-online options are preserved.")
    print("Help does not import ML packages, load weights, create outputs, or download files.")
    raise SystemExit(0)
