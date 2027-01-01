#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from typing import List, Tuple


# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[2]))
from _research_paths import research_path, offline_enabled, configure_entrypoint, compbench_root
configure_entrypoint(__file__, [])

import torch
from diffusers import StableDiffusionXLPipeline
from tqdm import tqdm


def repo_root() -> Path:
    return compbench_root()


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Generate T2I-CompBench images with SDXL + LoRA."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=research_path('.cache/hf/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b'),
        help="Local SDXL snapshot path or HF model id.",
    )
    parser.add_argument(
        "--lora-dir",
        type=str,
        default=research_path('lora/outputs/lora_sdxl_synthesis_gpt-image-1.5_8000_fixedlr'),
        help="Directory containing LoRA weights.",
    )
    parser.add_argument(
        "--lora-weight-name",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA weight filename in --lora-dir.",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRA attention scale. Applied during inference call.",
    )
    parser.add_argument(
        "--prompt-file",
        type=str,
        default=str(root / "examples" / "dataset" / "numeracy_val.txt"),
        help="Path to prompt txt file (one prompt per line).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(root / "examples"),
        help="Output root directory.",
    )
    parser.add_argument(
        "--samples-subdir",
        type=str,
        default="samples",
        help="Subdirectory under outdir where PNG files are saved.",
    )
    parser.add_argument("--images-per-prompt", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-inference-steps", type=int, default=40)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "bf16", "fp32"],
        default="fp16",
    )
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--allow-online",
        action="store_true",
        help="If set, allows downloading from Hub. Default is offline-only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, regenerate images even if file already exists.",
    )
    return parser.parse_args()


def sanitize_prompt_for_filename(prompt: str) -> str:
    prompt = " ".join(prompt.strip().split())
    prompt = prompt.replace("/", "-").replace("\\", "-")
    return prompt


def read_prompts(prompt_file: Path) -> List[str]:
    with prompt_file.open("r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {prompt_file}")
    return prompts


def torch_dtype_from_precision(precision: str) -> torch.dtype:
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def build_tasks(
    prompts: List[str],
    images_per_prompt: int,
    start_id: int,
    sample_dir: Path,
    overwrite: bool,
) -> List[Tuple[str, int, Path]]:
    tasks: List[Tuple[str, int, Path]] = []
    qid = start_id
    for prompt in prompts:
        prompt_token = sanitize_prompt_for_filename(prompt)
        for _ in range(images_per_prompt):
            out_path = sample_dir / f"{prompt_token}_{qid:06d}.png"
            if overwrite or not out_path.exists():
                tasks.append((prompt, qid, out_path))
            qid += 1
    return tasks


def main() -> None:
    args = parse_args()

    if not args.allow_online:
        if offline_enabled():
            os.environ['HF_HUB_OFFLINE'] = "1"
        if offline_enabled():
            os.environ['TRANSFORMERS_OFFLINE'] = "1"
    prompt_file = Path(args.prompt_file)
    lora_dir = Path(args.lora_dir)
    outdir = Path(args.outdir)
    sample_dir = outdir / args.samples_subdir
    sample_dir.mkdir(parents=True, exist_ok=True)

    if not (lora_dir / args.lora_weight_name).exists():
        raise FileNotFoundError(f"Missing LoRA weight: {lora_dir / args.lora_weight_name}")

    prompts = read_prompts(prompt_file)
    total_expected = len(prompts) * args.images_per_prompt
    tasks = build_tasks(
        prompts=prompts,
        images_per_prompt=args.images_per_prompt,
        start_id=args.start_id,
        sample_dir=sample_dir,
        overwrite=args.overwrite,
    )
    print(
        f"prompts={len(prompts)} images_per_prompt={args.images_per_prompt} "
        f"expected={total_expected} pending={len(tasks)}"
    )
    if not tasks:
        print("No pending images. Use --overwrite to regenerate.")
        return

    dtype = torch_dtype_from_precision(args.precision)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        use_safetensors=True,
        local_files_only=not args.allow_online,
    )
    pipe.load_lora_weights(str(lora_dir), weight_name=args.lora_weight_name)
    pipe = pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    with torch.no_grad():
        for i in tqdm(range(0, len(tasks), args.batch_size), desc="Generating"):
            batch = tasks[i : i + args.batch_size]
            batch_prompts = [x[0] for x in batch]
            batch_generators = [
                torch.Generator(device=args.device).manual_seed(args.seed + x[1])
                for x in batch
            ]
            images = pipe(
                prompt=batch_prompts,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                generator=batch_generators,
                cross_attention_kwargs={"scale": args.lora_scale},
            ).images
            for image, (_, qid, out_path) in zip(images, batch):
                image.save(out_path)
                print(f"saved qid={qid} -> {out_path}")


if __name__ == "__main__":
    main()
