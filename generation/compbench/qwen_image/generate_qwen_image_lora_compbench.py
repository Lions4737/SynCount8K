#!/usr/bin/env python3
import argparse
import csv
import os
import time
from pathlib import Path
from typing import List, Tuple


# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[2]))
from _research_paths import research_path, offline_enabled, configure_entrypoint, compbench_root
configure_entrypoint(__file__, [])

import torch
from diffusers import QwenImagePipeline
from tqdm import tqdm


TIMING_FIELDS = [
    "qid",
    "prompt",
    "seed",
    "steps",
    "guidance",
    "lora_scale",
    "height",
    "width",
    "load_seconds",
    "generate_seconds",
    "save_seconds",
    "elapsed_seconds",
    "output_path",
]


def repo_root() -> Path:
    return compbench_root()


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Generate T2I-CompBench images with Qwen-Image + LoRA."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="Qwen/Qwen-Image",
        help="Local Qwen-Image snapshot path or HF model id.",
    )
    parser.add_argument(
        "--lora-dir",
        type=str,
        required=True,
        help="Directory containing LoRA weights.",
    )
    parser.add_argument(
        "--lora-weight-name",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA weight filename in --lora-dir.",
    )
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument(
        "--prompt-file",
        type=str,
        default=str(root / "examples" / "dataset" / "numeracy_val.txt"),
        help="Path to prompt txt file (one prompt per line).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(root / "generation" / "outputs" / "qwen_image_lora_full"),
        help="Output root directory.",
    )
    parser.add_argument(
        "--samples-subdir",
        type=str,
        default="samples",
        help="Subdirectory under outdir where PNG files are saved.",
    )
    parser.add_argument("--images-per-prompt", type=int, default=10)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--negative-prompt", type=str, default=" ")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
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
    parser.add_argument(
        "--timing-csv",
        type=str,
        default=None,
        help="CSV path for per-image timing. Defaults to <outdir>/timings.csv.",
    )
    return parser.parse_args()


def sanitize_prompt_for_filename(prompt: str) -> str:
    prompt = " ".join(prompt.strip().split())
    return prompt.replace("/", "-").replace("\\", "-")


def read_prompts(prompt_file: Path) -> List[str]:
    with prompt_file.open("r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {prompt_file}")
    return prompts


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


def append_timing_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    args = parse_args()

    if not args.allow_online:
        if offline_enabled():
            os.environ['HF_HUB_OFFLINE'] = "1"
        if offline_enabled():
            os.environ['TRANSFORMERS_OFFLINE'] = "1"
    prompt_file = Path(args.prompt_file)
    lora_dir = Path(args.lora_dir)
    lora_weight = lora_dir / args.lora_weight_name
    outdir = Path(args.outdir)
    sample_dir = outdir / args.samples_subdir
    sample_dir.mkdir(parents=True, exist_ok=True)
    timing_csv = Path(args.timing_csv) if args.timing_csv else outdir / "timings.csv"
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"Missing LoRA directory: {lora_dir}")
    if not lora_weight.is_file():
        raise FileNotFoundError(f"Missing LoRA weight: {lora_weight}")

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
    print(
        f"model_path={args.model_path} lora_dir={lora_dir} "
        f"steps={args.num_inference_steps} guidance={args.true_cfg_scale} "
        f"lora_scale={args.lora_scale} size={args.width}x{args.height}"
    )
    print(f"outdir={outdir}")
    print(f"timing_csv={timing_csv}")
    if not tasks:
        print("No pending images. Use --overwrite to regenerate.")
        return

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    load_start = time.perf_counter()
    pipe = QwenImagePipeline.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        local_files_only=not args.allow_online,
    )
    adapter_name = "compbench_lora"
    pipe.load_lora_weights(
        str(lora_dir),
        weight_name=args.lora_weight_name,
        adapter_name=adapter_name,
    )
    pipe.set_adapters([adapter_name], adapter_weights=[args.lora_scale])
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    sync_cuda(device)
    load_elapsed = time.perf_counter() - load_start
    print(f"pipeline_load_seconds={load_elapsed:.6f}")

    with torch.inference_mode():
        for prompt, qid, out_path in tqdm(tasks, desc="Generating"):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image_seed = args.seed + qid
            generator = torch.Generator(device=args.device).manual_seed(image_seed)

            print(f"[INFO] qid={qid} prompt={prompt!r} seed={image_seed}", flush=True)
            sync_cuda(device)
            total_start = time.perf_counter()

            gen_start = time.perf_counter()
            image = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                num_inference_steps=args.num_inference_steps,
                true_cfg_scale=args.true_cfg_scale,
                generator=generator,
                max_sequence_length=args.max_sequence_length,
            ).images[0]
            sync_cuda(device)
            gen_elapsed = time.perf_counter() - gen_start

            save_start = time.perf_counter()
            image.save(out_path)
            save_elapsed = time.perf_counter() - save_start
            elapsed = time.perf_counter() - total_start

            append_timing_row(
                timing_csv,
                {
                    "qid": qid,
                    "prompt": prompt,
                    "seed": image_seed,
                    "steps": args.num_inference_steps,
                    "guidance": args.true_cfg_scale,
                    "lora_scale": args.lora_scale,
                    "height": args.height,
                    "width": args.width,
                    "load_seconds": f"{load_elapsed:.6f}",
                    "generate_seconds": f"{gen_elapsed:.6f}",
                    "save_seconds": f"{save_elapsed:.6f}",
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "output_path": str(out_path),
                },
            )


if __name__ == "__main__":
    main()
