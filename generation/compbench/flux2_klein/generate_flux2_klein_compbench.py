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
from einops import rearrange
from PIL import Image
from tqdm import tqdm

from flux2.sampling import (
    batched_prc_img,
    batched_prc_txt,
    denoise,
    denoise_cfg,
    encode_image_refs,
    get_schedule,
    scatter_ids,
)
from flux2.util import FLUX2_MODEL_INFO, load_ae, load_flow_model, load_text_encoder


TIMING_FIELDS = [
    "qid",
    "prompt",
    "seed",
    "steps",
    "guidance",
    "height",
    "width",
    "text_encode_seconds",
    "denoise_seconds",
    "decode_seconds",
    "save_seconds",
    "elapsed_seconds",
    "output_path",
]


def repo_root() -> Path:
    return compbench_root()


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Generate T2I-CompBench images with FLUX.2 klein."
    )
    parser.add_argument("--model-name", type=str, default="flux.2-klein-base-9b")
    parser.add_argument(
        "--prompt-file",
        type=str,
        default=str(root / "examples" / "dataset" / "numeracy_val.txt"),
        help="Path to prompt txt file (one prompt per line).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(root / "generation" / "outputs" / "flux2_klein_9b_base_full"),
        help="Output root directory.",
    )
    parser.add_argument(
        "--samples-subdir",
        type=str,
        default="samples",
        help="Subdirectory under outdir where PNG files are saved.",
    )
    parser.add_argument("--images-per-prompt", type=int, default=10)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-online",
        action="store_true",
        help="If set, allows Hub access. Default is offline-only.",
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
    model_name = args.model_name.lower()
    if model_name not in FLUX2_MODEL_INFO:
        raise ValueError(f"unknown model_name={model_name}")

    model_info = FLUX2_MODEL_INFO[model_name]
    defaults = model_info.get("defaults", {})
    num_steps = args.num_inference_steps
    if num_steps is None:
        num_steps = int(defaults.get("num_steps", 50))
    guidance = args.guidance_scale
    if guidance is None:
        guidance = float(defaults.get("guidance", 4.0))

    prompt_file = Path(args.prompt_file)
    outdir = Path(args.outdir)
    sample_dir = outdir / args.samples_subdir
    sample_dir.mkdir(parents=True, exist_ok=True)
    timing_csv = Path(args.timing_csv) if args.timing_csv else outdir / "timings.csv"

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
    print(f"model_name={model_name} steps={num_steps} guidance={guidance} size={args.width}x{args.height}")
    print(f"outdir={outdir}")
    print(f"timing_csv={timing_csv}")
    if not tasks:
        print("No pending images. Use --overwrite to regenerate.")
        return

    device = torch.device(args.device)
    text_encoder = load_text_encoder(model_name, device=device)
    model = load_flow_model(model_name, device="cpu" if args.cpu_offload else device)
    ae = load_ae(model_name, device=device)
    text_encoder.eval()
    model.eval()
    ae.eval()

    with torch.no_grad():
        ref_tokens, ref_ids = encode_image_refs(ae, [])

        for prompt, qid, out_path in tqdm(tasks, desc="Generating"):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image_seed = args.seed + qid
            print(f"[INFO] qid={qid} prompt={prompt!r} seed={image_seed}", flush=True)

            sync_cuda(device)
            total_start = time.perf_counter()

            text_start = time.perf_counter()
            if model_info["guidance_distilled"]:
                ctx = text_encoder([prompt]).to(torch.bfloat16)
            else:
                ctx_empty = text_encoder([""]).to(torch.bfloat16)
                ctx_prompt = text_encoder([prompt]).to(torch.bfloat16)
                ctx = torch.cat([ctx_empty, ctx_prompt], dim=0)
            ctx, ctx_ids = batched_prc_txt(ctx)
            sync_cuda(device)
            text_elapsed = time.perf_counter() - text_start

            if args.cpu_offload:
                text_encoder = text_encoder.cpu()
                torch.cuda.empty_cache()
                model = model.to(device)

            shape = (1, 128, args.height // 16, args.width // 16)
            generator = torch.Generator(device=device).manual_seed(image_seed)
            randn = torch.randn(shape, generator=generator, dtype=torch.bfloat16, device=device)
            x, x_ids = batched_prc_img(randn)
            timesteps = get_schedule(num_steps, x.shape[1])

            denoise_start = time.perf_counter()
            if model_info["guidance_distilled"]:
                x = denoise(
                    model,
                    x,
                    x_ids,
                    ctx,
                    ctx_ids,
                    timesteps=timesteps,
                    guidance=guidance,
                    img_cond_seq=ref_tokens,
                    img_cond_seq_ids=ref_ids,
                )
            else:
                x = denoise_cfg(
                    model,
                    x,
                    x_ids,
                    ctx,
                    ctx_ids,
                    timesteps=timesteps,
                    guidance=guidance,
                    img_cond_seq=ref_tokens,
                    img_cond_seq_ids=ref_ids,
                )
            sync_cuda(device)
            denoise_elapsed = time.perf_counter() - denoise_start

            decode_start = time.perf_counter()
            x = torch.cat(scatter_ids(x, x_ids)).squeeze(2)
            x = ae.decode(x).float().clamp(-1, 1)
            sync_cuda(device)
            decode_elapsed = time.perf_counter() - decode_start

            if args.cpu_offload:
                model = model.cpu()
                torch.cuda.empty_cache()
                text_encoder = text_encoder.to(device)

            save_start = time.perf_counter()
            x = rearrange(x[0], "c h w -> h w c")
            image = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
            image.save(out_path)
            save_elapsed = time.perf_counter() - save_start
            elapsed = time.perf_counter() - total_start

            append_timing_row(
                timing_csv,
                {
                    "qid": qid,
                    "prompt": prompt,
                    "seed": image_seed,
                    "steps": num_steps,
                    "guidance": guidance,
                    "height": args.height,
                    "width": args.width,
                    "text_encode_seconds": f"{text_elapsed:.6f}",
                    "denoise_seconds": f"{denoise_elapsed:.6f}",
                    "decode_seconds": f"{decode_elapsed:.6f}",
                    "save_seconds": f"{save_elapsed:.6f}",
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "output_path": str(out_path),
                },
            )
            print(f"saved qid={qid} -> {out_path} elapsed={elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
