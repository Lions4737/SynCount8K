from __future__ import annotations

import argparse
import csv
import os
import time



def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot",
        type=str,
        default=os.environ.get("SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0"),
    )
    parser.add_argument(
        "--lora_dir",
        type=str,
        default=os.environ.get("SDXL_LORA_DIR", ""),
    )
    parser.add_argument(
        "--lora_weight",
        type=str,
        default="pytorch_lora_weights.safetensors",
    )
    parser.add_argument("--prompt", type=str, default="a photo of two cats on the grass")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "outputs", "benchmark_sdxl_speed"),
    )
    parser.add_argument("--offline", action="store_true", help="Load cached/local models only")
    parser.add_argument("--revision", default=os.environ.get("SDXL_MODEL_REVISION", "462165984030d82259a11f4367a4eed129e94a7b"))
    return parser.parse_args()


def init_pipe(snapshot_path: str, device: torch.device, offline: bool = False, revision: str | None = None) -> StableDiffusionXLPipeline:
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(
        snapshot_path,
        torch_dtype=torch_dtype,
        use_safetensors=True,
        local_files_only=offline,
        revision=revision,
    )
    return pipe.to(device)


def timed_generate(pipe, prompt: str, generator, steps: int, device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    image = pipe(prompt, num_inference_steps=steps, generator=generator).images[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    return image, elapsed


def run_mode(
    mode: str,
    pipe: StableDiffusionXLPipeline,
    prompt: str,
    steps: int,
    seed: int,
    repeat: int,
    warmup: int,
    device: torch.device,
):
    results = []
    for _ in range(warmup):
        generator = torch.Generator(device=device).manual_seed(seed)
        timed_generate(pipe, prompt, generator, steps, device)
    for i in range(repeat):
        generator = torch.Generator(device=device).manual_seed(seed + i)
        image, elapsed = timed_generate(pipe, prompt, generator, steps, device)
        results.append((image, elapsed))
    return results


def main() -> None:
    args = parse_arguments()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    global torch, StableDiffusionXLPipeline
    import torch
    from diffusers import StableDiffusionXLPipeline
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = init_pipe(args.snapshot, device, offline=args.offline, revision=args.revision or None)

    rows = []
    vanilla_results = run_mode(
        "vanilla",
        pipe,
        args.prompt,
        args.steps,
        args.seed,
        args.repeat,
        args.warmup,
        device,
    )
    for idx, (image, elapsed) in enumerate(vanilla_results):
        image_path = os.path.join(args.output_dir, f"vanilla_{idx:03d}.png")
        image.save(image_path)
        rows.append(
            {
                "mode": "vanilla",
                "image_path": image_path,
                "prompt": args.prompt,
                "seed": args.seed + idx,
                "steps": args.steps,
                "elapsed_seconds": elapsed,
            }
        )

    if args.lora_dir:
        pipe.load_lora_weights(args.lora_dir, weight_name=args.lora_weight, local_files_only=args.offline)
        lora_results = run_mode(
            "lora",
            pipe,
            args.prompt,
            args.steps,
            args.seed,
            args.repeat,
            args.warmup,
            device,
        )
        for idx, (image, elapsed) in enumerate(lora_results):
            image_path = os.path.join(args.output_dir, f"lora_{idx:03d}.png")
            image.save(image_path)
            rows.append(
                {
                    "mode": "lora",
                    "image_path": image_path,
                    "prompt": args.prompt,
                    "seed": args.seed + idx,
                    "steps": args.steps,
                    "elapsed_seconds": elapsed,
                }
            )

    if rows:
        csv_path = os.path.join(args.output_dir, "timings.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
