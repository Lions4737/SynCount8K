from __future__ import annotations

import argparse
import csv
import os
import random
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
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_images_per_class", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "outputs", "benchmark_sdxl_speed_lora"
        ),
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


def timed_generate(pipe, prompt: str, steps: int, device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    image = pipe([prompt], num_inference_steps=steps).images[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    return image, elapsed


def main() -> None:
    args = parse_arguments()
    if not args.lora_dir:
        raise ValueError("Pass --lora_dir or set SDXL_LORA_DIR to the adapter used in the experiment.")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    global torch, StableDiffusionXLPipeline
    import torch
    from diffusers import StableDiffusionXLPipeline
    os.makedirs(args.output_dir, exist_ok=True)

    object_classes = [
        "cars",
        "airplanes",
        "birds",
        "cats",
        "dogs",
        "horses",
        "sheep",
        "cows",
        "elephants",
        "bears",
        "backpacks",
        "ties",
        "sports balls",
        "baseball gloves",
        "cups",
        "bowls",
        "apples",
        "donuts",
        "cell phones",
        "clocks",
    ]
    scene_variants = ["", " on the grass", " on the road", " on the ground"]
    number_tokens = ["two", "three", "four", "five", "six", "seven", "eight", "nine"]

    if args.seed >= 0:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = init_pipe(args.snapshot, device, offline=args.offline, revision=args.revision or None)
    pipe.load_lora_weights(args.lora_dir, weight_name=args.lora_weight, local_files_only=args.offline)

    if args.batch_size != 1:
        raise ValueError("Per-image timing requires --batch_size 1 to match countgen.")

    rows = []
    warmup_prompt = "a photo of two cats on the grass"
    for _ in range(args.warmup):
        timed_generate(pipe, warmup_prompt, args.steps, device)

    for token in number_tokens:
        for obj in object_classes:
            out_dir = os.path.join(args.output_dir, token, f"{token}_{obj}")
            os.makedirs(out_dir, exist_ok=True)

            prompts = []
            for _ in range(args.num_images_per_class):
                scene = random.choice(scene_variants[1:]) if random.random() < 0.5 else ""
                prompts.append(f"a photo of {token} {obj}{scene}")

            for idx, prompt in enumerate(prompts):
                image, elapsed = timed_generate(pipe, prompt, args.steps, device)
                image_path = os.path.join(out_dir, f"{idx:03d}.png")
                image.save(image_path)
                rows.append(
                    {
                        "mode": "lora",
                        "image_path": image_path,
                        "prompt": prompt,
                        "seed": "",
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
