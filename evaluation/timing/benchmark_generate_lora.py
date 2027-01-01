from __future__ import annotations

import argparse
import csv
import json
import os
import time



def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/benchmark_lora_steps40")
    parser.add_argument("--steps", type=int, default=40)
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
        "--lora_weights",
        type=str,
        default="pytorch_lora_weights.safetensors",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--revision", default=os.environ.get("SDXL_MODEL_REVISION", "462165984030d82259a11f4367a4eed129e94a7b"))
    return parser.parse_args()


def main():
    args = parse_arguments()
    if not args.lora_dir:
        raise ValueError("Pass --lora_dir or set SDXL_LORA_DIR to the experiment adapter.")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    global torch, StableDiffusionXLPipeline
    import torch
    from diffusers import StableDiffusionXLPipeline
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.prompts_json, "r") as f:
        prompt_objects = json.load(f)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.snapshot,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=args.offline,
        revision=args.revision or None,
    ).to("cuda")

    pipe.load_lora_weights(args.lora_dir, weight_name=args.lora_weights, local_files_only=args.offline)

    results = []
    for prompt_object in prompt_objects:
        prompt = prompt_object["prompt"]
        seed = prompt_object["seed"]
        expected_count = prompt_object["int_number"]
        class_name = prompt_object["object"]

        generator = torch.Generator(device="cuda").manual_seed(seed)
        start_time = time.perf_counter()
        image = pipe(
            prompt,
            num_inference_steps=args.steps,
            generator=generator,
        ).images[0]
        elapsed = time.perf_counter() - start_time

        filename = f"{expected_count}__{class_name}__seed_{seed:06d}.png"
        image_path = os.path.join(args.output_dir, filename)
        image.save(image_path)

        results.append(
            {
                "image_path": image_path,
                "prompt": prompt,
                "class_name": class_name,
                "expected_count": expected_count,
                "seed": seed,
                "elapsed_seconds": elapsed,
            }
        )

    if results:
        with open(os.path.join(args.output_dir, "timings.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
