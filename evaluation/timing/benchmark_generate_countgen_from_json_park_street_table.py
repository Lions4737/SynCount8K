#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import benchmark_generate_countgen as _countgen_runtime

from benchmark_generate_countgen import (
    read_yaml,
    set_seed,
    init_sdxl_model,
    run_counting_pipeline_corrected_masks,
)


PLURAL_TO_SINGULAR = {
    "zebras": "zebra",
    "giraffes": "giraffe",
    "pigs": "pig",
    "camels": "camel",
    "chickens": "chicken",
    "bicycles": "bicycle",
    "motorcycles": "motorcycle",
    "buses": "bus",
    "trains": "train",
    "boats": "boat",
    "bananas": "banana",
    "oranges": "orange",
    "sandwiches": "sandwich",
    "pizzas": "pizza",
    "cakes": "cake",
    "chairs": "chair",
    "sofas": "sofa",
    "laptops": "laptop",
    "books": "book",
    "vases": "vase",
}

DEFAULT_PROMPTS_JSON = os.environ.get("COUNTGEN_PROMPTS_JSON", str(Path(__file__).resolve().parents[1] / "prompts" / "unseen_context.json"))
DEFAULT_OUTPUT_DIR = "outputs/countgen_style_1.6k_zeroshot_no_photo_of_park_street_table"
DEFAULT_SNAPSHOT = os.environ.get("SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run make-it-count CountGen from the existing lora JSON prompt format."
    )
    parser.add_argument("--config", type=str, default="pipeline/pipeline_config.yaml")
    parser.add_argument("--prompts_json", type=str, default=DEFAULT_PROMPTS_JSON)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--max_prompts", type=int, default=0)
    parser.add_argument("--resume_skip_existing", action="store_true")
    parser.add_argument(
        "--snapshot",
        type=str,
        default=DEFAULT_SNAPSHOT,
    )
    parser.add_argument("--lora_dir", type=str, default="")
    parser.add_argument("--lora_weight_name", type=str, default="pytorch_lora_weights.safetensors")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--countgen_root", default=os.environ.get("COUNTGEN_ROOT", ""))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--revision", default=os.environ.get("SDXL_MODEL_REVISION", "462165984030d82259a11f4367a4eed129e94a7b"))
    return parser.parse_args()


def normalize_record(record: dict, index: int, base_seed: int) -> dict:
    prompt = record["prompt"]
    image_relpath = record.get("image_relpath", "")
    int_number = int(record["int_number"])
    raw_object = record["object"]
    object_name = PLURAL_TO_SINGULAR.get(raw_object, raw_object.rstrip("s"))
    seed = int(record.get("seed", base_seed + index))

    return {
        "prompt": prompt,
        "object": object_name,
        "object_hint": raw_object,
        "int_number": int_number,
        "seed": seed,
        "image_relpath": image_relpath,
        "record_index": index,
    }


def load_prompt_objects(path: str, base_seed: int, start_index: int, max_prompts: int) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw_records = json.load(f)
    if not isinstance(raw_records, list):
        raise ValueError(f"Expected list JSON: {path}")

    selected = raw_records[start_index:]
    if max_prompts > 0:
        selected = selected[:max_prompts]

    prompt_objects = []
    for offset, record in enumerate(selected):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record at selected index {offset}: not a dict")
        for key in ("prompt", "object", "int_number"):
            if key not in record:
                raise ValueError(f"Missing key {key!r} at selected index {offset}")
        prompt_objects.append(normalize_record(record, start_index + offset, base_seed))

    return prompt_objects


def resolve_output_path(output_dir: str, prompt_object: dict) -> str:
    image_relpath = prompt_object.get("image_relpath", "")
    if image_relpath:
        return os.path.join(output_dir, image_relpath)

    filename = (
        f"{prompt_object['int_number']}__{prompt_object['object']}"
        f"__seed_{prompt_object['seed']:06d}.png"
    )
    return os.path.join(output_dir, filename)


def normalize_countgen_prompt(prompt: str) -> str:
    lowered = prompt.strip().lower()
    if lowered.startswith("a photo of ") or lowered.startswith("photo of "):
        return prompt
    return f"a photo of {prompt}"


def main() -> None:
    args = parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    _countgen_runtime.load_countgen_runtime(args.countgen_root)
    global torch, randn_tensor, relayout, generate_random_masks_factory
    torch = _countgen_runtime.torch
    randn_tensor = _countgen_runtime.randn_tensor
    relayout = _countgen_runtime.relayout
    generate_random_masks_factory = _countgen_runtime.generate_random_masks_factory
    if args.countgen_root and not Path(args.config).is_absolute():
        args.config = str(Path(args.countgen_root) / args.config)

    config = read_yaml(args.config)
    config["pipeline"]["output_path"] = args.output_dir
    config["counting_model"]["num_inference_steps"] = args.steps
    if "attention_store" in config["counting_model"]:
        save_timesteps = config["counting_model"]["attention_store"].get("save_timesteps", [])
        config["counting_model"]["attention_store"]["save_timesteps"] = [
            t for t in save_timesteps if t < args.steps
        ]

    os.makedirs(args.output_dir, exist_ok=True)
    prompt_objects = load_prompt_objects(
        path=args.prompts_json,
        base_seed=args.seed,
        start_index=args.start_index,
        max_prompts=args.max_prompts,
    )
    if not prompt_objects:
        raise RuntimeError("No prompt objects loaded from JSON.")

    sdxl_pipe, device, torch_dtype = init_sdxl_model(
        config,
        args.snapshot,
        lora_dir=args.lora_dir,
        lora_weight_name=args.lora_weight_name,
        lora_scale=args.lora_scale,
        offline=args.offline,
        revision=args.revision or None,
    )

    phase1_type = config["pipeline"]["phase1_type"]
    phase2_type = config["pipeline"]["phase2_type"]
    timings_path = os.path.join(args.output_dir, "timings.csv")
    header_written = os.path.exists(timings_path) and os.path.getsize(timings_path) > 0

    print(f"[INFO] prompts_json={args.prompts_json}")
    print(f"[INFO] output_dir={args.output_dir}")
    print(f"[INFO] loaded_prompts={len(prompt_objects)}")
    print(f"[INFO] start_index={args.start_index} max_prompts={args.max_prompts}")

    for prompt_object in prompt_objects:
        prompt = prompt_object["prompt"]
        generation_prompt = normalize_countgen_prompt(prompt)
        seed = prompt_object["seed"]
        required_object_num = prompt_object["int_number"]
        obj_name = prompt_object["object"]
        object_hint = prompt_object.get("object_hint", obj_name)
        record_index = prompt_object["record_index"]

        image_path = resolve_output_path(args.output_dir, prompt_object)
        Path(image_path).parent.mkdir(parents=True, exist_ok=True)
        if args.resume_skip_existing and os.path.exists(image_path):
            print(f"[INFO] skip existing idx={record_index} path={image_path}")
            continue

        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        shape = (1, sdxl_pipe.unet.config.in_channels, 128, 128)
        latents = randn_tensor(shape, generator=generator, device=device, dtype=torch_dtype)

        object_masks = None
        vanilla_img = None
        obj_num_match = False
        start_time = time.perf_counter()

        if phase1_type == "random_mask":
            object_masks = generate_random_masks_factory(
                shape=config["mask_creation"]["random_mask"]["shape"],
                number_clusters=required_object_num,
            )
        elif phase1_type == "dbscan_mask":
            _, _, object_masks, vanilla_img, obj_num_match = relayout(
                sdxl_pipe, generation_prompt, required_object_num, config, seed
            )
        elif phase1_type == "no_mask":
            object_masks = None

        if obj_num_match and vanilla_img is not None:
            image = vanilla_img
            used_vanilla = True
        else:
            used_vanilla = False
            if phase2_type == "ours_counting_loss":
                image = run_counting_pipeline_corrected_masks(
                    sdxl_pipe, generation_prompt, generator, object_masks, latents, config, object_hint=object_hint
                )
            else:
                image = sdxl_pipe(
                    prompt=[generation_prompt],
                    num_inference_steps=config["counting_model"]["num_inference_steps"],
                    object_hint=object_hint,
                    generator=generator,
                    latents=latents,
                    cross_attention_kwargs={"scale": sdxl_pipe.counting_lora_scale}
                    if getattr(sdxl_pipe, "counting_lora_scale", None) is not None
                    else None,
                ).images[0]

        elapsed = time.perf_counter() - start_time
        image.save(image_path)

        row = {
            "record_index": record_index,
            "image_path": image_path,
            "image_relpath": prompt_object.get("image_relpath", ""),
            "prompt": prompt,
            "generation_prompt": generation_prompt,
            "class_name": obj_name,
            "expected_count": required_object_num,
            "seed": seed,
            "elapsed_seconds": elapsed,
            "phase1_type": phase1_type,
            "phase2_type": phase2_type,
            "used_vanilla": used_vanilla,
        }

        with open(timings_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not header_written:
                writer.writeheader()
                header_written = True
            writer.writerow(row)

        print(
            f"[INFO] saved idx={record_index} count={required_object_num} "
            f"obj={obj_name} seed={seed} path={image_path} elapsed={elapsed:.3f}s"
        )


if __name__ == "__main__":
    main()
