from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import sys
from pathlib import Path


def load_countgen_runtime(countgen_root: str) -> None:
    """Load the research CountGen checkout without copying its pipeline."""
    project = Path(countgen_root or Path.cwd()).resolve()
    if not (project / "pipeline" / "self_counting_sdxl_pipeline.py").is_file():
        raise ValueError("Set --countgen_root / COUNTGEN_ROOT to the configured make-it-count research checkout.")
    sys.path.insert(0, str(project))
    global torch, yaml, diffusers, randn_tensor
    global relayout, SelfCountingSDXLPipeline, generate_random_masks_factory
    import torch
    import yaml
    import diffusers
    from diffusers.utils.torch_utils import randn_tensor
    from pipeline.mask_extraction.extract_mask import relayout
    from pipeline.self_counting_sdxl_pipeline import SelfCountingSDXLPipeline
    from utils.generate_random_masks import generate_random_masks_factory


OBJECT_CLASSES = [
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

OBJECT_CLASS_TO_YOLO = {
    "cars": "car",
    "airplanes": "airplane",
    "birds": "bird",
    "cats": "cat",
    "dogs": "dog",
    "horses": "horse",
    "sheep": "sheep",
    "cows": "cow",
    "elephants": "elephant",
    "bears": "bear",
    "backpacks": "backpack",
    "ties": "tie",
    "sports balls": "sports ball",
    "baseball gloves": "baseball glove",
    "cups": "cup",
    "bowls": "bowl",
    "apples": "apple",
    "donuts": "donut",
    "cell phones": "cell phone",
    "clocks": "clock",
}

SCENE_VARIANTS = ["", " on the grass", " on the road", " on the ground"]
NUMBER_TOKENS = ["two", "three", "four", "five", "six", "seven", "eight", "nine"]
WORD_TO_NUMBER = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}


def read_yaml(file_path: str) -> dict:
    with open(file_path, "r") as yaml_file:
        return yaml.safe_load(yaml_file)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    random.seed(seed)


def init_sdxl_model(
    config: dict,
    snapshot_path: str | None,
    lora_dir: str = "",
    lora_weight_name: str = "pytorch_lora_weights.safetensors",
    lora_scale: float = 1.0,
    offline: bool = False,
    revision: str | None = None,
):
    device = torch.device(config["pipeline"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        device = torch.device("cpu")

    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32
    pretrained_kwargs = {
        "use_safetensors": True,
        "torch_dtype": torch_dtype,
        "use_onnx": False,
        "low_cpu_mem_usage": False,
    }
    if revision:
        pretrained_kwargs["revision"] = revision
    if device.type == "cuda":
        pretrained_kwargs["variant"] = "fp16"

    if snapshot_path:
        sdxl_pipe = SelfCountingSDXLPipeline.from_pretrained(
            snapshot_path,
            local_files_only=offline,
            **pretrained_kwargs,
        )
    else:
        sdxl_pipe = SelfCountingSDXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            **pretrained_kwargs,
        )

    sdxl_pipe.to(device, dtype=torch_dtype)
    sdxl_pipe.counting_config = config["counting_model"]
    if lora_dir:
        print(f"Loading LoRA weights from {lora_dir}/{lora_weight_name}")
        sdxl_pipe.load_lora_weights(lora_dir, weight_name=lora_weight_name)
        sdxl_pipe.counting_lora_scale = lora_scale
    else:
        sdxl_pipe.counting_lora_scale = None

    if config["counting_model"]["use_ddpm"]:
        print("Using DDPM as scheduler.")
        sdxl_pipe.scheduler = diffusers.DDPMScheduler.from_config(
            sdxl_pipe.scheduler.config
        )

    return sdxl_pipe, device, torch_dtype


def run_counting_pipeline_corrected_masks(
    sdxl_pipe, prompt, generator, object_masks, latents, config, object_hint=None
):
    out = sdxl_pipe(
        prompt=[prompt],
        num_inference_steps=config["counting_model"]["num_inference_steps"],
        perform_counting=True,
        desired_mask=object_masks,
        object_hint=object_hint,
        generator=generator,
        latents=latents,
        cross_attention_kwargs={"scale": sdxl_pipe.counting_lora_scale}
        if getattr(sdxl_pipe, "counting_lora_scale", None) is not None
        else None,
    ).images
    return out[0]


def build_prompt_objects(num_images_per_class: int, base_seed: int) -> list[dict]:
    prompt_objects = []
    idx = 0
    for token in NUMBER_TOKENS:
        for obj in OBJECT_CLASSES:
            for _ in range(num_images_per_class):
                scene = random.choice(SCENE_VARIANTS[1:]) if random.random() < 0.5 else ""
                prompt = f"a photo of {token} {obj}{scene}"
                prompt_objects.append(
                    {
                        "prompt": prompt,
                        "object": OBJECT_CLASS_TO_YOLO[obj],
                        "int_number": WORD_TO_NUMBER[token],
                        "seed": base_seed + idx,
                    }
                )
                idx += 1
    return prompt_objects


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="pipeline/pipeline_config.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/benchmark_countgen_steps40")
    parser.add_argument("--num_images_per_class", type=int, default=10)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prompts_json", type=str, default="")
    parser.add_argument(
        "--snapshot",
        type=str,
        default=os.environ.get("SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0"),
    )
    parser.add_argument("--lora_dir", type=str, default="")
    parser.add_argument("--lora_weight_name", type=str, default="pytorch_lora_weights.safetensors")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--countgen_root", default=os.environ.get("COUNTGEN_ROOT", ""))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--revision", default=os.environ.get("SDXL_MODEL_REVISION", "462165984030d82259a11f4367a4eed129e94a7b"))
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    load_countgen_runtime(args.countgen_root)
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

    if args.prompts_json:
        with open(args.prompts_json, "r") as f:
            prompt_objects = json.load(f)
    else:
        prompt_objects = build_prompt_objects(args.num_images_per_class, args.seed)
        with open(os.path.join(args.output_dir, "prompts.json"), "w") as f:
            json.dump(prompt_objects, f, indent=2)

    sdxl_pipe, device, torch_dtype = init_sdxl_model(
        config,
        args.snapshot,
        lora_dir=args.lora_dir,
        lora_weight_name=args.lora_weight_name,
        lora_scale=args.lora_scale,
        offline=args.offline,
        revision=args.revision or None,
    )

    results = []
    phase1_type = config["pipeline"]["phase1_type"]
    phase2_type = config["pipeline"]["phase2_type"]

    for prompt_object in prompt_objects:
        prompt = prompt_object["prompt"]
        seed = prompt_object["seed"]
        required_object_num = prompt_object["int_number"]
        obj_name = prompt_object["object"]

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
                sdxl_pipe, prompt, required_object_num, config, seed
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
                    sdxl_pipe, prompt, generator, object_masks, latents, config, object_hint=obj_name
                )
            else:
                image = sdxl_pipe(
                    prompt=[prompt],
                    num_inference_steps=config["counting_model"]["num_inference_steps"],
                    object_hint=obj_name,
                    generator=generator,
                    latents=latents,
                    cross_attention_kwargs={"scale": sdxl_pipe.counting_lora_scale}
                    if getattr(sdxl_pipe, "counting_lora_scale", None) is not None
                    else None,
                ).images[0]

        elapsed = time.perf_counter() - start_time

        filename = f"{required_object_num}__{obj_name}__seed_{seed:06d}.png"
        image_path = os.path.join(args.output_dir, filename)
        image.save(image_path)

        results.append(
            {
                "image_path": image_path,
                "prompt": prompt,
                "class_name": obj_name,
                "expected_count": required_object_num,
                "seed": seed,
                "elapsed_seconds": elapsed,
                "phase1_type": phase1_type,
                "phase2_type": phase2_type,
                "used_vanilla": used_vanilla,
            }
        )

    if results:
        with open(os.path.join(args.output_dir, "timings.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
