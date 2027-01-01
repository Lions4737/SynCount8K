import csv
import os
import random
import time
from pathlib import Path


# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[0]))
from _research_paths import research_path, offline_enabled, configure_entrypoint
configure_entrypoint(__file__, ['FLUX2_BASE_MODEL_SNAPSHOT', 'FLUX2_GUIDANCE_SCALE', 'FLUX2_HEIGHT', 'FLUX2_KLEIN_LORA_DIR', 'FLUX2_KLEIN_LORA_SCALE', 'FLUX2_KLEIN_LORA_WEIGHT_NAME', 'FLUX2_KLEIN_OUTPUT_ROOT', 'FLUX2_MAX_PROMPTS', 'FLUX2_SEED', 'FLUX2_START_INDEX', 'FLUX2_STEPS', 'FLUX2_TIMING_CSV', 'FLUX2_WIDTH'])

import torch
from diffusers import Flux2KleinPipeline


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

SCENE_VARIANTS = ["", " on the grass", " on the road", " on the ground"]
NUMBER_TOKENS = ["two", "three", "four", "five", "six", "seven", "eight", "nine"]

TIMING_FIELDS = [
    "record_index",
    "image_relpath",
    "prompt",
    "seed",
    "steps",
    "guidance",
    "lora_scale",
    "width",
    "height",
    "generate_seconds",
    "save_seconds",
    "elapsed_seconds",
    "output_path",
]


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_list(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


def append_timing_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def build_jobs(
    object_classes: list[str],
    number_tokens: list[str],
    seed: str | None,
) -> list[tuple[int, str, str, int]]:
    rng = random.Random(int(seed)) if seed is not None else random.Random()
    jobs = []
    image_index = 0
    for token in number_tokens:
        for obj in object_classes:
            scene = rng.choice(SCENE_VARIANTS[1:]) if rng.random() < 0.5 else ""
            prompt = f"a photo of {token} {obj}{scene}"
            image_seed = int(seed) + image_index if seed is not None else rng.randrange(2**31)
            image_relpath = f"{token}/{token}_{obj}/000.png"
            jobs.append((image_index, prompt, image_relpath, image_seed))
            image_index += 1
    return jobs


def main() -> None:
    if offline_enabled():
        os.environ['HF_HUB_OFFLINE'] = "1"
    if offline_enabled():
        os.environ['TRANSFORMERS_OFFLINE'] = "1"
    base_model = os.environ.get(
        "FLUX2_BASE_MODEL_SNAPSHOT",
        "black-forest-labs/FLUX.2-klein-base-9B",
    )
    output_root = Path(
        os.environ.get(
            "FLUX2_KLEIN_OUTPUT_ROOT",
            research_path('generated_img_FLUX2_klein_9b_lora_seen_vanilla_style'),
        )
    )
    timing_csv = Path(os.environ.get("FLUX2_TIMING_CSV", str(output_root / "timings.csv")))
    lora_dir = Path(
        os.environ.get(
            "FLUX2_KLEIN_LORA_DIR",
            research_path('lora/outputs/lora_flux2_klein_base_9b_t2i_gpt-image-1.5_8000'),
        )
    )
    lora_weight_name = os.environ.get("FLUX2_KLEIN_LORA_WEIGHT_NAME", "pytorch_lora_weights.safetensors")
    lora_scale = float(os.environ.get("FLUX2_KLEIN_LORA_SCALE", "1.0"))
    output_root.mkdir(parents=True, exist_ok=True)

    object_classes = env_list("FLUX2_OBJECT_CLASSES", OBJECT_CLASSES)
    number_tokens = env_list("FLUX2_NUMBER_TOKENS", NUMBER_TOKENS)
    width = int(os.environ.get("FLUX2_WIDTH", "1024"))
    height = int(os.environ.get("FLUX2_HEIGHT", "1024"))
    seed = os.environ.get("FLUX2_SEED") or "42"
    resume_skip_existing = env_bool("FLUX2_RESUME_SKIP_EXISTING", True)
    start_index = int(os.environ.get("FLUX2_START_INDEX", "0"))
    max_prompts = os.environ.get("FLUX2_MAX_PROMPTS")
    max_prompts = int(max_prompts) if max_prompts else None
    num_steps = int(os.environ.get("FLUX2_STEPS", "50"))
    guidance = float(os.environ.get("FLUX2_GUIDANCE_SCALE", "4.0"))

    lora_weight = lora_dir / lora_weight_name
    if not lora_weight.is_file():
        raise FileNotFoundError(f"Missing LoRA weight: {lora_weight}")

    records = build_jobs(object_classes, number_tokens, seed)
    selected_records = records[start_index:]
    if max_prompts is not None:
        selected_records = selected_records[:max_prompts]

    print(f"[INFO] base_model={base_model}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] timing_csv={timing_csv}")
    print(f"[INFO] lora_dir={lora_dir}")
    print(f"[INFO] lora_weight_name={lora_weight_name}")
    print(f"[INFO] lora_scale={lora_scale}")
    print(f"[INFO] records={len(records)} selected={len(selected_records)} start_index={start_index}")
    print(f"[INFO] steps={num_steps} guidance={guidance} size={width}x{height}")

    pipe = Flux2KleinPipeline.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(str(lora_dir), weight_name=lora_weight_name, adapter_name="trained_lora")
    pipe.set_adapters(["trained_lora"], adapter_weights=[lora_scale])
    pipe.enable_model_cpu_offload()

    for record_index, prompt, image_relpath, image_seed in selected_records:
        image_path = output_root / image_relpath
        image_path.parent.mkdir(parents=True, exist_ok=True)

        if resume_skip_existing and image_path.exists():
            print(f"[INFO] skip existing idx={record_index} path={image_path}", flush=True)
            continue

        print(f"[INFO] idx={record_index} prompt={prompt!r} seed={image_seed}", flush=True)
        generator = torch.Generator(device="cpu").manual_seed(image_seed)

        total_start = time.perf_counter()
        generate_start = time.perf_counter()
        image = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_steps,
            guidance_scale=guidance,
            generator=generator,
        ).images[0]
        generate_elapsed = time.perf_counter() - generate_start

        save_start = time.perf_counter()
        image.save(image_path)
        save_elapsed = time.perf_counter() - save_start
        elapsed = time.perf_counter() - total_start

        append_timing_row(
            timing_csv,
            {
                "record_index": record_index,
                "image_relpath": image_relpath,
                "prompt": prompt,
                "seed": image_seed,
                "steps": num_steps,
                "guidance": guidance,
                "lora_scale": lora_scale,
                "width": width,
                "height": height,
                "generate_seconds": f"{generate_elapsed:.6f}",
                "save_seconds": f"{save_elapsed:.6f}",
                "elapsed_seconds": f"{elapsed:.6f}",
                "output_path": str(image_path),
            },
        )
        print(f"Saved: {prompt} -> {image_path} elapsed={elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
