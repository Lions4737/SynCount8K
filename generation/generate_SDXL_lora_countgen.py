import csv
import json
import os
import time
from pathlib import Path


# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[0]))
from _research_paths import research_path, offline_enabled, configure_entrypoint
configure_entrypoint(__file__, ['SDXL_BATCH_SIZE', 'SDXL_GUIDANCE_SCALE', 'SDXL_LORA_DIR', 'SDXL_LORA_SCALE', 'SDXL_LORA_WEIGHT_NAME', 'SDXL_MAX_PROMPTS', 'SDXL_OUTPUT_ROOT', 'SDXL_PROMPT_JSON', 'SDXL_SEED', 'SDXL_START_INDEX', 'SDXL_STEPS', 'SDXL_TIMING_CSV'])

import torch
from diffusers import StableDiffusionXLPipeline


if offline_enabled():


    os.environ['HF_HUB_OFFLINE'] = "1"
if offline_enabled():
    os.environ['TRANSFORMERS_OFFLINE'] = "1"
torch.cuda.empty_cache()

DEFAULT_PROMPT_JSON = research_path('lora/generated_img_countgen_style_prompts_16k_idx.json')
DEFAULT_OUTPUT_ROOT = research_path('generated_img_SDXL_lora_countgen_style_16k')
DEFAULT_LORA_DIR = research_path('lora/outputs/lora_sdxl_gpt-image-1.5_800_fixedlr_ablation')
DEFAULT_LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"
SNAP = (
    research_path('.cache/hf/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b')
)
TIMING_FIELDS = [
    "record_index",
    "image_relpath",
    "prompt",
    "seed",
    "steps",
    "guidance",
    "load_seconds",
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


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Expected list JSON: {path}")
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid record at index {i}: not a dict")
        if not rec.get("prompt") or not rec.get("image_relpath"):
            raise ValueError(f"Invalid record at index {i}: missing prompt or image_relpath")
    return records


def append_timing_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def main() -> None:
    prompt_json = Path(os.environ.get("SDXL_PROMPT_JSON", DEFAULT_PROMPT_JSON))
    output_root = Path(os.environ.get("SDXL_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    timing_csv = Path(os.environ.get("SDXL_TIMING_CSV", str(output_root / "timings.csv")))
    lora_dir = Path(os.environ.get("SDXL_LORA_DIR", DEFAULT_LORA_DIR))
    lora_weight_name = os.environ.get("SDXL_LORA_WEIGHT_NAME", DEFAULT_LORA_WEIGHT_NAME)
    batch_size = int(os.environ.get("SDXL_BATCH_SIZE", "20"))
    num_steps = int(os.environ.get("SDXL_STEPS", "40"))
    guidance = float(os.environ.get("SDXL_GUIDANCE_SCALE", "5.0"))
    lora_scale = float(os.environ.get("SDXL_LORA_SCALE", "1.0"))
    start_index = int(os.environ.get("SDXL_START_INDEX", "0"))
    max_prompts = os.environ.get("SDXL_MAX_PROMPTS")
    max_prompts = int(max_prompts) if max_prompts else None
    base_seed = int(os.environ.get("SDXL_SEED", "42"))
    resume_skip_existing = env_bool("SDXL_RESUME_SKIP_EXISTING", True)

    if not prompt_json.is_file():
        raise FileNotFoundError(f"Missing prompt json: {prompt_json}")
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"Missing lora dir: {lora_dir}")
    if not (lora_dir / lora_weight_name).is_file():
        raise FileNotFoundError(f"Missing LoRA weight: {lora_dir / lora_weight_name}")

    output_root.mkdir(parents=True, exist_ok=True)
    records = load_records(prompt_json)
    selected_records = records[start_index:]
    if max_prompts is not None:
        selected_records = selected_records[:max_prompts]

    print(f"[INFO] prompt_json={prompt_json}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] timing_csv={timing_csv}")
    print(f"[INFO] lora_dir={lora_dir}")
    print(f"[INFO] lora_weight_name={lora_weight_name}")
    print(f"[INFO] records={len(records)} selected={len(selected_records)} start_index={start_index}")
    print(
        f"[INFO] batch_size={batch_size} steps={num_steps} guidance={guidance} "
        f"lora_scale={lora_scale} seed={base_seed}"
    )

    load_start = time.perf_counter()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        SNAP,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=offline_enabled(),
    )
    pipe.load_lora_weights(str(lora_dir), weight_name=lora_weight_name)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    sync_cuda()
    load_elapsed = time.perf_counter() - load_start
    print(f"[INFO] pipeline_load_seconds={load_elapsed:.6f}")

    jobs: list[tuple[int, str, str, Path]] = []
    for offset, rec in enumerate(selected_records):
        record_index = start_index + offset
        image_relpath = rec["image_relpath"]
        output_path = output_root / image_relpath
        if resume_skip_existing and output_path.exists():
            continue
        jobs.append((record_index, rec["prompt"], image_relpath, output_path))

    print(f"[INFO] pending_jobs={len(jobs)}")

    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        prompts = [item[1] for item in batch]
        generators = [
            torch.Generator(device="cuda").manual_seed(base_seed + record_index)
            for record_index, _, _, _ in batch
        ]

        sync_cuda()
        batch_start = time.perf_counter()
        images = pipe(
            prompts,
            num_inference_steps=num_steps,
            guidance_scale=guidance,
            generator=generators,
            cross_attention_kwargs={"scale": lora_scale},
        ).images
        sync_cuda()
        gen_elapsed = time.perf_counter() - batch_start

        for image, (record_index, prompt, image_relpath, output_path) in zip(images, batch):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_start = time.perf_counter()
            image.save(output_path)
            save_elapsed = time.perf_counter() - save_start
            elapsed = time.perf_counter() - batch_start
            append_timing_row(
                timing_csv,
                {
                    "record_index": record_index,
                    "image_relpath": image_relpath,
                    "prompt": prompt,
                    "seed": base_seed + record_index,
                    "steps": num_steps,
                    "guidance": guidance,
                    "load_seconds": f"{load_elapsed:.6f}",
                    "generate_seconds": f"{gen_elapsed:.6f}",
                    "save_seconds": f"{save_elapsed:.6f}",
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "output_path": str(output_path),
                },
            )
            print(f"[INFO] saved idx={record_index} path={output_path}")


if __name__ == "__main__":
    main()
