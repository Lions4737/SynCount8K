import csv
import json
import os
import random
import time
from pathlib import Path


# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[0]))
from _research_paths import research_path, offline_enabled, configure_entrypoint
configure_entrypoint(__file__, ['QWEN_IMAGE_GUIDANCE_SCALE', 'QWEN_IMAGE_HEIGHT', 'QWEN_IMAGE_LORA_ADAPTER_NAME', 'QWEN_IMAGE_LORA_DIR', 'QWEN_IMAGE_LORA_WEIGHT_NAME', 'QWEN_IMAGE_MAX_PROMPTS', 'QWEN_IMAGE_MAX_SEQUENCE_LENGTH', 'QWEN_IMAGE_MODEL_ID', 'QWEN_IMAGE_MODEL_SNAPSHOT', 'QWEN_IMAGE_OUTPUT_ROOT', 'QWEN_IMAGE_PROMPT_JSON', 'QWEN_IMAGE_SEED', 'QWEN_IMAGE_START_INDEX', 'QWEN_IMAGE_STEPS', 'QWEN_IMAGE_TIMING_CSV', 'QWEN_IMAGE_WIDTH'])

import torch
from diffusers import QwenImagePipeline


DEFAULT_PROMPT_JSON = (
    research_path('lora/generated_img_countgen_style_prompts_1.6k_idx_zeroshot_no_photo_of.json')
)
DEFAULT_OUTPUT_ROOT = research_path('generated_img_Qwen_Image_countgen_style_1.6k_zeroshot_no_photo_of')

TIMING_FIELDS = [
    "record_index",
    "image_relpath",
    "prompt",
    "seed",
    "steps",
    "guidance",
    "width",
    "height",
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


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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
    if offline_enabled():
        os.environ['HF_HUB_OFFLINE'] = "1"
    if offline_enabled():
        os.environ['TRANSFORMERS_OFFLINE'] = "1"
    model_id = os.environ.get("QWEN_IMAGE_MODEL_ID", "Qwen/Qwen-Image")
    model_snapshot = os.environ.get("QWEN_IMAGE_MODEL_SNAPSHOT") or model_id
    lora_dir = os.environ.get("QWEN_IMAGE_LORA_DIR")
    lora_weight_name = os.environ.get("QWEN_IMAGE_LORA_WEIGHT_NAME", "pytorch_lora_weights.safetensors")
    lora_adapter_name = os.environ.get("QWEN_IMAGE_LORA_ADAPTER_NAME") or None
    prompt_json = Path(os.environ.get("QWEN_IMAGE_PROMPT_JSON", DEFAULT_PROMPT_JSON))
    output_root = Path(os.environ.get("QWEN_IMAGE_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    timing_csv = Path(os.environ.get("QWEN_IMAGE_TIMING_CSV", str(output_root / "timings.csv")))
    output_root.mkdir(parents=True, exist_ok=True)

    width = int(os.environ.get("QWEN_IMAGE_WIDTH", "1024"))
    height = int(os.environ.get("QWEN_IMAGE_HEIGHT", "1024"))
    num_steps = int(os.environ.get("QWEN_IMAGE_STEPS", "50"))
    guidance = float(os.environ.get("QWEN_IMAGE_GUIDANCE_SCALE", "4.0"))
    max_sequence_length = int(os.environ.get("QWEN_IMAGE_MAX_SEQUENCE_LENGTH", "512"))
    seed = os.environ.get("QWEN_IMAGE_SEED") or None
    cpu_offload = env_bool("QWEN_IMAGE_CPU_OFFLOAD", False)
    resume_skip_existing = env_bool("QWEN_IMAGE_RESUME_SKIP_EXISTING", True)
    start_index = int(os.environ.get("QWEN_IMAGE_START_INDEX", "0"))
    max_prompts = os.environ.get("QWEN_IMAGE_MAX_PROMPTS")
    max_prompts = int(max_prompts) if max_prompts else None

    records = load_records(prompt_json)
    selected_records = records[start_index:]
    if max_prompts is not None:
        selected_records = selected_records[:max_prompts]

    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"[INFO] model_id={model_id}")
    print(f"[INFO] model_snapshot={model_snapshot}")
    print(f"[INFO] lora_dir={lora_dir}")
    print(f"[INFO] lora_weight_name={lora_weight_name}")
    print(f"[INFO] lora_adapter_name={lora_adapter_name}")
    print(f"[INFO] prompt_json={prompt_json}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] timing_csv={timing_csv}")
    print(f"[INFO] cpu_offload={cpu_offload}")
    print(f"[INFO] resume_skip_existing={resume_skip_existing}")
    print(f"[INFO] records={len(records)} selected={len(selected_records)} start_index={start_index}")
    print(
        "[INFO] "
        f"steps={num_steps} guidance={guidance} size={width}x{height} max_sequence_length={max_sequence_length}"
    )

    load_start = time.perf_counter()
    pipe = QwenImagePipeline.from_pretrained(
        model_snapshot,
        torch_dtype=dtype,
        local_files_only=offline_enabled(),
    )
    if lora_dir:
        print(f"[INFO] loading_lora dir={lora_dir} weight_name={lora_weight_name}", flush=True)
        pipe.load_lora_weights(lora_dir, weight_name=lora_weight_name, adapter_name=lora_adapter_name)
        if lora_adapter_name:
            pipe.set_adapters(lora_adapter_name)
    if cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=None)
    sync_cuda(device)
    load_elapsed = time.perf_counter() - load_start
    print(f"[INFO] pipeline_load_seconds={load_elapsed:.6f}")

    rng = random.Random(int(seed)) if seed is not None else random.Random()

    with torch.inference_mode():
        for offset, rec in enumerate(selected_records):
            record_index = start_index + offset
            prompt = rec["prompt"]
            image_relpath = rec["image_relpath"]
            image_path = output_root / image_relpath
            image_path.parent.mkdir(parents=True, exist_ok=True)

            if seed is not None:
                image_seed = int(seed) + record_index
            else:
                image_seed = rng.randrange(2**31)

            if resume_skip_existing and image_path.exists():
                print(f"[INFO] skip existing idx={record_index} path={image_path}", flush=True)
                continue

            generator = torch.Generator(device=device).manual_seed(image_seed)

            print(f"[INFO] idx={record_index} prompt={prompt!r} seed={image_seed}", flush=True)

            sync_cuda(device)
            total_start = time.perf_counter()

            gen_start = time.perf_counter()
            result = pipe(
                prompt=prompt,
                negative_prompt=" ",
                width=width,
                height=height,
                num_inference_steps=num_steps,
                true_cfg_scale=guidance,
                generator=generator,
                max_sequence_length=max_sequence_length,
            )
            image = result.images[0]
            sync_cuda(device)
            gen_elapsed = time.perf_counter() - gen_start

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
                    "width": width,
                    "height": height,
                    "load_seconds": f"{load_elapsed:.6f}",
                    "generate_seconds": f"{gen_elapsed:.6f}",
                    "save_seconds": f"{save_elapsed:.6f}",
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "output_path": str(image_path),
                },
            )

            print(
                "[INFO] done "
                f"idx={record_index} elapsed={elapsed:.2f}s "
                f"generate={gen_elapsed:.2f}s save={save_elapsed:.2f}s "
                f"path={image_path}",
                flush=True,
            )


if __name__ == "__main__":
    main()
