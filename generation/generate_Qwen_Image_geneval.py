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
configure_entrypoint(__file__, ['GENEVAL_MAX_PROMPTS', 'GENEVAL_METADATA_FILE', 'GENEVAL_N_SAMPLES', 'GENEVAL_OUTPUT_DIR', 'GENEVAL_START_INDEX', 'GENEVAL_TAG_FILTER', 'GENEVAL_TIMING_CSV', 'QWEN_IMAGE_GUIDANCE_SCALE', 'QWEN_IMAGE_HEIGHT', 'QWEN_IMAGE_LORA_ADAPTER_NAME', 'QWEN_IMAGE_LORA_DIR', 'QWEN_IMAGE_LORA_WEIGHT_NAME', 'QWEN_IMAGE_MAX_SEQUENCE_LENGTH', 'QWEN_IMAGE_MODEL_ID', 'QWEN_IMAGE_MODEL_SNAPSHOT', 'QWEN_IMAGE_SEED', 'QWEN_IMAGE_STEPS', 'QWEN_IMAGE_WIDTH'])

import torch
from diffusers import QwenImagePipeline


TIMING_FIELDS = [
    "prompt_index",
    "sample_index",
    "tag",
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


def append_timing_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_no}: expected JSON object")
            if not record.get("prompt") or not record.get("tag"):
                raise ValueError(f"Line {line_no}: missing prompt or tag")
            records.append(record)
    return records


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
    metadata_file = Path(
        os.environ.get(
            "GENEVAL_METADATA_FILE",
            research_path('geneval/prompts/evaluation_metadata.jsonl'),
        )
    )
    output_dir = Path(os.environ.get("GENEVAL_OUTPUT_DIR", research_path('geneval/outputs/qwen_image')))
    timing_csv = Path(os.environ.get("GENEVAL_TIMING_CSV", str(output_dir / "timings.csv")))
    output_dir.mkdir(parents=True, exist_ok=True)

    width = int(os.environ.get("QWEN_IMAGE_WIDTH", "1024"))
    height = int(os.environ.get("QWEN_IMAGE_HEIGHT", "1024"))
    num_steps = int(os.environ.get("QWEN_IMAGE_STEPS", "50"))
    guidance = float(os.environ.get("QWEN_IMAGE_GUIDANCE_SCALE", "4.0"))
    max_sequence_length = int(os.environ.get("QWEN_IMAGE_MAX_SEQUENCE_LENGTH", "512"))
    base_seed = os.environ.get("QWEN_IMAGE_SEED")
    base_seed = base_seed.strip() if base_seed is not None else None
    if base_seed == "":
        base_seed = None
    cpu_offload = env_bool("QWEN_IMAGE_CPU_OFFLOAD", False)
    start_index = int(os.environ.get("GENEVAL_START_INDEX", "0"))
    max_prompts = os.environ.get("GENEVAL_MAX_PROMPTS")
    max_prompts = int(max_prompts) if max_prompts else None
    n_samples = int(os.environ.get("GENEVAL_N_SAMPLES", "4"))
    resume_skip_existing = env_bool("GENEVAL_RESUME_SKIP_EXISTING", True)
    tag_filter_raw = os.environ.get("GENEVAL_TAG_FILTER", "").strip()
    tag_filter = {item.strip() for item in tag_filter_raw.split(",") if item.strip()}

    records = load_records(metadata_file)
    if tag_filter:
        records = [record for record in records if record.get("tag") in tag_filter]
    selected_records = records[start_index:]
    if max_prompts is not None:
        selected_records = selected_records[:max_prompts]

    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"[INFO] model_id={model_id}")
    print(f"[INFO] model_snapshot={model_snapshot}")
    print(f"[INFO] lora_dir={lora_dir}")
    print(f"[INFO] metadata_file={metadata_file}")
    print(f"[INFO] output_dir={output_dir}")
    print(f"[INFO] timing_csv={timing_csv}")
    print(f"[INFO] tag_filter={sorted(tag_filter) if tag_filter else 'ALL'}")
    print(f"[INFO] records_selected={len(selected_records)} start_index={start_index}")
    print(f"[INFO] n_samples={n_samples} steps={num_steps} guidance={guidance} size={width}x{height}")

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

    rng = random.Random(int(base_seed)) if base_seed is not None else random.Random()

    with torch.inference_mode():
        for prompt_offset, record in enumerate(selected_records):
            prompt_index = start_index + prompt_offset
            prompt = record["prompt"]
            tag = record["tag"]
            prompt_dir = output_dir / f"{prompt_index:05d}"
            samples_dir = prompt_dir / "samples"
            metadata_out = prompt_dir / "metadata.jsonl"
            samples_dir.mkdir(parents=True, exist_ok=True)
            metadata_out.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            pending_samples: list[int] = []
            for sample_index in range(n_samples):
                sample_path = samples_dir / f"{sample_index:04d}.png"
                if resume_skip_existing and sample_path.exists():
                    continue
                pending_samples.append(sample_index)

            if not pending_samples:
                print(f"[INFO] skip prompt_index={prompt_index} all {n_samples} samples exist", flush=True)
                continue

            print(
                f"[INFO] prompt_index={prompt_index} tag={tag} pending_samples={pending_samples} prompt={prompt!r}",
                flush=True,
            )

            for sample_index in pending_samples:
                if base_seed is not None:
                    image_seed = int(base_seed) + prompt_index * 1000 + sample_index
                else:
                    image_seed = rng.randrange(2**31)

                generator = torch.Generator(device=device).manual_seed(image_seed)
                sample_path = samples_dir / f"{sample_index:04d}.png"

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
                image.save(sample_path)
                save_elapsed = time.perf_counter() - save_start
                elapsed = time.perf_counter() - total_start

                append_timing_row(
                    timing_csv,
                    {
                        "prompt_index": prompt_index,
                        "sample_index": sample_index,
                        "tag": tag,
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
                        "output_path": str(sample_path),
                    },
                )

                print(
                    "[INFO] done "
                    f"prompt_index={prompt_index} sample_index={sample_index} "
                    f"elapsed={elapsed:.2f}s path={sample_path}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
