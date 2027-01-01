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
configure_entrypoint(__file__, ['FLUX2_GUIDANCE_SCALE', 'FLUX2_HEIGHT', 'FLUX2_KLEIN_MODEL', 'FLUX2_KLEIN_OUTPUT_ROOT', 'FLUX2_MAX_PROMPTS', 'FLUX2_PROMPT_JSON', 'FLUX2_SEED', 'FLUX2_START_INDEX', 'FLUX2_STEPS', 'FLUX2_TIMING_CSV', 'FLUX2_WIDTH'])

import torch
from einops import rearrange
from PIL import Image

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


DEFAULT_PROMPT_JSON = (
    research_path('lora/generated_img_countgen_style_prompts_1.6k_idx_zeroshot_no_photo_of_park_street_table.json')
)
DEFAULT_OUTPUT_ROOT = (
    research_path('generated_img_FLUX2_klein_9b_base_countgen_style_1.6k_zeroshot_no_photo_of_park_street_table')
)

TIMING_FIELDS = [
    "record_index",
    "image_relpath",
    "prompt",
    "seed",
    "steps",
    "guidance",
    "width",
    "height",
    "text_encode_seconds",
    "denoise_seconds",
    "decode_seconds",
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
    model_name = os.environ.get("FLUX2_KLEIN_MODEL", "flux.2-klein-base-9b").lower()
    prompt_json = Path(os.environ.get("FLUX2_PROMPT_JSON", DEFAULT_PROMPT_JSON))
    output_root = Path(os.environ.get("FLUX2_KLEIN_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    timing_csv = Path(os.environ.get("FLUX2_TIMING_CSV", str(output_root / "timings.csv")))
    output_root.mkdir(parents=True, exist_ok=True)

    width = int(os.environ.get("FLUX2_WIDTH", "1024"))
    height = int(os.environ.get("FLUX2_HEIGHT", "1024"))
    seed = os.environ.get("FLUX2_SEED") or None
    cpu_offloading = env_bool("FLUX2_CPU_OFFLOAD", False)
    resume_skip_existing = env_bool("FLUX2_RESUME_SKIP_EXISTING", True)
    start_index = int(os.environ.get("FLUX2_START_INDEX", "0"))
    max_prompts = os.environ.get("FLUX2_MAX_PROMPTS")
    max_prompts = int(max_prompts) if max_prompts else None

    if model_name not in FLUX2_MODEL_INFO:
        raise ValueError(f"unknown FLUX2_KLEIN_MODEL={model_name}")
    model_info = FLUX2_MODEL_INFO[model_name]
    defaults = model_info.get("defaults", {})
    num_steps = int(os.environ.get("FLUX2_STEPS", defaults.get("num_steps", 50)))
    guidance = float(os.environ.get("FLUX2_GUIDANCE_SCALE", defaults.get("guidance", 4.0)))

    records = load_records(prompt_json)
    selected_records = records[start_index:]
    if max_prompts is not None:
        selected_records = selected_records[:max_prompts]

    print(f"[INFO] model_name={model_name}")
    print(f"[INFO] prompt_json={prompt_json}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] timing_csv={timing_csv}")
    print(f"[INFO] cpu_offloading={cpu_offloading}")
    print(f"[INFO] resume_skip_existing={resume_skip_existing}")
    print(f"[INFO] records={len(records)} selected={len(selected_records)} start_index={start_index}")
    print(f"[INFO] steps={num_steps} guidance={guidance} size={width}x{height}")

    device = torch.device("cuda")
    text_encoder = load_text_encoder(model_name, device=device)
    model = load_flow_model(model_name, device="cpu" if cpu_offloading else device)
    ae = load_ae(model_name, device=device)
    text_encoder.eval()
    model.eval()
    ae.eval()

    rng = random.Random(int(seed)) if seed is not None else random.Random()

    with torch.no_grad():
        ref_tokens, ref_ids = encode_image_refs(ae, [])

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

            print(f"[INFO] idx={record_index} prompt={prompt!r} seed={image_seed}", flush=True)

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

            if cpu_offloading:
                text_encoder = text_encoder.cpu()
                torch.cuda.empty_cache()
                model = model.to(device)

            shape = (1, 128, height // 16, width // 16)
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

            if cpu_offloading:
                model = model.cpu()
                torch.cuda.empty_cache()
                text_encoder = text_encoder.to(device)

            save_start = time.perf_counter()
            x = rearrange(x[0], "c h w -> h w c")
            image = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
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
                    "text_encode_seconds": f"{text_elapsed:.6f}",
                    "denoise_seconds": f"{denoise_elapsed:.6f}",
                    "decode_seconds": f"{decode_elapsed:.6f}",
                    "save_seconds": f"{save_elapsed:.6f}",
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "output_path": str(image_path),
                },
            )
            print(f"Saved: {prompt} -> {image_path} elapsed={elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
