import os
import random
from pathlib import Path


# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[0]))
from _research_paths import research_path, offline_enabled, configure_entrypoint
configure_entrypoint(__file__, ['FLUX2_GUIDANCE_SCALE', 'FLUX2_HEIGHT', 'FLUX2_KLEIN_MODEL', 'FLUX2_KLEIN_OUTPUT_ROOT', 'FLUX2_NUM_IMAGES_PER_CLASS', 'FLUX2_SEED', 'FLUX2_STEPS', 'FLUX2_WIDTH'])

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


def main() -> None:
    model_name = os.environ.get("FLUX2_KLEIN_MODEL", "flux.2-klein-base-9b").lower()
    output_root = Path(os.environ.get("FLUX2_KLEIN_OUTPUT_ROOT", research_path('generated_img_FLUX2_klein_9b_base_vanilla')))
    output_root.mkdir(parents=True, exist_ok=True)

    object_classes = env_list("FLUX2_OBJECT_CLASSES", OBJECT_CLASSES)
    number_tokens = env_list("FLUX2_NUMBER_TOKENS", NUMBER_TOKENS)
    num_images_per_class = int(os.environ.get("FLUX2_NUM_IMAGES_PER_CLASS", "1"))
    width = int(os.environ.get("FLUX2_WIDTH", "1024"))
    height = int(os.environ.get("FLUX2_HEIGHT", "1024"))
    seed = os.environ.get("FLUX2_SEED") or None
    cpu_offloading = env_bool("FLUX2_CPU_OFFLOAD", False)
    resume_skip_existing = env_bool("FLUX2_RESUME_SKIP_EXISTING", True)

    if model_name not in FLUX2_MODEL_INFO:
        raise ValueError(f"unknown FLUX2_KLEIN_MODEL={model_name}")
    model_info = FLUX2_MODEL_INFO[model_name]
    defaults = model_info.get("defaults", {})
    num_steps = int(os.environ.get("FLUX2_STEPS", defaults.get("num_steps", 50)))
    guidance = float(os.environ.get("FLUX2_GUIDANCE_SCALE", defaults.get("guidance", 4.0)))

    print(f"[INFO] model_name={model_name}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] cpu_offloading={cpu_offloading}")
    print(f"[INFO] resume_skip_existing={resume_skip_existing}")
    print(f"[INFO] images={len(number_tokens) * len(object_classes) * num_images_per_class}")
    print(f"[INFO] steps={num_steps} guidance={guidance} size={width}x{height}")

    device = torch.device("cuda")
    text_encoder = load_text_encoder(model_name, device=device)
    model = load_flow_model(model_name, device="cpu" if cpu_offloading else device)
    ae = load_ae(model_name, device=device)
    text_encoder.eval()
    model.eval()
    ae.eval()

    rng = random.Random(int(seed)) if seed is not None else random.Random()
    image_index = 0

    with torch.no_grad():
        ref_tokens, ref_ids = encode_image_refs(ae, [])

        for token in number_tokens:
            for obj in object_classes:
                out_dir = output_root / token / f"{token}_{obj}"
                out_dir.mkdir(parents=True, exist_ok=True)

                for local_idx in range(num_images_per_class):
                    scene = rng.choice(SCENE_VARIANTS[1:]) if rng.random() < 0.5 else ""
                    prompt = f"a photo of {token} {obj}{scene}"
                    image_seed = int(seed) + image_index if seed is not None else random.randrange(2**31)
                    image_index += 1
                    image_path = out_dir / f"{local_idx:03d}.png"

                    if resume_skip_existing and image_path.exists():
                        print(f"[INFO] skip existing: {image_path}", flush=True)
                        continue

                    print(f"[INFO] prompt={prompt!r} seed={image_seed}", flush=True)

                    if model_info["guidance_distilled"]:
                        ctx = text_encoder([prompt]).to(torch.bfloat16)
                    else:
                        ctx_empty = text_encoder([""]).to(torch.bfloat16)
                        ctx_prompt = text_encoder([prompt]).to(torch.bfloat16)
                        ctx = torch.cat([ctx_empty, ctx_prompt], dim=0)
                    ctx, ctx_ids = batched_prc_txt(ctx)

                    if cpu_offloading:
                        text_encoder = text_encoder.cpu()
                        torch.cuda.empty_cache()
                        model = model.to(device)

                    shape = (1, 128, height // 16, width // 16)
                    generator = torch.Generator(device=device).manual_seed(image_seed)
                    randn = torch.randn(shape, generator=generator, dtype=torch.bfloat16, device=device)
                    x, x_ids = batched_prc_img(randn)
                    timesteps = get_schedule(num_steps, x.shape[1])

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

                    x = torch.cat(scatter_ids(x, x_ids)).squeeze(2)
                    x = ae.decode(x).float().clamp(-1, 1)

                    if cpu_offloading:
                        model = model.cpu()
                        torch.cuda.empty_cache()
                        text_encoder = text_encoder.to(device)

                    x = rearrange(x[0], "c h w -> h w c")
                    image = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
                    image.save(image_path)
                    print(f"Saved: [{token}] {prompt} -> {image_path}", flush=True)


if __name__ == "__main__":
    main()
