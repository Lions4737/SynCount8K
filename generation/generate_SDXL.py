import os
import random

# Portability-only bootstrap; sampling and experiment defaults remain below.
import sys as _research_sys
from pathlib import Path as _ResearchPath
_research_sys.path.insert(0, str(_ResearchPath(__file__).resolve().parents[0]))
from _research_paths import research_path, offline_enabled, configure_entrypoint
configure_entrypoint(__file__, [])

import torch
from diffusers import StableDiffusionXLPipeline

# ------- オフライン強制（ネットに出ない） -------
if offline_enabled():
    os.environ['HF_HUB_OFFLINE'] = "1"
if offline_enabled():
    os.environ['TRANSFORMERS_OFFLINE'] = "1"
torch.cuda.empty_cache()

object_classes = [
    "cars", "airplanes", "birds", "cats", "dogs", "horses", "sheep", "cows", "elephants", "bears",
    "backpacks", "ties", "sports balls", "baseball gloves", "cups", "bowls", "apples", "donuts",
    "cell phones", "clocks",
]

scene_variants = ["", " on the grass", " on the road", " on the ground"]
number_tokens = ["two", "three", "four", "five", "six", "seven", "eight", "nine"]

output_root = research_path('generated_img_SDXL_vanilla')
os.makedirs(output_root, exist_ok=True)

# ------- 事前に存在している SDXL のローカルスナップショットを直接指定 -------
SNAP = research_path('.cache/hf/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b')

pipe = StableDiffusionXLPipeline.from_pretrained(
    SNAP,                         # ← モデルIDではなくローカルの snapshot パス
    torch_dtype=torch.float16,
    use_safetensors=True,
    local_files_only=offline_enabled(),        # ← キャッシュのみ使用
).to("cuda")

# ===== 生成パラメータ =====
batch_size = 20
num_images_per_class = 100

for token in number_tokens:
    for obj in object_classes:
        out_dir = os.path.join(output_root, token, f"{token}_{obj}")
        os.makedirs(out_dir, exist_ok=True)

        prompts = []
        for i in range(num_images_per_class):
            scene = random.choice(scene_variants[1:]) if random.random() < 0.5 else ""
            prompts.append(f"a photo of {token} {obj}{scene}")

        # バッチ生成
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            images = pipe(batch_prompts, num_inference_steps=40).images

            for i, image in enumerate(images):
                idx = start + i
                image_path = os.path.join(out_dir, f"{idx:03d}.png")
                image.save(image_path)
                print(f"Saved: [{token}] {batch_prompts[i]} → {image_path}")
