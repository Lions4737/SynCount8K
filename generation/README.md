# Image Generation

Run from the repository root in the [environment for your model](../README.md#installation), with the trained adapter available at the path shown below. The native FLUX baseline uses [separate requirements](requirements-flux2-native.txt).

## Select Prompts

```bash
export EVAL_PROMPTS=generation/prompts/generated_img_countgen_style_prompts_16k_idx.json
```

For zero-shot, use this path instead:

```bash
export EVAL_PROMPTS=generation/prompts/generated_img_countgen_style_prompts_16k_idx_zeroshot_no_photo_of_park_street_table.json
```

Choose one split and a separate output directory for each run. [Prompt sheets](../evaluation/prompts/README.md) are available for inspection.

## SDXL

```bash
# Baseline
SYNCOUNT8K_MODEL_SOURCE=stabilityai/stable-diffusion-xl-base-1.0 \
SDXL_PROMPT_JSON="$EVAL_PROMPTS" SDXL_OUTPUT_ROOT=outputs/sdxl-base \
python generation/generate_SDXL_countgen_zeroshot_park_street_table.py

# LoRA
SYNCOUNT8K_MODEL_SOURCE=stabilityai/stable-diffusion-xl-base-1.0 \
SDXL_PROMPT_JSON="$EVAL_PROMPTS" \
SDXL_LORA_DIR=outputs/sdxl SDXL_OUTPUT_ROOT=outputs/sdxl-lora \
python generation/generate_SDXL_lora_synthesis_park_street_table.py
```

## FLUX.2 Klein Base 9B

```bash
# Baseline: native FLUX environment
FLUX2_PROMPT_JSON="$EVAL_PROMPTS" FLUX2_KLEIN_OUTPUT_ROOT=outputs/flux2-base \
python generation/generate_FLUX2_klein_countgen_zeroshot_park_street_table.py

# LoRA: Diffusers environment
FLUX2_PROMPT_JSON="$EVAL_PROMPTS" \
FLUX2_KLEIN_LORA_DIR=outputs/flux2-klein FLUX2_KLEIN_OUTPUT_ROOT=outputs/flux2-lora \
python generation/generate_FLUX2_klein_lora_countgen_zeroshot_park_street_table.py
```

## Qwen-Image

```bash
QWEN_IMAGE_PROMPT_JSON="$EVAL_PROMPTS" \
QWEN_IMAGE_LORA_DIR=outputs/qwen-image QWEN_IMAGE_OUTPUT_ROOT=outputs/qwen-lora \
python generation/generate_Qwen_Image_countgen_zeroshot.py
```

For baseline inference, leave `QWEN_IMAGE_LORA_DIR` unset and choose another output directory.

## Other Entry Points

See [evaluation instructions](../evaluation/README.md) for GenEval, CompBench, and timing. SD1.4 and SDXL-Turbo scripts are also available in this directory. Inspect each script's options with `--help`:

```bash
python -S generation/generate_SDXL_lora_synthesis_park_street_table.py --help
```
