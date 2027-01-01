# Inference Time Evaluation

## SDXL

Use the [SDXL environment](../../README.md#installation) and run from the repository root:

```bash
# Baseline and LoRA on the same prompt
python evaluation/timing/benchmark_sdxl_speed.py \
  --snapshot stabilityai/stable-diffusion-xl-base-1.0 \
  --lora_dir outputs/sdxl --output_dir outputs/timing/same-prompt

# Baseline over object/count pairs
python evaluation/timing/benchmark_sdxl_speed_vanilla.py \
  --snapshot stabilityai/stable-diffusion-xl-base-1.0 \
  --num_images_per_class 1 --output_dir outputs/timing/sdxl-base

# LoRA over object/count pairs
python evaluation/timing/benchmark_sdxl_speed_lora.py \
  --snapshot stabilityai/stable-diffusion-xl-base-1.0 \
  --lora_dir outputs/sdxl --num_images_per_class 1 \
  --output_dir outputs/timing/sdxl-lora
```

## CountGen

Use a configured [Make It Count](https://github.com/Litalby1/make-it-count) checkout with its model assets and upstream installation instructions. The [historical environment inventory](countgen_research_requirements.txt) is a reference, not an installation lock. Run from that checkout:

```bash
export COUNTGEN_ROOT=/path/to/configured/make-it-count
export SYNCODE_ROOT=/path/to/SynCount8K
cd "$COUNTGEN_ROOT"

python "$SYNCODE_ROOT/evaluation/timing/benchmark_generate_countgen.py" \
  --countgen_root "$COUNTGEN_ROOT" --output_dir /path/to/outputs/countgen

python "$SYNCODE_ROOT/evaluation/timing/benchmark_generate_countgen_from_json_park_street_table.py" \
  --countgen_root "$COUNTGEN_ROOT" \
  --prompts_json "$SYNCODE_ROOT/generation/prompts/generated_img_countgen_style_prompts_16k_idx_zeroshot_no_photo_of_park_street_table.json" \
  --output_dir /path/to/outputs/countgen-zero-shot
```

Images and timing CSVs are written to the selected output directories. Add `--help` to a command to list its options.
