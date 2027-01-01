# Evaluation Prompts

Each split contains 16,000 image jobs. Use the JSON files for generation; the CSV sheets are for viewing in spreadsheet applications.

| Split | Generation input | CSV sheet |
|---|---|---|
| Seen | [JSON](../../generation/prompts/generated_img_countgen_style_prompts_16k_idx.json) | [seen_16k.csv](seen_16k.csv) |
| Zero-shot | [JSON](../../generation/prompts/generated_img_countgen_style_prompts_16k_idx_zeroshot_no_photo_of_park_street_table.json) | [zero_shot_16k.csv](zero_shot_16k.csv) |

For example, generate the SDXL seen split with:

```bash
SYNCOUNT8K_MODEL_SOURCE=stabilityai/stable-diffusion-xl-base-1.0 \
SDXL_PROMPT_JSON=generation/prompts/generated_img_countgen_style_prompts_16k_idx.json \
SDXL_LORA_DIR=outputs/sdxl SDXL_OUTPUT_ROOT=outputs/sdxl-seen \
python generation/generate_SDXL_lora_synthesis_park_street_table.py
```

For zero-shot evaluation, replace `SDXL_PROMPT_JSON` with the zero-shot JSON path and select a separate output directory. Each row already specifies one image; no additional repetition is required.

See [generation instructions](../../generation/README.md) for FLUX and Qwen commands.
