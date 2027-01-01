#!/usr/bin/env bash
# Port of sd14_lora_first.pbs settings; paper/result correspondence is unresolved.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/sd14 bash scripts/train_sd14.sh [trainer arguments]"
  echo "Preserves the source SD1.4 job: resolution512, batch8, accumulation4, rank16, LR1e-4, 10000steps."
  exit 0
fi
DATA_DIR="${DATA_DIR:-data/SynCount8K}"
[[ -f "$DATA_DIR/metadata.jsonl" ]] || { echo "Missing $DATA_DIR/metadata.jsonl" >&2; exit 2; }
exec "${TRAIN_PYTHON:-python}" -m accelerate.commands.launch \
  --num_processes "${NUM_PROCESSES:-1}" --num_machines 1 --mixed_precision bf16 \
  training/official_diffusers/train_text_to_image_lora.py \
  --pretrained_model_name_or_path "${MODEL_ID:-CompVis/stable-diffusion-v1-4}" \
  --train_data_dir "$DATA_DIR" --caption_column text \
  --resolution 512 --center_crop --output_dir "${OUTPUT_DIR:-outputs/sd14}" \
  --train_batch_size 8 --gradient_accumulation_steps 4 --rank 16 --gradient_checkpointing \
  --max_train_steps "${MAX_TRAIN_STEPS:-10000}" --learning_rate 1e-4 \
  --lr_scheduler cosine --lr_warmup_steps 1000 --dataloader_num_workers 6 \
  --checkpointing_steps 2000 --report_to none --mixed_precision bf16 --seed 42 "$@"
