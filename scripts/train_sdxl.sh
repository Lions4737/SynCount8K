#!/usr/bin/env bash
# Settings from the SDXL fixed-learning-rate research run; paper parity is unverified.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/sdxl bash scripts/train_sdxl.sh [trainer arguments]
Environment: MODEL_ID, NUM_PROCESSES (1), MAX_TRAIN_STEPS (10000), TRAIN_PYTHON (python).
Additional arguments override trainer defaults. Run training/train_text_to_image_lora_sdxl_fixed.py --help for trainer options.
EOF
  exit 0
fi
DATA_DIR="${DATA_DIR:-data/SynCount8K}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/sdxl}"
MODEL_ID="${MODEL_ID:-stabilityai/stable-diffusion-xl-base-1.0}"
[[ -f "$DATA_DIR/metadata.jsonl" ]] || { echo "Missing $DATA_DIR/metadata.jsonl" >&2; exit 2; }
exec "${TRAIN_PYTHON:-python}" -m accelerate.commands.launch \
  --num_processes "${NUM_PROCESSES:-1}" --num_machines 1 --mixed_precision fp16 \
  training/train_text_to_image_lora_sdxl_fixed.py \
  --pretrained_model_name_or_path "$MODEL_ID" \
  --train_data_dir "$DATA_DIR" --caption_column text \
  --output_dir "$OUTPUT_DIR" --resolution 1024 \
  --train_batch_size 8 --gradient_accumulation_steps 4 \
  --rank 16 --gradient_checkpointing \
  --max_train_steps "${MAX_TRAIN_STEPS:-10000}" \
  --learning_rate 1e-4 --lr_scheduler cosine --lr_warmup_steps 1000 \
  --dataloader_num_workers 6 --checkpointing_steps 2000 \
  --mixed_precision fp16 --seed 42 --report_to none "$@"
