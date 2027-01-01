#!/usr/bin/env bash
# Settings from the FLUX.2 Klein text-to-image research run; paper parity is unverified.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/flux2-klein bash scripts/train_flux2_klein.sh [trainer arguments]
Environment: MODEL_ID, NUM_PROCESSES (1), MAX_TRAIN_STEPS (10000), OFFLOAD (1), TRAIN_PYTHON (python).
Set OFFLOAD=0 to keep the text encoder and VAE on the accelerator.
Additional arguments override trainer defaults. See training/train_text_to_image_lora_flux2_klein.py --help.
EOF
  exit 0
fi
DATA_DIR="${DATA_DIR:-data/SynCount8K}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/flux2-klein}"
MODEL_ID="${MODEL_ID:-black-forest-labs/FLUX.2-klein-base-9B}"
[[ -f "$DATA_DIR/metadata.jsonl" ]] || { echo "Missing $DATA_DIR/metadata.jsonl" >&2; exit 2; }
EXTRA_ARGS=()
if [[ "${OFFLOAD:-1}" == "1" ]]; then EXTRA_ARGS+=(--offload); fi
exec "${TRAIN_PYTHON:-python}" -m accelerate.commands.launch \
  --num_processes "${NUM_PROCESSES:-1}" --num_machines 1 --mixed_precision bf16 \
  training/train_text_to_image_lora_flux2_klein.py \
  --pretrained_model_name_or_path "$MODEL_ID" \
  --train_data_dir "$DATA_DIR" --caption_column text \
  --output_dir "$OUTPUT_DIR" --resolution 1024 \
  --train_batch_size 1 --gradient_accumulation_steps 4 \
  --rank 16 --lora_alpha 16 --gradient_checkpointing \
  --max_train_steps "${MAX_TRAIN_STEPS:-10000}" \
  --learning_rate 1e-4 --lr_scheduler constant_with_warmup --lr_warmup_steps 1000 \
  --dataloader_num_workers 0 --checkpointing_steps 2000 \
  --mixed_precision bf16 --optimizer adamW --guidance_scale 4.0 \
  --allow_tf32 --skip_final_inference --seed 42 --report_to none \
  "${EXTRA_ARGS[@]}" "$@"
