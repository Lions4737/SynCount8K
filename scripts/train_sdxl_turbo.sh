#!/usr/bin/env bash
# Explicit research variants; no default is guessed to be the paper's final run.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: TURBO_PROFILE=initial|expG DATA_DIR=data/SynCount8K bash scripts/train_sdxl_turbo.sh [trainer arguments]
initial: sdxl_turbo_lora_first.pbs; rank16,10000steps,LR1e-4,all default targets.
expG: sdxl_turbo_lora_expG_mid_r8_lr1e5_1000.pbs; rank8,1000steps,LR1e-5,mid-block targets.
Both use resolution512,per-process batch8,accumulation4,bf16,seed42.
Neither profile is asserted to be the manuscript's final reported configuration.
EOF
  exit 0
fi
DATA_DIR="${DATA_DIR:-data/SynCount8K}"
[[ -f "$DATA_DIR/metadata.jsonl" ]] || { echo "Missing $DATA_DIR/metadata.jsonl" >&2; exit 2; }
EXTRA_ARGS=()
case "${TURBO_PROFILE:-}" in
  initial)
    SCRIPT=training/official_diffusers/train_text_to_image_lora_sdxl.py
    RANK=16; STEPS=10000; RATE=1e-4; WARMUP=1000; CHECKPOINT=2000
    ;;
  expG)
    SCRIPT=training/train_text_to_image_lora_sdxl.py
    RANK=8; STEPS=1000; RATE=1e-5; WARMUP=100; CHECKPOINT=200
    EXTRA_ARGS+=(--unet_lora_block_scope mid)
    ;;
  *) echo "Set TURBO_PROFILE=initial or expG; final paper/checkpoint correspondence remains unresolved." >&2; exit 2 ;;
esac
exec "${TRAIN_PYTHON:-python}" -m accelerate.commands.launch \
  --num_processes "${NUM_PROCESSES:-1}" --num_machines 1 --mixed_precision bf16 "$SCRIPT" \
  --pretrained_model_name_or_path "${MODEL_ID:-stabilityai/sdxl-turbo}" \
  --train_data_dir "$DATA_DIR" --caption_column text --resolution 512 --center_crop \
  --output_dir "${OUTPUT_DIR:-outputs/sdxl-turbo-${TURBO_PROFILE}}" \
  --train_batch_size 8 --gradient_accumulation_steps 4 --rank "$RANK" --gradient_checkpointing \
  --max_train_steps "${MAX_TRAIN_STEPS:-$STEPS}" --learning_rate "$RATE" \
  --lr_scheduler cosine --lr_warmup_steps "$WARMUP" --dataloader_num_workers 6 \
  --checkpointing_steps "$CHECKPOINT" --report_to none --mixed_precision bf16 --seed 42 \
  "${EXTRA_ARGS[@]}" "$@"
