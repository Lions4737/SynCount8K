#!/usr/bin/env bash
# FSDP launch for the two-process Qwen-Image research configuration.
# Supports one machine with multiple GPUs, or the original multi-node topology.
# Author-selected release setting: LR 1e-4; retain the original 1 x 4 x 2 batch.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/qwen-image bash scripts/train_qwen_image.sh [trainer arguments]
Environment: MODEL_ID, NUM_PROCESSES (2 total), NUM_MACHINES (1), MACHINE_RANK,
MAIN_PROCESS_IP, MAIN_PROCESS_PORT (29500), MAX_TRAIN_STEPS (10000),
MAX_SEQUENCE_LENGTH (512), TRAIN_PYTHON (python), PRECOMPUTE_PROMPTS (1).
Requires at least two GPU processes in total. For multi-node launches, invoke this
wrapper once per machine with its distinct MACHINE_RANK and the same main-process
IP/port. NUM_PROCESSES is the total world size and must divide by NUM_MACHINES.
Multi-node launches require PRECOMPUTE_PROMPTS=0 and an existing cache in shared
OUTPUT_DIR. Run training/precompute_qwen_prompt_cache.py once before launching.
Single-node launches recompute prompt embeddings by default.
Release learning rate is 1e-4. Original per-process batch 1 and accumulation 4 are retained.
Set PRECOMPUTE_PROMPTS=0 only when reusing an unchanged dataset, model, and sequence length with an existing cache.
Use environment variables to set the model, dataset, output, and sequence length.
Checkpoint resume restores adapter weights and the step count, not optimizer, scheduler, or RNG state.
Additional arguments override other trainer defaults. See training/train_dreambooth_lora_qwen_image_multigpu.py --help.
EOF
  exit 0
fi
DATA_DIR="${DATA_DIR:-data/SynCount8K}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen-image}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen-Image}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
NUM_MACHINES="${NUM_MACHINES:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29500}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
for ARG in "$@"; do
  case "$ARG" in
    --pretrained_model_name_or_path|--pretrained_model_name_or_path=*|--instance_data_dir|--instance_data_dir=*|--dataset_name|--dataset_name=*|--output_dir|--output_dir=*|--caption_column|--caption_column=*|--max_sequence_length|--max_sequence_length=*|--repeats|--repeats=*|--revision|--revision=*|--instance_prompt|--instance_prompt=*)
      echo "The wrapper manages $ARG for prompt-cache consistency. Use the documented environment variables or launch the trainer directly." >&2
      exit 2
      ;;
  esac
done
[[ "$NUM_PROCESSES" =~ ^[0-9]+$ ]] && ((NUM_PROCESSES >= 2)) || {
  echo "This FSDP wrapper requires NUM_PROCESSES >= 2; use training/train_dreambooth_lora_qwen_image_multigpu.py directly for other layouts." >&2
  exit 2
}
[[ "$NUM_MACHINES" =~ ^[0-9]+$ ]] && ((NUM_MACHINES >= 1 && NUM_MACHINES <= NUM_PROCESSES && NUM_PROCESSES % NUM_MACHINES == 0)) || {
  echo "NUM_MACHINES must be positive and divide the total NUM_PROCESSES." >&2
  exit 2
}
[[ "$MAIN_PROCESS_PORT" =~ ^[0-9]+$ ]] && ((MAIN_PROCESS_PORT >= 1 && MAIN_PROCESS_PORT <= 65535)) || {
  echo "MAIN_PROCESS_PORT must be an integer from 1 to 65535." >&2
  exit 2
}
LAUNCH_TOPOLOGY=(--num_processes "$NUM_PROCESSES" --num_machines "$NUM_MACHINES")
if ((NUM_MACHINES > 1)); then
  [[ -n "${MACHINE_RANK:-}" && -n "${MAIN_PROCESS_IP:-}" ]] || {
    echo "Multi-node launch requires an explicit MACHINE_RANK per machine and a shared MAIN_PROCESS_IP." >&2
    exit 2
  }
  [[ "$MACHINE_RANK" =~ ^[0-9]+$ ]] && ((MACHINE_RANK < NUM_MACHINES)) || {
    echo "MACHINE_RANK must be from 0 to NUM_MACHINES-1 and unique per machine." >&2
    exit 2
  }
  [[ "${PRECOMPUTE_PROMPTS:-1}" == "0" ]] || {
    echo "Precompute the prompt cache once in shared OUTPUT_DIR, then set PRECOMPUTE_PROMPTS=0 for every multi-node rank." >&2
    exit 2
  }
  LAUNCH_TOPOLOGY+=(--machine_rank "$MACHINE_RANK" --main_process_ip "$MAIN_PROCESS_IP" --main_process_port "$MAIN_PROCESS_PORT")
else
  [[ "${MACHINE_RANK:-0}" == "0" ]] || { echo "Single-node MACHINE_RANK must be 0." >&2; exit 2; }
  LAUNCH_TOPOLOGY+=(--main_process_port "$MAIN_PROCESS_PORT")
fi
[[ -f "$DATA_DIR/metadata.jsonl" ]] || { echo "Missing $DATA_DIR/metadata.jsonl" >&2; exit 2; }
mkdir -p "$OUTPUT_DIR"
if [[ "${PRECOMPUTE_PROMPTS:-1}" == "1" ]]; then
  "${TRAIN_PYTHON:-python}" training/precompute_qwen_prompt_cache.py \
    --model_path "$MODEL_ID" --dataset_dir "$DATA_DIR" \
    --output_file "$OUTPUT_DIR/prompt_cache.pt" --output_dir "$OUTPUT_DIR" \
    --caption_column text --fallback_prompt "a photo" --max_sequence_length "$MAX_SEQUENCE_LENGTH"
elif [[ ! -f "$OUTPUT_DIR/prompt_cache_meta.json" || ! -f "$OUTPUT_DIR/prompt_embeds.npy" || ! -f "$OUTPUT_DIR/prompt_embeds_mask.npy" ]]; then
  echo "Missing prompt-cache metadata or arrays: enable PRECOMPUTE_PROMPTS or precompute it first in shared OUTPUT_DIR." >&2
  exit 2
fi
exec "${TRAIN_PYTHON:-python}" -m accelerate.commands.launch \
  "${LAUNCH_TOPOLOGY[@]}" --mixed_precision bf16 \
  --use_fsdp --fsdp_version 1 --fsdp_sharding_strategy FULL_SHARD \
  --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
  --fsdp_transformer_layer_cls_to_wrap QwenImageTransformerBlock \
  --fsdp_use_orig_params true --fsdp_sync_module_states true \
  --fsdp_backward_prefetch BACKWARD_PRE --fsdp_forward_prefetch false \
  --fsdp_cpu_ram_efficient_loading true --fsdp_state_dict_type FULL_STATE_DICT \
  training/train_dreambooth_lora_qwen_image_multigpu.py \
  --pretrained_model_name_or_path "$MODEL_ID" \
  --instance_data_dir "$DATA_DIR" --caption_column text --instance_prompt "a photo" \
  --output_dir "$OUTPUT_DIR" --resolution 1024 \
  --train_batch_size 1 --gradient_accumulation_steps 4 \
  --rank 16 --lora_alpha 16 --lora_dropout 0.0 --gradient_checkpointing \
  --max_train_steps "${MAX_TRAIN_STEPS:-10000}" \
  --learning_rate 1e-4 --lr_scheduler constant --lr_warmup_steps 0 \
  --dataloader_num_workers 0 --checkpointing_steps 2000 \
  --validation_epochs 0 --num_validation_images 0 --max_sequence_length "$MAX_SEQUENCE_LENGTH" \
  --mixed_precision bf16 --skip_final_inference --seed 0 --report_to none "$@"
