#!/usr/bin/env bash
# Launch the same evaluate_images.py and summary_scores.py used by the research job.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || $# -eq 0 ]]; then
  cat <<'EOF'
Usage: MODEL_DIR=checkpoints/geneval bash evaluation/geneval/run.sh IMAGE_DIR [evaluate_images.py options]
Environment: EVAL_PYTHON (python), RESULTS_DIR (required; unique per model/run), MODEL_CONFIG (optional).
IMAGE_DIR must contain numeric prompt directories with metadata.jsonl and samples/*.png.
Requires the research GenEval/MMDetection 2.x environment and Mask2Former checkpoint.
EOF
  exit 0
fi
IMAGE_DIR="$1"
shift
MODEL_DIR="${MODEL_DIR:-checkpoints/geneval}"
: "${RESULTS_DIR:?Set a model/run-specific RESULTS_DIR so results from different models are not mixed}"
mkdir -p "$RESULTS_DIR"
EXTRA_ARGS=()
if [[ -n "${MODEL_CONFIG:-}" ]]; then EXTRA_ARGS+=(--model-config "$MODEL_CONFIG"); fi
"${EVAL_PYTHON:-python}" "$SCRIPT_DIR/evaluate_images.py" "$IMAGE_DIR" \
  --outfile "$RESULTS_DIR/results.jsonl" --model-path "$MODEL_DIR" "${EXTRA_ARGS[@]}" "$@"
"${EVAL_PYTHON:-python}" "$SCRIPT_DIR/summary_scores.py" "$RESULTS_DIR/results.jsonl"
