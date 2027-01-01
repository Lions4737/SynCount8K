#!/usr/bin/env bash
# Portable form of the existing geneval/setup_geneval_eval_env.pbs package/build steps.
# Run inside the intended CUDA/PyTorch environment; this installs packages.
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: MMDET_ROOT=third_party/mmdetection-2x bash evaluation/geneval/setup_environment.sh
Environment: EVAL_PYTHON (python), MMCV_BUILD_DIR (outputs/build/geneval-mmcv-1.7.1).
Install the intended CUDA-enabled torch/torchvision and obtain the original MMDetection 2.x checkout first.
This follows the research job's package installation and C++17 MMCV patch; fresh GPU builds are unverified.
EOF
  exit 0
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVAL_PYTHON="${EVAL_PYTHON:-python}"
MMDET_ROOT="${MMDET_ROOT:-third_party/mmdetection-2x}"
MMCV_BUILD_DIR="${MMCV_BUILD_DIR:-outputs/build/geneval-mmcv-1.7.1}"
[[ -f "$MMDET_ROOT/setup.py" ]] || { echo "Missing MMDetection 2.x checkout at $MMDET_ROOT" >&2; exit 2; }
"$EVAL_PYTHON" -m pip install 'pip<26' 'setuptools<81' wheel openmim==0.3.7
"$EVAL_PYTHON" -m pip install 'numpy<2' diffusers transformers accelerate safetensors \
  pillow tqdm scipy pandas open-clip-torch clip-benchmark einops pytorch-lightning \
  'opencv-python-headless<5' mmengine
"$EVAL_PYTHON" -m pip install --no-deps mmdet==2.28.2
if "$EVAL_PYTHON" -c 'import mmcv; from mmcv.ops import get_compiler_version; print(mmcv.__version__, get_compiler_version())'; then
  echo "Reusing existing MMCV native operations"
else
  mkdir -p "$MMCV_BUILD_DIR"
  export MMCV_BUILD_DIR MMCV_WITH_OPS=1 FORCE_CUDA=1
  export MAX_JOBS="${MAX_JOBS:-32}"
  "$EVAL_PYTHON" -m pip download --no-binary=:all: --no-deps mmcv-full==1.7.1 -d "$MMCV_BUILD_DIR"
  tar -xf "$MMCV_BUILD_DIR/mmcv-full-1.7.1.tar.gz" -C "$MMCV_BUILD_DIR"
  "$EVAL_PYTHON" - <<'PY'
from pathlib import Path
import os
root = Path(os.environ["MMCV_BUILD_DIR"]) / "mmcv-full-1.7.1"
for path in root.rglob("*"):
    if path.is_file() and path.suffix in {".py", ".txt", ".cu", ".cpp", ".h", ".hpp"}:
        text = path.read_text(errors="ignore")
        patched = text.replace("-std=c++14", "-std=c++17")
        if patched != text:
            path.write_text(patched)
PY
  "$EVAL_PYTHON" -m pip install --no-build-isolation --no-deps "$MMCV_BUILD_DIR/mmcv-full-1.7.1"
fi
"$EVAL_PYTHON" -m pip install -v -e "$MMDET_ROOT"
"$EVAL_PYTHON" -c 'import torch, mmcv, mmdet; from mmdet.apis import init_detector, inference_detector; print(torch.__version__, mmcv.__version__, mmdet.__version__)'
echo "Install detector assets explicitly with: bash $SCRIPT_DIR/download_models.sh MODEL_DIR"
