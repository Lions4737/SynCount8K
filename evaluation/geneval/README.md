# GenEval

Run from the repository root in a separate CUDA/PyTorch environment with MMDetection 2.28.2 and MMCV-full 1.7.1.

## Setup

Provide an MMDetection 2.x checkout, then install dependencies and download the detector:

```bash
MMDET_ROOT=third_party/mmdetection-2x \
  bash evaluation/geneval/setup_environment.sh
bash evaluation/geneval/download_models.sh checkpoints/geneval
```

Color evaluation also requires OpenCLIP weights. Set `MODEL_CONFIG` if the Mask2Former configuration is outside the installed MMDetection tree.

## Run

Generate images in the model environment with the [SDXL](../../generation/generate_SDXL_geneval.py), [FLUX](../../generation/generate_FLUX2_geneval.py), or [Qwen](../../generation/generate_Qwen_Image_geneval.py) GenEval script. Inputs must follow `IMAGE_DIR/00000/metadata.jsonl` and `IMAGE_DIR/00000/samples/*.png`.

```bash
python evaluation/geneval/prepare_metadata.py --output-dir outputs/geneval/splits

MODEL_DIR=checkpoints/geneval RESULTS_DIR=outputs/geneval/sdxl-results \
  bash evaluation/geneval/run.sh outputs/geneval/sdxl-generated
```

Use a separate `RESULTS_DIR` for each run. Results are saved to `RESULTS_DIR/results.jsonl`, and the launcher prints the score summary.

Additional evaluator arguments can be appended to the command. Run `bash evaluation/geneval/run.sh --help` for options.
