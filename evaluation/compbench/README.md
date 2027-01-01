# T2I-CompBench Numeracy

Run from the repository root in a configured UniDet/Detectron2 environment. Provide a complete T2I-CompBench checkout with detector weights, detection features, label metadata, and the spaCy `en_core_web_sm` model.

## Setup

```bash
python -m pip install -r evaluation/compbench/requirements.txt
```

## Run

Use images from the [CompBench generation scripts](../../generation/compbench/) under `outputs/compbench/model/samples/`, named `<prompt>_<integer id>.png`.

```bash
COMPBENCH_ROOT=third_party/T2I-CompBench \
  python evaluation/compbench/run_numeracy_eval_compat.py \
  --outpath outputs/compbench/model
```

Scores are saved to `outputs/compbench/model/annotation_num/score.txt`. Add `--dry-run` to inspect paths without loading the detector.

## 300-image Comparison

Use a dedicated preparation directory; this helper removes existing PNG entries there before rebuilding symlinks.

```bash
COMPBENCH_ROOT=third_party/T2I-CompBench \
COMPBENCH_EVAL_ROOT=outputs/compbench/eval_300 \
COMPBENCH_SDXL_SAMPLES=outputs/compbench/sdxl/samples \
COMPBENCH_LORA_SAMPLES=outputs/compbench/lora/samples \
  python evaluation/compbench/prepare_and_summarize_numeracy_300.py
```

Run the scorer on the prepared model directories, then rerun the helper to update `numeracy_300_comparison.csv`.

To include CountGen, set `COMPBENCH_COUNTGEN_OUTPUT_ROOT` to a directory with `part01/` through `part10/`, each containing its 30 original `*_seed_XXXXXX.png` outputs (seeds 42–341). CountGen is skipped when this variable is unset.

Third-party redistribution review is pending; see [NOTICE.md](NOTICE.md).
