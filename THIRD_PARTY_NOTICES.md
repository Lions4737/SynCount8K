# Third-party notices

## Training implementations

The research-named implementations under `training/`, including `train_text_to_image_lora_sdxl_fixed.py`, `train_text_to_image_lora_flux2_klein.py`, `train_dreambooth_lora_qwen_image_multigpu.py`, and the `official_diffusers/` files, retain the Hugging Face copyright notices and Apache License 2.0 headers from their sources. They are adapted from the Diffusers text-to-image / DreamBooth LoRA examples. The short `train_sdxl.py`, `train_flux2_klein.py`, and `train_qwen_image.py` files are compatibility launch aliases. A copy of Apache License 2.0 is included at [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

Release-preparation modifications include portable filenames and launch scripts, local-path cleanup, and opt-in external logging. The original upstream example commit has not been established; the Diffusers runtime commits are listed in the requirements and reproducibility notes. Retained headers and this notice do not establish a license for unrelated project files.

## Generation and evaluation dependencies

The native FLUX implementation under `generation/vendor/flux2/` preserves the local research source and its [Apache-2.0 license](generation/vendor/flux2/LICENSE.md). It is kept separate from the Diffusers LoRA implementation.

The GenEval scorer, summarizer, prompts, and relevant helpers under `evaluation/geneval/` retain their [MIT license](evaluation/geneval/LICENSE).

The copied CompBench/UniDet source under `evaluation/compbench/upstream/` is present for local release review. Its component headers are retained; some expert modules cite NVIDIA Source Code License-NC, and no root license was found in the supplied CompBench checkout. Redistribution review is still required before external publication of this subtree. See [the component notice](evaluation/compbench/NOTICE.md). This project does not relicense those files.

The CountGen timing drivers require the author's separately configured research checkout; its core implementation, model weights, and assets are not vendored. The local checkout's distribution license and differences from the public upstream must be established before considering a bundled core release. See [timing dependencies](evaluation/timing/README.md).

CountGD and quality-evaluation sources are pending transfer from the author's other PC. Their source/dependency/model notices must be preserved when they are added. No substitute evaluator is attributed to those methods here.

## Website

The existing project website retains its design and asset credits in [docs/website-credits.txt](docs/website-credits.txt), including the CSS and font licenses distributed under `docs/static/`.

## Base models, adapters, and data

Base models and their weights are not redistributed here. Their upstream terms and access requirements apply independently. The choice of project license for new scripts, prompt manifests, and any future LoRA artifacts is pending author review. Dataset distribution terms must follow the paper and be recorded in the separate dataset release. This preparation does not assign a new license to those artifacts or change any upstream terms.
