# SynCount8K: A Synthetic Dataset for Count-Consistent Text-to-Image Generation

**Shuntaro Tokuda and Yusuke Matsui**<br>
The University of Tokyo · Data4VFM Workshop at WACV 2027

[Paper](https://openreview.net/pdf?id=S0jAFiU5BE) · [Project Page](https://lions4737.github.io/SynCount8K/)

![SDXL and SDXL fine-tuned on SynCount8K](docs/static/images/teaser.webp)

Training and image-generation code for SDXL, FLUX.2 Klein Base 9B, and Qwen-Image.

## Installation

Use Python 3.12 and a separate environment for each model. For SDXL:

```bash
git clone https://github.com/Lions4737/SynCount8K.git
cd SynCount8K
python3.12 -m venv .venv-sdxl
source .venv-sdxl/bin/activate
pip install -r requirements-training-sdxl.txt
```

For FLUX or Qwen, use [requirements-training-flux2.txt](requirements-training-flux2.txt) or [requirements-training-qwen.txt](requirements-training-qwen.txt). Authenticate with Hugging Face if required by the base model.

## Training

Run the corresponding command from the repository root in its model environment:

```bash
# SDXL
DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/sdxl bash scripts/train_sdxl.sh

# FLUX.2 Klein Base 9B
DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/flux2-klein bash scripts/train_flux2_klein.sh

# Qwen-Image
DATA_DIR=data/SynCount8K OUTPUT_DIR=outputs/qwen-image bash scripts/train_qwen_image.sh
```

For distributed Qwen launches, run `bash scripts/train_qwen_image.sh --help`.

## Image Generation

For SDXL with a trained LoRA adapter:

```bash
SYNCOUNT8K_MODEL_SOURCE=stabilityai/stable-diffusion-xl-base-1.0 \
SDXL_PROMPT_JSON=generation/prompts/generated_img_countgen_style_prompts_16k_idx.json \
SDXL_LORA_DIR=outputs/sdxl SDXL_OUTPUT_ROOT=outputs/sdxl-seen \
python generation/generate_SDXL_lora_synthesis_park_street_table.py
```

See [generation instructions](generation/README.md) for FLUX, Qwen, baselines, and zero-shot generation.

## Evaluation

See [evaluation instructions](evaluation/README.md) for benchmark setup and commands, and [evaluation prompts](evaluation/prompts/README.md) for the seen and zero-shot inputs.

## Citation

```bibtex
@inproceedings{tokuda2027syncount8k,
  title     = {SynCount8K: A Synthetic Dataset for Count-Consistent Text-to-Image Generation},
  author    = {Tokuda, Shuntaro and Matsui, Yusuke},
  booktitle = {Data4VFM Workshop at WACV},
  year      = {2027},
  url       = {https://openreview.net/pdf?id=S0jAFiU5BE}
}
```

## License

See [third-party notices](THIRD_PARTY_NOTICES.md) for component licenses and project-license status.
