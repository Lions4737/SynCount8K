#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SynCount8K release preparation: copied from the local multi-GPU research
# trainer; default tracking is disabled and stale HiDream naming is corrected.

# Release fixes: gather wrapped FSDP state on all ranks before LoRA export;
# preserve live model precision during Qwen checkpoints. See REPRODUCIBILITY.md.
# Install dependencies from the model-specific requirements-training file.

import argparse
import copy
import itertools
import json
import logging
import math
import os
import resource
import random
import shutil
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import transformers
from accelerate import Accelerator, DistributedType, init_empty_weights
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from peft import LoraConfig, prepare_model_for_kbit_training, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import crop
from tqdm.auto import tqdm
from transformers import Qwen2Tokenizer
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

import diffusers
from diffusers import (
    AutoencoderKLQwenImage,
    BitsAndBytesConfig,
    FlowMatchEulerDiscreteScheduler,
    QwenImagePipeline,
    QwenImageTransformer2DModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _collate_lora_metadata,
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
    offload_models,
)
from diffusers.utils import (
    check_min_version,
    convert_unet_state_dict_to_peft,
    is_wandb_available,
)
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import is_compiled_module


if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.39.0.dev0")

logger = get_logger(__name__)

QWEN_PROMPT_TEMPLATE_ENCODE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
QWEN_PROMPT_TEMPLATE_ENCODE_START_IDX = 34
QWEN_TOKENIZER_MAX_LENGTH = 1024

if is_torch_npu_available():
    torch.npu.config.allow_internal_format = False


def module_has_meta_tensors(module: torch.nn.Module) -> bool:
    for param in module.parameters():
        if getattr(param, "is_meta", False):
            return True
    for buffer in module.buffers():
        if getattr(buffer, "is_meta", False):
            return True
    return False


def log_host_memory(logger, accelerator, message: str):
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    logger.info("[RANK %s] %s | host_maxrss_kb=%s", accelerator.process_index, message, rss_kb)
    print(f"[BOOT][rank={accelerator.process_index}] {message} host_maxrss_kb={rss_kb}", flush=True)


def load_prompt_cache_memmap(output_dir: str):
    meta_path = os.path.join(output_dir, "prompt_cache_meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r") as f:
        meta = json.load(f)
    prompt_embeds = np.load(meta["embed_path"], mmap_mode="r")
    prompt_embeds_mask = np.load(meta["mask_path"], mmap_mode="r")
    return prompt_embeds, prompt_embeds_mask


def save_model_card(
    repo_id: str,
    images=None,
    base_model: str = None,
    instance_prompt=None,
    validation_prompt=None,
    repo_folder=None,
):
    widget_dict = []
    if images is not None:
        for i, image in enumerate(images):
            image.save(os.path.join(repo_folder, f"image_{i}.png"))
            widget_dict.append(
                {"text": validation_prompt if validation_prompt else " ", "output": {"url": f"image_{i}.png"}}
            )

    model_description = f"""
# Qwen-Image LoRA - {repo_id}

<Gallery />

## Model description

These are {repo_id} DreamBooth LoRA weights for {base_model}.

The weights were trained using [DreamBooth](https://dreambooth.github.io/) with the [Qwen Image diffusers trainer](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_qwen.md).

## Trigger words

You should use `{instance_prompt}` to trigger the image generation.

## Download model

[Download the *.safetensors LoRA]({repo_id}/tree/main) in the Files & versions tab.

## Use it with the [🧨 diffusers library](https://github.com/huggingface/diffusers)

```py
    >>> import torch
    >>> from diffusers import QwenImagePipeline

    >>> pipe = QwenImagePipeline.from_pretrained(
    ...     "Qwen/Qwen-Image",
    ...     torch_dtype=torch.bfloat16,
    ... )
    >>> pipe.enable_model_cpu_offload()
    >>> pipe.load_lora_weights(f"{repo_id}")
    >>> image = pipe(f"{instance_prompt}").images[0]


```

For more details, including weighting, merging and fusing LoRAs, check the [documentation on loading LoRAs in diffusers](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters)
"""
    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        base_model=base_model,
        prompt=instance_prompt,
        model_description=model_description,
        widget=widget_dict,
    )
    tags = [
        "text-to-image",
        "diffusers-training",
        "diffusers",
        "lora",
        "qwen-image",
        "qwen-image-diffusers",
        "template:sd-lora",
    ]

    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


def log_validation(
    pipeline,
    args,
    accelerator,
    pipeline_args,
    epoch,
    torch_dtype,
    is_final_validation=False,
):
    args.num_validation_images = args.num_validation_images if args.num_validation_images else 1
    logger.info(
        f"Running validation... \n Generating {args.num_validation_images} images with prompt:"
        f" {args.validation_prompt}."
    )
    pipeline = pipeline.to(accelerator.device, dtype=torch_dtype)
    pipeline.set_progress_bar_config(disable=True)

    # run inference
    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
    autocast_ctx = torch.autocast(accelerator.device.type) if not is_final_validation else nullcontext()

    images = []
    for _ in range(args.num_validation_images):
        with autocast_ctx:
            image = pipeline(
                prompt_embeds=pipeline_args["prompt_embeds"],
                prompt_embeds_mask=pipeline_args["prompt_embeds_mask"],
                generator=generator,
            ).images[0]
            images.append(image)

    for tracker in accelerator.trackers:
        phase_name = "test" if is_final_validation else "validation"
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, epoch, dataformats="NHWC")
        if tracker.name == "wandb":
            tracker.log(
                {
                    phase_name: [
                        wandb.Image(image, caption=f"{i}: {args.validation_prompt}") for i, image in enumerate(images)
                    ]
                }
            )

    del pipeline
    free_memory()

    return images


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--bnb_quantization_config_path",
        type=str,
        default=None,
        help="Quantization config in a JSON file that will be used to define the bitsandbytes quant config of the DiT.",
    )
    parser.add_argument(
        "--transformer_device_map",
        type=str,
        default=None,
        help="Optional device_map strategy for the transformer. Use values like `balanced` to shard across visible GPUs in a single process.",
    )
    parser.add_argument(
        "--transformer_max_memory_per_gpu_gb",
        type=int,
        default=None,
        help="Optional per-GPU memory cap in GiB passed to diffusers when `--transformer_device_map` is set.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) containing the training data of instance images (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        help=("A folder containing the training data. "),
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )

    parser.add_argument(
        "--image_column",
        type=str,
        default="image",
        help="The column of the dataset containing the target image. By "
        "default, the standard Image Dataset maps out 'file_name' "
        "to 'image'.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing the instance prompt for each image. Defaults to `text`.",
    )

    parser.add_argument("--repeats", type=int, default=1, help="How many times to repeat the training data.")

    parser.add_argument(
        "--class_data_dir",
        type=str,
        default=None,
        required=False,
        help="A folder containing the training data of class images.",
    )
    parser.add_argument(
        "--instance_prompt",
        type=str,
        default=None,
        required=False,
        help="Fallback prompt used only when per-image captions are unavailable or empty.",
    )
    parser.add_argument(
        "--class_prompt",
        type=str,
        default=None,
        help="The prompt to specify images in the same class as provided instance images.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="Maximum sequence length to use with the Qwen2.5 VL as text encoder.",
    )

    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during validation to verify that the model is learning.",
    )

    parser.add_argument(
        "--skip_final_inference",
        default=False,
        action="store_true",
        help="Whether to skip the final inference step with loaded lora weights upon training completion. This will run intermediate validation inference if `validation_prompt` is provided. Specify to reduce memory.",
    )

    parser.add_argument(
        "--final_validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during a final validation to verify that the model is learning. Ignored if `--validation_prompt` is provided.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=50,
        help=(
            "Run dreambooth validation every X epochs. Dreambooth validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`."
        ),
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=4,
        help="LoRA alpha to be used for additional scaling.",
    )
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="Dropout probability for LoRA layers")

    parser.add_argument(
        "--with_prior_preservation",
        default=False,
        action="store_true",
        help="Flag to add prior preservation loss.",
    )
    parser.add_argument("--prior_loss_weight", type=float, default=1.0, help="The weight of prior preservation loss.")
    parser.add_argument(
        "--num_class_images",
        type=int,
        default=100,
        help=(
            "Minimal class images for prior preservation loss. If there are not enough images already present in"
            " class_data_dir, additional images will be sampled with class_prompt."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="qwen-image-lora",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--sample_batch_size", type=int, default=4, help="Batch size (per device) for sampling images."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        help=('The optimizer type to use. Choose between ["AdamW", "prodigy"]'),
    )

    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Whether or not to use 8-bit Adam from bitsandbytes. Ignored if optimizer is not set to AdamW",
    )

    parser.add_argument(
        "--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam and Prodigy optimizers."
    )
    parser.add_argument(
        "--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam and Prodigy optimizers."
    )
    parser.add_argument(
        "--prodigy_beta3",
        type=float,
        default=None,
        help="coefficients for computing the Prodigy stepsize using running averages. If set to None, "
        "uses the value of square root of beta2. Ignored if optimizer is adamW",
    )
    parser.add_argument("--prodigy_decouple", type=bool, default=True, help="Use AdamW style decoupled weight decay")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-04, help="Weight decay to use for unet params")
    parser.add_argument(
        "--lora_layers",
        type=str,
        default=None,
        help=(
            'The transformer modules to apply LoRA training on. Please specify the layers in a comma separated. E.g. - "to_k,to_q,to_v" will result in lora training of attention layers only'
        ),
    )

    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for the Adam optimizer and Prodigy optimizers.",
    )

    parser.add_argument(
        "--prodigy_use_bias_correction",
        type=bool,
        default=True,
        help="Turn on Adam's bias correction. True by default. Ignored if optimizer is adamW",
    )
    parser.add_argument(
        "--prodigy_safeguard_warmup",
        type=bool,
        default=True,
        help="Remove lr from the denominator of D estimate to avoid issues during warm-up stage. True by default. "
        "Ignored if optimizer is adamW",
    )
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--cache_latents",
        action="store_true",
        default=False,
        help="Cache the VAE latents",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help=(
            'The integration to report results and logs to. Use `"none"` (default) to disable tracking. Supported platforms are `"tensorboard"`'
            ', `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--upcast_before_saving",
        action="store_true",
        default=False,
        help=(
            "Whether to upcast the trained transformer layers to float32 before saving (at the end of training). "
            "Defaults to precision dtype used for training to save memory"
        ),
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Whether to offload the VAE and the text encoder to CPU when they are not used.",
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.dataset_name is None and args.instance_data_dir is None:
        raise ValueError("Specify either `--dataset_name` or `--instance_data_dir`")

    if args.dataset_name is not None and args.instance_data_dir is not None:
        raise ValueError("Specify only one of `--dataset_name` or `--instance_data_dir`")

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.with_prior_preservation:
        raise ValueError(
            "This local Qwen-Image trainer disables prior preservation. "
            "Run without --with_prior_preservation and without class-image arguments."
        )

    if args.class_data_dir is not None:
        warnings.warn("Ignoring --class_data_dir because prior preservation is disabled in this local trainer.")
    if args.class_prompt is not None:
        warnings.warn("Ignoring --class_prompt because prior preservation is disabled in this local trainer.")
    if args.num_class_images != 100:
        warnings.warn("Ignoring --num_class_images because prior preservation is disabled in this local trainer.")

    if args.instance_prompt is None and args.caption_column is None:
        raise ValueError("Specify either --caption_column for per-image captions or --instance_prompt as a fallback.")

    if args.report_to == "none":
        args.report_to = None

    return args


class DreamBoothDataset(Dataset):
    """
    A dataset to prepare the instance and class images with the prompts for fine-tuning the model.
    It pre-processes the images.
    """

    def __init__(
        self,
        instance_data_root,
        instance_prompt,
        class_prompt,
        class_data_root=None,
        class_num=None,
        size=1024,
        repeats=1,
        center_crop=False,
    ):
        self.size = size
        self.center_crop = center_crop
        self.instance_prompt = instance_prompt
        self.custom_instance_prompts = None
        self.class_prompt = class_prompt
        self.instance_data_root = None
        self.instance_dataset = None
        self.instance_image_column = None
        self.instance_image_refs = []

        # If --dataset_name is provided or a metadata.jsonl exists in --instance_data_dir,
        # load through `datasets` so that image-level captions can be used.
        metadata_path = None if instance_data_root is None else Path(instance_data_root) / "metadata.jsonl"
        should_use_datasets = args.dataset_name is not None or metadata_path.exists()
        if should_use_datasets:
            try:
                from datasets import load_dataset
            except ImportError:
                raise ImportError(
                    "You are trying to load your data using the datasets library. If you wish to train using custom "
                    "captions please install the datasets library: `pip install datasets`."
                )
            if args.dataset_name is not None:
                dataset = load_dataset(
                    args.dataset_name,
                    args.dataset_config_name,
                    cache_dir=args.cache_dir,
                )
            else:
                dataset = load_dataset(
                    "imagefolder",
                    data_dir=str(instance_data_root),
                    cache_dir=args.cache_dir,
                )
            self.instance_dataset = dataset["train"]
            # Preprocessing the datasets.
            column_names = self.instance_dataset.column_names

            # 6. Get the column names for input/target.
            if args.image_column is None:
                image_column = column_names[0]
                logger.info(f"image column defaulting to {image_column}")
            else:
                image_column = args.image_column
                if image_column not in column_names:
                    raise ValueError(
                        f"`--image_column` value '{args.image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
                    )
            self.instance_image_column = image_column

            if args.caption_column not in column_names:
                if args.instance_prompt is None:
                    raise ValueError(
                        f"`--caption_column` value '{args.caption_column}' not found in dataset columns. "
                        f"Dataset columns are: {', '.join(column_names)}"
                    )
                logger.warning(
                    "`--caption_column=%s` not found in dataset columns (%s). Falling back to --instance_prompt.",
                    args.caption_column,
                    ", ".join(column_names),
                )
                self.custom_instance_prompts = None
            else:
                custom_instance_prompts = self.instance_dataset[args.caption_column]
                self.custom_instance_prompts = []
                for caption in custom_instance_prompts:
                    self.custom_instance_prompts.extend(itertools.repeat(caption, repeats))
            num_source_images = len(self.instance_dataset)
        else:
            self.instance_data_root = Path(instance_data_root)
            if not self.instance_data_root.exists():
                raise ValueError("Instance images root doesn't exists.")

            self.instance_image_refs = sorted(
                path for path in self.instance_data_root.iterdir() if path.is_file() and path.name != "metadata.jsonl"
            )
            self.custom_instance_prompts = None
            if args.instance_prompt is None:
                raise ValueError(
                    "When using --instance_data_dir without metadata.jsonl, you must provide --instance_prompt. "
                    "For per-image captions, add metadata.jsonl and keep --caption_column=text."
                )
            num_source_images = len(self.instance_image_refs)

        self.instance_image_indices = list(range(num_source_images)) * repeats
        self.num_instance_images = len(self.instance_image_indices)
        self._length = self.num_instance_images

        if class_data_root is not None:
            self.class_data_root = Path(class_data_root)
            self.class_data_root.mkdir(parents=True, exist_ok=True)
            self.class_images_path = list(self.class_data_root.iterdir())
            if class_num is not None:
                self.num_class_images = min(len(self.class_images_path), class_num)
            else:
                self.num_class_images = len(self.class_images_path)
            self._length = max(self.num_class_images, self.num_instance_images)
        else:
            self.class_data_root = None

        self.image_transforms = transforms.Compose(
            [
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def _transform_image(self, image: Image.Image) -> torch.Tensor:
        image = exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = transforms.Resize(self.size, interpolation=transforms.InterpolationMode.BILINEAR)(image)
        if args.random_flip and random.random() < 0.5:
            image = transforms.RandomHorizontalFlip(p=1.0)(image)
        if self.center_crop:
            image = transforms.CenterCrop(self.size)(image)
        else:
            y1, x1, h, w = transforms.RandomCrop.get_params(image, (self.size, self.size))
            image = crop(image, y1, x1, h, w)
        image = transforms.ToTensor()(image)
        image = transforms.Normalize([0.5], [0.5])(image)
        return image

    def _load_instance_image(self, source_index: int) -> Image.Image:
        if self.instance_dataset is not None:
            return self.instance_dataset[source_index][self.instance_image_column]
        with Image.open(self.instance_image_refs[source_index]) as image:
            return image.copy()

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        example = {}
        source_index = self.instance_image_indices[index % self.num_instance_images]
        instance_image = self._load_instance_image(source_index)
        example["instance_images"] = self._transform_image(instance_image)
        example["instance_index"] = index % self.num_instance_images

        if self.custom_instance_prompts:
            caption = self.custom_instance_prompts[index % self.num_instance_images]
            if caption:
                example["instance_prompt"] = caption
            else:
                example["instance_prompt"] = self.instance_prompt

        else:
            example["instance_prompt"] = self.instance_prompt

        if self.class_data_root:
            class_image = Image.open(self.class_images_path[index % self.num_class_images])
            class_image = exif_transpose(class_image)

            if not class_image.mode == "RGB":
                class_image = class_image.convert("RGB")
            example["class_images"] = self.image_transforms(class_image)
            example["class_prompt"] = self.class_prompt

        return example


def collate_fn(examples, with_prior_preservation=False):
    pixel_values = [example["instance_images"] for example in examples]
    prompts = [example["instance_prompt"] for example in examples]
    instance_indices = [example["instance_index"] for example in examples]

    # Concat class and instance examples for prior preservation.
    # We do this to avoid doing two forward passes.
    if with_prior_preservation:
        pixel_values += [example["class_images"] for example in examples]
        prompts += [example["class_prompt"] for example in examples]

    pixel_values = torch.stack(pixel_values)
    # Qwen expects a `num_frames` dimension too.
    if pixel_values.ndim == 4:
        pixel_values = pixel_values.unsqueeze(2)
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    batch = {"pixel_values": pixel_values, "prompts": prompts, "instance_indices": torch.tensor(instance_indices)}
    return batch


class PromptDataset(Dataset):
    "A simple dataset to prepare the prompts to generate class images on multiple GPUs."

    def __init__(self, prompt, num_samples):
        self.prompt = prompt
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        example = {}
        example["prompt"] = self.prompt
        example["index"] = index
        return example


# These helpers only matter for prior preservation, where instance and class prompt
# embedding batches are concatenated and may not share the same mask/sequence length.
def _materialize_prompt_embedding_mask(
    prompt_embeds: torch.Tensor, prompt_embeds_mask: torch.Tensor | None
) -> torch.Tensor:
    """Return a dense mask tensor for a prompt embedding batch."""
    batch_size, seq_len = prompt_embeds.shape[:2]

    if prompt_embeds_mask is None:
        return torch.ones((batch_size, seq_len), dtype=torch.long, device=prompt_embeds.device)

    if prompt_embeds_mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"`prompt_embeds_mask` shape {prompt_embeds_mask.shape} must match prompt embeddings shape "
            f"({batch_size}, {seq_len})."
        )

    return prompt_embeds_mask.to(device=prompt_embeds.device)


def _pad_prompt_embedding_pair(
    prompt_embeds: torch.Tensor, prompt_embeds_mask: torch.Tensor | None, target_seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad one prompt embedding batch and its mask to a shared sequence length."""
    prompt_embeds_mask = _materialize_prompt_embedding_mask(prompt_embeds, prompt_embeds_mask)
    pad_width = target_seq_len - prompt_embeds.shape[1]

    if pad_width <= 0:
        return prompt_embeds, prompt_embeds_mask

    prompt_embeds = torch.cat(
        [prompt_embeds, prompt_embeds.new_zeros(prompt_embeds.shape[0], pad_width, prompt_embeds.shape[2])], dim=1
    )
    prompt_embeds_mask = torch.cat(
        [prompt_embeds_mask, prompt_embeds_mask.new_zeros(prompt_embeds_mask.shape[0], pad_width)], dim=1
    )

    return prompt_embeds, prompt_embeds_mask


def concat_prompt_embedding_batches(
    *prompt_embedding_pairs: tuple[torch.Tensor, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Concatenate prompt embedding batches while handling missing masks and length mismatches."""
    if not prompt_embedding_pairs:
        raise ValueError("At least one prompt embedding pair must be provided.")

    target_seq_len = max(prompt_embeds.shape[1] for prompt_embeds, _ in prompt_embedding_pairs)
    padded_pairs = [
        _pad_prompt_embedding_pair(prompt_embeds, prompt_embeds_mask, target_seq_len)
        for prompt_embeds, prompt_embeds_mask in prompt_embedding_pairs
    ]

    merged_prompt_embeds = torch.cat([prompt_embeds for prompt_embeds, _ in padded_pairs], dim=0)
    merged_mask = torch.cat([prompt_embeds_mask for _, prompt_embeds_mask in padded_pairs], dim=0)

    if merged_mask.all():
        return merged_prompt_embeds, None

    return merged_prompt_embeds, merged_mask


def extract_masked_hidden(hidden_states: torch.Tensor, mask: torch.Tensor):
    bool_mask = mask.bool()
    valid_lengths = bool_mask.sum(dim=1)
    selected = hidden_states[bool_mask]
    return torch.split(selected, valid_lengths.tolist(), dim=0)


def compute_qwen_prompt_embeddings(
    prompt: str | list[str],
    tokenizer: Qwen2Tokenizer,
    text_encoder: Qwen2_5_VLTextModel,
    device: torch.device,
    dtype: torch.dtype,
    max_sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    prompt = [prompt] if isinstance(prompt, str) else prompt
    txt = [QWEN_PROMPT_TEMPLATE_ENCODE.format(item) for item in prompt]
    drop_idx = QWEN_PROMPT_TEMPLATE_ENCODE_START_IDX

    txt_tokens = tokenizer(
        txt,
        max_length=QWEN_TOKENIZER_MAX_LENGTH + drop_idx,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    encoder_hidden_states = text_encoder(
        input_ids=txt_tokens.input_ids,
        attention_mask=txt_tokens.attention_mask,
        output_hidden_states=True,
    )
    hidden_states = encoder_hidden_states.hidden_states[-1]
    split_hidden_states = extract_masked_hidden(hidden_states, txt_tokens.attention_mask)
    split_hidden_states = [hidden[drop_idx:] for hidden in split_hidden_states]
    attn_mask_list = [torch.ones(hidden.size(0), dtype=torch.long, device=hidden.device) for hidden in split_hidden_states]
    seq_len = max_sequence_length

    prompt_embeds = torch.stack(
        [
            torch.cat([hidden[:seq_len], hidden.new_zeros(seq_len - min(hidden.size(0), seq_len), hidden.size(1))])
            if hidden.size(0) < seq_len
            else hidden[:seq_len]
            for hidden in split_hidden_states
        ]
    )
    prompt_embeds_mask = torch.stack(
        [
            torch.cat([mask[:seq_len], mask.new_zeros(seq_len - min(mask.size(0), seq_len))])
            if mask.size(0) < seq_len
            else mask[:seq_len]
            for mask in attn_mask_list
        ]
    )

    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
    if prompt_embeds_mask.all():
        prompt_embeds_mask = None

    return prompt_embeds, prompt_embeds_mask


def main(args):
    if args.validation_prompt == "":
        args.validation_prompt = None
    if args.final_validation_prompt == "":
        args.final_validation_prompt = None
    print(
        f"[BOOT] pid={os.getpid()} rank_env={os.environ.get('RANK')} local_rank_env={os.environ.get('LOCAL_RANK')} world_size={os.environ.get('WORLD_SIZE')}",
        flush=True,
    )
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `hf auth login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )
    print(
        f"[BOOT] accelerator_initialized rank={accelerator.process_index} distributed_type={accelerator.distributed_type} device={accelerator.device}",
        flush=True,
    )
    if accelerator.distributed_type == DistributedType.FSDP and accelerator.num_processes > 1 and args.offload:
        if accelerator.is_main_process:
            logger.warning(
                "Disabling `--offload` for multi-process FSDP so text encoder and VAE do not stay duplicated in CPU RAM."
            )
        args.offload = False

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Generate class images if prior preservation is enabled.
    if args.with_prior_preservation:
        class_images_dir = Path(args.class_data_dir)
        if not class_images_dir.exists():
            class_images_dir.mkdir(parents=True)
        cur_class_images = len(list(class_images_dir.iterdir()))

        if cur_class_images < args.num_class_images:
            pipeline = QwenImagePipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                torch_dtype=torch.bfloat16 if args.mixed_precision == "bf16" else torch.float16,
                revision=args.revision,
                variant=args.variant,
            )
            pipeline.set_progress_bar_config(disable=True)

            num_new_images = args.num_class_images - cur_class_images
            logger.info(f"Number of class images to sample: {num_new_images}.")

            sample_dataset = PromptDataset(args.class_prompt, num_new_images)
            sample_dataloader = torch.utils.data.DataLoader(sample_dataset, batch_size=args.sample_batch_size)

            sample_dataloader = accelerator.prepare(sample_dataloader)
            pipeline.to(accelerator.device)

            for example in tqdm(
                sample_dataloader, desc="Generating class images", disable=not accelerator.is_local_main_process
            ):
                images = pipeline(example["prompt"]).images

                for i, image in enumerate(images):
                    hash_image = insecure_hashlib.sha1(image.tobytes()).hexdigest()
                    image_filename = class_images_dir / f"{example['index'][i] + cur_class_images}-{hash_image}.jpg"
                    image.save(image_filename)

            pipeline.to("cpu")
            del pipeline
            free_memory()

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name,
                exist_ok=True,
            ).repo_id

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Load scheduler and model configs. We defer VAE weight loading unless it is
    # needed before training to reduce host RAM during distributed bootstrap.
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler", revision=args.revision, shift=3.0
    )
    vae_config = AutoencoderKLQwenImage.load_config(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
    )
    vae = None
    vae_scale_factor = 2 ** len(vae_config["temperal_downsample"])
    latents_mean = (
        torch.tensor(vae_config["latents_mean"]).view(1, vae_config["z_dim"], 1, 1, 1).to(accelerator.device)
    )
    latents_std = (
        1.0 / torch.tensor(vae_config["latents_std"]).view(1, vae_config["z_dim"], 1, 1, 1).to(accelerator.device)
    )
    prompt_cache_file = os.path.join(args.output_dir, "prompt_cache.pt")
    prompt_cache_memmap = load_prompt_cache_memmap(args.output_dir)
    is_multi_process_fsdp = accelerator.distributed_type == DistributedType.FSDP and accelerator.num_processes > 1
    use_rank0_only_prompt_cache = (
        is_multi_process_fsdp
        and not args.with_prior_preservation
        and not args.validation_prompt
        and args.instance_data_dir is not None
        and (Path(args.instance_data_dir) / "metadata.jsonl").exists()
    )
    use_existing_prompt_cache = use_rank0_only_prompt_cache and (
        prompt_cache_memmap is not None or os.path.exists(prompt_cache_file)
    )
    need_runtime_text_embeddings = (
        args.with_prior_preservation or bool(args.validation_prompt) or not use_existing_prompt_cache
    )
    tokenizer = None
    if need_runtime_text_embeddings:
        tokenizer = Qwen2Tokenizer.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="tokenizer",
            revision=args.revision,
        )
    if use_existing_prompt_cache:
        print(f"[BOOT] rank={accelerator.process_index} using existing prompt cache {prompt_cache_file}", flush=True)
        text_encoder = None
    elif use_rank0_only_prompt_cache and not accelerator.is_main_process:
        print(f"[BOOT] rank={accelerator.process_index} skipping text encoder load", flush=True)
        text_encoder = None
        logger.info(
            "[RANK %s] Skipping text encoder load. Prompt embeddings will be precomputed on rank0.",
            accelerator.process_index,
        )
    else:
        text_encoder_config = Qwen2_5_VLTextConfig.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="text_encoder",
            revision=args.revision,
        )
        text_encoder = Qwen2_5_VLTextModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="text_encoder",
            revision=args.revision,
            config=text_encoder_config,
            torch_dtype=weight_dtype,
            low_cpu_mem_usage=True,
        )
    quantization_config = None
    if args.bnb_quantization_config_path is not None:
        with open(args.bnb_quantization_config_path, "r") as f:
            config_kwargs = json.load(f)
            if "load_in_4bit" in config_kwargs and config_kwargs["load_in_4bit"]:
                config_kwargs["bnb_4bit_compute_dtype"] = weight_dtype
        quantization_config = BitsAndBytesConfig(**config_kwargs)
    if is_multi_process_fsdp and quantization_config is not None:
        if accelerator.is_main_process:
            logger.warning(
                "Disabling transformer bitsandbytes quantization for multi-process FSDP. "
                "Rank0-only full-weight loading and FSDP state sync require identical module structure across ranks."
            )
        quantization_config = None

    transformer_device_map = {"": accelerator.device}
    transformer_max_memory = None
    if args.transformer_device_map is not None:
        visible_gpu_count = torch.cuda.device_count()
        if visible_gpu_count < 2:
            logger.warning(
                "Requested transformer model parallelism with `--transformer_device_map=%s`, but only %s GPU is visible. Falling back to single-device load.",
                args.transformer_device_map,
                visible_gpu_count,
            )
        else:
            transformer_device_map = args.transformer_device_map
            if args.transformer_max_memory_per_gpu_gb is not None:
                transformer_max_memory = {
                    gpu_idx: f"{args.transformer_max_memory_per_gpu_gb}GiB" for gpu_idx in range(visible_gpu_count)
                }
            logger.info(
                "Loading transformer with device_map=%s across %s visible GPUs%s",
                transformer_device_map,
                visible_gpu_count,
                f", max_memory={transformer_max_memory}" if transformer_max_memory is not None else "",
            )

    rank0_only_transformer_loading = False
    if rank0_only_transformer_loading:
        transformer_device_map = None
        transformer_max_memory = None
    if rank0_only_transformer_loading and not accelerator.is_main_process:
        print(f"[BOOT] rank={accelerator.process_index} loading transformer config for meta init", flush=True)
        transformer_config = QwenImageTransformer2DModel.load_config(
            args.pretrained_model_name_or_path,
            subfolder="transformer",
            revision=args.revision,
        )
        print(f"[BOOT] rank={accelerator.process_index} instantiating transformer on meta", flush=True)
        with init_empty_weights(include_buffers=True):
            transformer = QwenImageTransformer2DModel.from_config(transformer_config)
        print(f"[BOOT] rank={accelerator.process_index} transformer meta init complete", flush=True)
        logger.info(
            "[RANK %s] Instantiated transformer on meta device and will rely on FSDP sync_module_states.",
            accelerator.process_index,
        )
    else:
        if rank0_only_transformer_loading:
            logger.info(
                "[RANK %s] Loading transformer weights on CPU for FSDP sync_module_states broadcast.",
                accelerator.process_index,
            )
        transformer = QwenImageTransformer2DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="transformer",
            revision=args.revision,
            variant=args.variant,
            quantization_config=quantization_config,
            torch_dtype=weight_dtype,
            low_cpu_mem_usage=True,
            device_map=transformer_device_map,
            max_memory=transformer_max_memory,
            offload_state_dict=True,
            use_safetensors=True,
        )
    if quantization_config is not None:
        transformer = prepare_model_for_kbit_training(transformer, use_gradient_checkpointing=False)
    log_host_memory(logger, accelerator, "Transformer load/prepare complete")

    def load_vae_model():
        vae_model = AutoencoderKLQwenImage.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="vae",
            revision=args.revision,
            variant=args.variant,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        vae_model.requires_grad_(False)
        vae_model.to(**to_kwargs)
        return vae_model

    # We only train the additional adapter LoRA layers
    transformer.requires_grad_(False)
    if text_encoder is not None:
        text_encoder.requires_grad_(False)

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    to_kwargs = {"dtype": weight_dtype, "device": accelerator.device} if not args.offload else {"dtype": weight_dtype}
    if text_encoder is not None:
        text_encoder.to(**to_kwargs)
    # we never offload the transformer to CPU, so we can just use the accelerator device
    transformer_to_kwargs = (
        {"device": accelerator.device}
        if quantization_config is not None
        else {"device": accelerator.device, "dtype": weight_dtype}
    )
    if (
        not rank0_only_transformer_loading
        and not getattr(transformer, "hf_device_map", None)
        and not module_has_meta_tensors(transformer)
    ):
        transformer.to(**transformer_to_kwargs)

    transformer_hf_device_map = getattr(transformer, "hf_device_map", None)
    use_transformer_model_parallel = False
    if transformer_hf_device_map:
        mapped_devices = {str(device) for device in transformer_hf_device_map.values()}
        use_transformer_model_parallel = len(mapped_devices) > 1
        logger.info("Transformer hf_device_map=%s", transformer_hf_device_map)

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    log_host_memory(logger, accelerator, "Gradient checkpointing configured")

    if args.lora_layers is not None:
        target_modules = [layer.strip() for layer in args.lora_layers.split(",")]
    else:
        target_modules = ["to_k", "to_q", "to_v", "to_out.0"]

    # now we will add new LoRA weights the transformer layers
    transformer_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    transformer.add_adapter(transformer_lora_config)
    log_host_memory(logger, accelerator, "LoRA adapter attached")

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    def save_lora_checkpoint(save_directory: str, step: int | None = None):
        # FSDP state collection is collective: every rank must enter this
        # function, including the final save. Gather before unwrapping so
        # Accelerate can materialize the complete state on rank zero.
        accelerator.wait_for_everyone()
        full_state_dict = (
            accelerator.get_state_dict(transformer)
            if accelerator.distributed_type == DistributedType.FSDP
            else None
        )

        if accelerator.is_main_process:
            transformer_to_save = unwrap_model(transformer)
            transformer_lora_layers = get_peft_model_state_dict(
                transformer_to_save, state_dict=full_state_dict
            )
            save_dtype = torch.float32 if args.upcast_before_saving else weight_dtype
            # Cast only the exported tensors. Calling model.to(...) here
            # would change the live training model at every checkpoint.
            transformer_lora_layers = {
                key: value.detach().to(device="cpu", dtype=save_dtype).contiguous()
                for key, value in transformer_lora_layers.items()
            }
            modules_to_save = {"transformer": transformer_to_save}
            os.makedirs(save_directory, exist_ok=True)
            QwenImagePipeline.save_lora_weights(
                save_directory=save_directory,
                transformer_lora_layers=transformer_lora_layers,
                **_collate_lora_metadata(modules_to_save),
            )

            if step is not None:
                with open(os.path.join(save_directory, "training_state.json"), "w") as f:
                    json.dump({"global_step": step}, f)

        del full_state_dict
        accelerator.wait_for_everyone()

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    def save_model_hook(models, weights, output_dir):
        if accelerator.distributed_type == DistributedType.FSDP:
            # Native Accelerate FSDP checkpoints already gather/shard state;
            # this hook is only for the unsharded custom LoRA serialization.
            return
        if accelerator.is_main_process:
            transformer_lora_layers_to_save = None
            modules_to_save = {}

            for model in models:
                if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                    model = unwrap_model(model)
                    transformer_lora_layers_to_save = get_peft_model_state_dict(model)
                    modules_to_save["transformer"] = model
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")

                # make sure to pop weight so that corresponding model is not saved again
                if weights:
                    weights.pop()

            QwenImagePipeline.save_lora_weights(
                output_dir,
                transformer_lora_layers=transformer_lora_layers_to_save,
                **_collate_lora_metadata(modules_to_save),
            )

    def load_model_hook(models, input_dir):
        if accelerator.distributed_type == DistributedType.FSDP:
            return
        transformer_ = None

        if not accelerator.distributed_type == DistributedType.DEEPSPEED:
            while len(models) > 0:
                model = models.pop()

                if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                    model = unwrap_model(model)
                    transformer_ = model
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")
        else:
            transformer_ = QwenImageTransformer2DModel.from_pretrained(
                args.pretrained_model_name_or_path, subfolder="transformer"
            )
            transformer_.add_adapter(transformer_lora_config)

        lora_state_dict = QwenImagePipeline.lora_state_dict(input_dir)

        transformer_state_dict = {
            f"{k.replace('transformer.', '')}": v for k, v in lora_state_dict.items() if k.startswith("transformer.")
        }
        transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
        incompatible_keys = set_peft_model_state_dict(transformer_, transformer_state_dict, adapter_name="default")
        if incompatible_keys is not None:
            # check only for unexpected keys
            unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
            if unexpected_keys:
                logger.warning(
                    f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                    f" {unexpected_keys}. "
                )

        # Make sure the trainable params are in float32. This is again needed since the base models
        # are in `weight_dtype`. More details:
        # https://github.com/huggingface/diffusers/pull/6514#discussion_r1449796804
        if args.mixed_precision == "fp16":
            models = [transformer_]
            # only upcast trainable parameters (LoRA) into fp32
            cast_training_params(models)

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        models = [transformer]
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(models, dtype=torch.float32)

    transformer_lora_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    log_host_memory(logger, accelerator, f"Collected trainable params count={len(transformer_lora_parameters)}")

    # Optimization parameters
    transformer_parameters_with_lr = {"params": transformer_lora_parameters, "lr": args.learning_rate}
    params_to_optimize = [transformer_parameters_with_lr]

    # Optimizer creation
    if not (args.optimizer.lower() == "prodigy" or args.optimizer.lower() == "adamw"):
        logger.warning(
            f"Unsupported choice of optimizer: {args.optimizer}.Supported optimizers include [adamW, prodigy]."
            "Defaulting to adamW"
        )
        args.optimizer = "adamw"

    if args.use_8bit_adam and not args.optimizer.lower() == "adamw":
        logger.warning(
            f"use_8bit_adam is ignored when optimizer is not set to 'AdamW'. Optimizer was "
            f"set to {args.optimizer.lower()}"
        )

    if args.optimizer.lower() == "adamw":
        if args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
            except ImportError:
                raise ImportError(
                    "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
                )

            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )
        log_host_memory(logger, accelerator, f"Optimizer created ({optimizer_class.__name__})")

    if args.optimizer.lower() == "prodigy":
        try:
            import prodigyopt
        except ImportError:
            raise ImportError("To use Prodigy, please install the prodigyopt library: `pip install prodigyopt`")

        optimizer_class = prodigyopt.Prodigy

        if args.learning_rate <= 0.1:
            logger.warning(
                "Learning rate is too low. When using prodigy, it's generally better to set learning rate around 1.0"
            )

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            beta3=args.prodigy_beta3,
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
        )
        log_host_memory(logger, accelerator, f"Optimizer created ({optimizer_class.__name__})")

    # Dataset and DataLoaders creation:
    train_dataset = DreamBoothDataset(
        instance_data_root=args.instance_data_dir,
        instance_prompt=args.instance_prompt,
        class_prompt=args.class_prompt,
        class_data_root=args.class_data_dir if args.with_prior_preservation else None,
        class_num=args.num_class_images,
        size=args.resolution,
        repeats=args.repeats,
        center_crop=args.center_crop,
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda examples: collate_fn(examples, args.with_prior_preservation),
        num_workers=args.dataloader_num_workers,
    )
    log_host_memory(logger, accelerator, "Dataset and dataloader created")

    prompt_embeds_cache_tensor = None
    prompt_embeds_mask_cache_tensor = None
    prompt_embeds_cache_memmap = None
    prompt_embeds_mask_cache_memmap = None

    def compute_text_embeddings(prompt):
        if text_encoder is None or tokenizer is None:
            raise RuntimeError("Prompt embedding computation was requested on a rank without text encoder/tokenizer.")
        with torch.no_grad():
            prompt_embeds, prompt_embeds_mask = compute_qwen_prompt_embeddings(
                prompt=prompt,
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                device=accelerator.device,
                dtype=weight_dtype,
                max_sequence_length=args.max_sequence_length,
            )
        return prompt_embeds, prompt_embeds_mask

    if use_rank0_only_prompt_cache and train_dataset.custom_instance_prompts:
        os.makedirs(args.output_dir, exist_ok=True)
        if use_existing_prompt_cache:
            if prompt_cache_memmap is not None:
                with open(os.path.join(args.output_dir, "prompt_cache_meta.json"), encoding="utf-8") as cache_meta_file:
                    cache_meta = json.load(cache_meta_file)
                if (
                    cache_meta.get("captions") != train_dataset.custom_instance_prompts
                    or cache_meta.get("model_path") != args.pretrained_model_name_or_path
                    or cache_meta.get("max_sequence_length") != args.max_sequence_length
                    or prompt_cache_memmap[0].shape[:2]
                    != (train_dataset.num_instance_images, args.max_sequence_length)
                ):
                    raise ValueError("Prompt cache does not match this training run. Recompute the prompt cache.")
            logger.info("[RANK %s] Loading existing prompt cache from %s", accelerator.process_index, prompt_cache_file)
        elif accelerator.is_main_process:
            logger.info("[RANK 0] Precomputing prompt embedding cache for %s captions.", train_dataset.num_instance_images)
            cached_prompt_embeds = []
            cached_prompt_embeds_mask = []
            batch_size = max(1, min(32, args.train_batch_size * 8))
            with offload_models(text_encoder, device=accelerator.device, offload=args.offload):
                for start in tqdm(range(0, train_dataset.num_instance_images, batch_size), desc="Caching prompts"):
                    captions = train_dataset.custom_instance_prompts[start : start + batch_size]
                    prompt_embeds, prompt_embeds_mask = compute_text_embeddings(captions)
                    cached_prompt_embeds.append(prompt_embeds.cpu())
                    if prompt_embeds_mask is None:
                        prompt_embeds_mask = torch.ones(
                            prompt_embeds.shape[:2], dtype=torch.long, device=prompt_embeds.device
                        )
                    cached_prompt_embeds_mask.append(prompt_embeds_mask.cpu())
            torch.save(
                {
                    "prompt_embeds": torch.cat(cached_prompt_embeds, dim=0),
                    "prompt_embeds_mask": torch.cat(cached_prompt_embeds_mask, dim=0),
                },
                prompt_cache_file,
            )
            logger.info("[RANK 0] Saved prompt cache to %s", prompt_cache_file)
        accelerator.wait_for_everyone()
        if prompt_cache_memmap is not None or os.path.exists(os.path.join(args.output_dir, "prompt_cache_meta.json")):
            prompt_cache_memmap = load_prompt_cache_memmap(args.output_dir)
            if prompt_cache_memmap is None:
                raise RuntimeError("prompt cache meta file exists but memmap load failed")
            prompt_embeds_cache_memmap, prompt_embeds_mask_cache_memmap = prompt_cache_memmap
            log_host_memory(logger, accelerator, "Prompt cache memmap opened")
        else:
            prompt_cache = torch.load(prompt_cache_file, map_location="cpu", weights_only=True)
            prompt_embeds_cache_tensor = prompt_cache["prompt_embeds"]
            prompt_embeds_mask_cache_tensor = prompt_cache["prompt_embeds_mask"]
            log_host_memory(logger, accelerator, "Prompt cache loaded")
        if accelerator.is_main_process and text_encoder is not None:
            del text_encoder, tokenizer
            text_encoder = None
            tokenizer = None
            free_memory()

    # If no type of tuning is done on the text_encoder and custom instance prompts are NOT
    # provided (i.e. the --instance_prompt is used for all images), we encode the instance prompt once to avoid
    # the redundant encoding.
    if not train_dataset.custom_instance_prompts:
        with offload_models(text_encoder, device=accelerator.device, offload=args.offload):
            instance_prompt_embeds, instance_prompt_embeds_mask = compute_text_embeddings(args.instance_prompt)

    # Handle class prompt for prior-preservation.
    if args.with_prior_preservation:
        with offload_models(text_encoder, device=accelerator.device, offload=args.offload):
            class_prompt_embeds, class_prompt_embeds_mask = compute_text_embeddings(args.class_prompt)

    validation_embeddings = {}
    if args.validation_prompt is not None:
        with offload_models(text_encoder, device=accelerator.device, offload=args.offload):
            (validation_embeddings["prompt_embeds"], validation_embeddings["prompt_embeds_mask"]) = (
                compute_text_embeddings(args.validation_prompt)
            )

    # If custom instance prompts are NOT provided (i.e. the instance prompt is used for all images),
    # pack the statically computed variables appropriately here. This is so that we don't
    # have to pass them to the dataloader.
    if not train_dataset.custom_instance_prompts:
        prompt_embeds = instance_prompt_embeds
        prompt_embeds_mask = instance_prompt_embeds_mask
        if args.with_prior_preservation:
            prompt_embeds, prompt_embeds_mask = concat_prompt_embedding_batches(
                (instance_prompt_embeds, instance_prompt_embeds_mask),
                (class_prompt_embeds, class_prompt_embeds_mask),
            )

    # if cache_latents is set to True, we encode images to latents and store them.
    # Similar to pre-encoding in the case of a single instance prompt, if custom prompts are provided
    # we encode them in advance as well.
    have_prompt_cache = prompt_embeds_cache_tensor is not None or prompt_embeds_cache_memmap is not None
    precompute_latents = args.cache_latents or (
        train_dataset.custom_instance_prompts and not have_prompt_cache
    )
    if precompute_latents:
        if vae is None:
            logger.info("[RANK %s] Loading VAE before prepare for latent precomputation.", accelerator.process_index)
            vae = load_vae_model()
        prompt_embeds_cache = []
        prompt_embeds_mask_cache = []
        latents_cache = []
        for batch in tqdm(train_dataloader, desc="Caching latents"):
            with torch.no_grad():
                if args.cache_latents:
                    with offload_models(vae, device=accelerator.device, offload=args.offload):
                        batch["pixel_values"] = batch["pixel_values"].to(
                            accelerator.device, non_blocking=True, dtype=vae.dtype
                        )
                        latents_cache.append(vae.encode(batch["pixel_values"]).latent_dist)
                if train_dataset.custom_instance_prompts and not have_prompt_cache:
                    with offload_models(text_encoder, device=accelerator.device, offload=args.offload):
                        prompt_embeds, prompt_embeds_mask = compute_text_embeddings(batch["prompts"])
                    prompt_embeds_cache.append(prompt_embeds)
                    prompt_embeds_mask_cache.append(prompt_embeds_mask)

    # move back to cpu before deleting to ensure memory is freed see: https://github.com/huggingface/diffusers/issues/11376#issue-3008144624
    if args.cache_latents:
        vae = vae.to("cpu")
        del vae

    # move back to cpu before deleting to ensure memory is freed see: https://github.com/huggingface/diffusers/issues/11376#issue-3008144624
    if text_encoder is not None or tokenizer is not None:
        del text_encoder, tokenizer
        free_memory()
    log_host_memory(logger, accelerator, "Text components freed before prepare")

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`.
    logger.info(
        "[RANK %s] About to call accelerator.prepare (rank0_only_transformer_loading=%s, meta=%s)",
        accelerator.process_index,
        rank0_only_transformer_loading,
        module_has_meta_tensors(transformer),
    )
    if use_transformer_model_parallel:
        optimizer, train_dataloader, lr_scheduler = accelerator.prepare(optimizer, train_dataloader, lr_scheduler)
    else:
        transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            transformer, optimizer, train_dataloader, lr_scheduler
        )
    logger.info("[RANK %s] accelerator.prepare completed", accelerator.process_index)
    if vae is None:
        logger.info("[RANK %s] Loading VAE after accelerator.prepare.", accelerator.process_index)
        vae = load_vae_model()
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_name = "dreambooth-qwen-image-lora"
        accelerator.init_trackers(tracker_name, config=vars(args))

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            checkpoint_path = os.path.join(args.output_dir, path)
            lora_weights_path = os.path.join(checkpoint_path, "pytorch_lora_weights.safetensors")
            if os.path.exists(lora_weights_path):
                lora_state_dict = QwenImagePipeline.lora_state_dict(checkpoint_path)
                transformer_state_dict = {
                    f"{k.replace('transformer.', '')}": v
                    for k, v in lora_state_dict.items()
                    if k.startswith("transformer.")
                }
                transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
                if accelerator.distributed_type == DistributedType.FSDP:
                    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                    # Adapter tensors in the checkpoint are complete tensors.
                    # All ranks must materialize full parameters before loading
                    # them and write their updated local shards back afterward.
                    load_context = FSDP.summon_full_params(
                        transformer, recurse=True, writeback=True, rank0_only=False
                    )
                else:
                    load_context = nullcontext()
                with load_context:
                    incompatible_keys = set_peft_model_state_dict(
                        unwrap_model(transformer), transformer_state_dict, adapter_name="default"
                    )
                if incompatible_keys is not None:
                    unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                    if unexpected_keys:
                        logger.warning(
                            "Loading adapter weights from checkpoint led to unexpected keys not found in the model: %s",
                            unexpected_keys,
                        )
            else:
                accelerator.load_state(checkpoint_path)
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch

    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()

        for step, batch in enumerate(train_dataloader):
            models_to_accumulate = [transformer]
            prompts = batch["prompts"]

            with accelerator.accumulate(models_to_accumulate):
                # encode batch prompts when custom prompts are provided for each image -
                if train_dataset.custom_instance_prompts:
                    if prompt_embeds_cache_memmap is not None:
                        batch_indices = batch["instance_indices"].cpu().numpy()
                        prompt_embeds = torch.from_numpy(prompt_embeds_cache_memmap[batch_indices]).to(
                            device=accelerator.device, dtype=weight_dtype, non_blocking=True
                        )
                        prompt_embeds_mask = torch.from_numpy(prompt_embeds_mask_cache_memmap[batch_indices].astype(np.int64)).to(
                            device=accelerator.device, non_blocking=True
                        )
                        if prompt_embeds_mask.all():
                            prompt_embeds_mask = None
                    elif prompt_embeds_cache_tensor is not None:
                        batch_indices = batch["instance_indices"].cpu()
                        prompt_embeds = prompt_embeds_cache_tensor[batch_indices].to(
                            device=accelerator.device, dtype=weight_dtype, non_blocking=True
                        )
                        prompt_embeds_mask = prompt_embeds_mask_cache_tensor[batch_indices].to(
                            device=accelerator.device, non_blocking=True
                        )
                        if prompt_embeds_mask.all():
                            prompt_embeds_mask = None
                    else:
                        prompt_embeds = prompt_embeds_cache[step]
                        prompt_embeds_mask = prompt_embeds_mask_cache[step]
                else:
                    # With prior preservation, prompt_embeds already contains [instance, class] embeddings
                    # from the cat above, but collate_fn also doubles the prompts list. Use half the
                    # prompts count to avoid a 2x over-repeat that produces more embeddings than latents.
                    num_repeat_elements = len(prompts) // 2 if args.with_prior_preservation else len(prompts)
                    prompt_embeds = prompt_embeds.repeat_interleave(num_repeat_elements, dim=0)
                    if prompt_embeds_mask is not None:
                        prompt_embeds_mask = prompt_embeds_mask.repeat_interleave(num_repeat_elements, dim=0)
                # Convert images to latent space
                if args.cache_latents:
                    model_input = latents_cache[step].sample()
                else:
                    with offload_models(vae, device=accelerator.device, offload=args.offload):
                        pixel_values = batch["pixel_values"].to(dtype=vae.dtype)
                    model_input = vae.encode(pixel_values).latent_dist.sample()

                model_input = (model_input - latents_mean) * latents_std
                model_input = model_input.to(dtype=weight_dtype)

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(model_input)
                bsz = model_input.shape[0]

                # Sample a random timestep for each image
                # for weighting schemes where we sample timesteps non-uniformly
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=bsz,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)

                # Add noise according to flow matching.
                # zt = (1 - texp) * x + texp * z1
                sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
                noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

                # Predict the noise residual
                img_shapes = [
                    (1, args.resolution // vae_scale_factor // 2, args.resolution // vae_scale_factor // 2)
                ] * bsz
                # transpose the dimensions
                noisy_model_input = noisy_model_input.permute(0, 2, 1, 3, 4)
                packed_noisy_model_input = QwenImagePipeline._pack_latents(
                    noisy_model_input,
                    batch_size=model_input.shape[0],
                    num_channels_latents=model_input.shape[1],
                    height=model_input.shape[3],
                    width=model_input.shape[4],
                )
                model_pred = transformer(
                    hidden_states=packed_noisy_model_input,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_embeds_mask,
                    timestep=timesteps / 1000,
                    img_shapes=img_shapes,
                    return_dict=False,
                )[0]
                model_pred = QwenImagePipeline._unpack_latents(
                    model_pred, args.resolution, args.resolution, vae_scale_factor
                )

                # these weighting schemes use a uniform timestep sampling
                # and instead post-weight the loss
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

                target = noise - model_input
                if args.with_prior_preservation:
                    # Chunk the noise and model_pred into two parts and compute the loss on each part separately.
                    model_pred, model_pred_prior = torch.chunk(model_pred, 2, dim=0)
                    target, target_prior = torch.chunk(target, 2, dim=0)
                    weighting, weighting_prior = torch.chunk(weighting, 2, dim=0)

                    # Compute prior loss
                    prior_loss = torch.mean(
                        (weighting_prior.float() * (model_pred_prior.float() - target_prior.float()) ** 2).reshape(
                            target_prior.shape[0], -1
                        ),
                        1,
                    )
                    prior_loss = prior_loss.mean()

                # Compute regular loss.
                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                    1,
                )
                loss = loss.mean()

                if args.with_prior_preservation:
                    # Add the prior loss to the instance loss.
                    loss = loss + args.prior_loss_weight * prior_loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if global_step % args.checkpointing_steps == 0:
                    # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                    if accelerator.is_main_process and args.checkpoints_total_limit is not None:
                        checkpoints = os.listdir(args.output_dir)
                        checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                        # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                        if len(checkpoints) >= args.checkpoints_total_limit:
                            num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                            removing_checkpoints = checkpoints[0:num_to_remove]

                            logger.info(
                                f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                            )
                            logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                            for removing_checkpoint in removing_checkpoints:
                                removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                shutil.rmtree(removing_checkpoint)

                    accelerator.wait_for_everyone()
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    save_lora_checkpoint(save_path, step=global_step)
                    if accelerator.is_main_process:
                        logger.info(f"Saved LoRA checkpoint to {save_path}")

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        if accelerator.is_main_process:
            if args.validation_prompt is not None and epoch % args.validation_epochs == 0:
                # create pipeline
                pipeline = QwenImagePipeline.from_pretrained(
                    args.pretrained_model_name_or_path,
                    tokenizer=None,
                    text_encoder=None,
                    transformer=accelerator.unwrap_model(transformer),
                    revision=args.revision,
                    variant=args.variant,
                    torch_dtype=weight_dtype,
                )
                images = log_validation(
                    pipeline=pipeline,
                    args=args,
                    accelerator=accelerator,
                    pipeline_args=validation_embeddings,
                    torch_dtype=weight_dtype,
                    epoch=epoch,
                )
                del pipeline
                images = None
                free_memory()

    # Save the lora layers
    accelerator.wait_for_everyone()
    save_lora_checkpoint(args.output_dir, step=global_step)
    if accelerator.is_main_process:
        images = []
        run_validation = (args.validation_prompt and args.num_validation_images > 0) or (args.final_validation_prompt)
        should_run_final_inference = not args.skip_final_inference and run_validation
        if should_run_final_inference:
            # Final inference
            # Load previous pipeline
            pipeline = QwenImagePipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                tokenizer=None,
                text_encoder=None,
                revision=args.revision,
                variant=args.variant,
                torch_dtype=weight_dtype,
            )
            # load attention processors
            pipeline.load_lora_weights(args.output_dir)

            # run inference
            images = log_validation(
                pipeline=pipeline,
                args=args,
                accelerator=accelerator,
                pipeline_args=validation_embeddings,
                epoch=epoch,
                is_final_validation=True,
                torch_dtype=weight_dtype,
            )
            del pipeline
            free_memory()

        validation_prompt = args.validation_prompt if args.validation_prompt else args.final_validation_prompt
        save_model_card(
            (args.hub_model_id or Path(args.output_dir).name) if not args.push_to_hub else repo_id,
            images=images,
            base_model=args.pretrained_model_name_or_path,
            instance_prompt=args.instance_prompt,
            validation_prompt=validation_prompt,
            repo_folder=args.output_dir,
        )

        if args.push_to_hub:
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*"],
            )

        images = None

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
