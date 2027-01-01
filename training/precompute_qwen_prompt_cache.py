#!/usr/bin/env python
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import Qwen2Tokenizer
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

QWEN_PROMPT_TEMPLATE_ENCODE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
QWEN_PROMPT_TEMPLATE_ENCODE_START_IDX = 34
QWEN_TOKENIZER_MAX_LENGTH = 1024


def extract_masked_hidden(hidden_states: torch.Tensor, mask: torch.Tensor):
    bool_mask = mask.bool()
    valid_lengths = bool_mask.sum(dim=1)
    selected = hidden_states[bool_mask]
    return torch.split(selected, valid_lengths.tolist(), dim=0)


def compute_qwen_prompt_embeddings(prompt, tokenizer, text_encoder, device, dtype, max_sequence_length):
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

    return prompt_embeds.to(dtype=dtype), prompt_embeds_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--caption_column", default="text")
    parser.add_argument("--fallback_prompt", default="a photo")
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    # Match the trainer's imagefolder row order rather than assuming that the
    # raw metadata order is also the order produced by datasets.
    metadata_path = Path(args.dataset_dir) / "metadata.jsonl"
    if not metadata_path.is_file():
        raise ValueError(f"Missing metadata.jsonl: {metadata_path}")
    train_split = load_dataset("imagefolder", data_dir=args.dataset_dir)["train"]
    if args.caption_column not in train_split.column_names:
        raise ValueError(f"Missing caption column: {args.caption_column}")
    captions = [caption or args.fallback_prompt for caption in train_split[args.caption_column]]
    if not captions or any(not isinstance(caption, str) for caption in captions):
        raise ValueError("Expected a nonempty dataset with string captions.")
    if args.batch_size < 1 or args.max_sequence_length < 1:
        raise ValueError("batch_size and max_sequence_length must be positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_path, subfolder="tokenizer")
    text_encoder_config = Qwen2_5_VLTextConfig.from_pretrained(args.model_path, subfolder="text_encoder")
    text_encoder = Qwen2_5_VLTextModel.from_pretrained(
        args.model_path,
        subfolder="text_encoder",
        config=text_encoder_config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    text_encoder.to(device=device, dtype=dtype)
    text_encoder.eval()

    output_dir = args.output_dir or os.path.dirname(args.output_file)
    os.makedirs(output_dir, exist_ok=True)
    embed_path = os.path.join(output_dir, "prompt_embeds.npy")
    mask_path = os.path.join(output_dir, "prompt_embeds_mask.npy")
    meta_path = os.path.join(output_dir, "prompt_cache_meta.json")

    embed_mmap = None
    mask_mmap = None
    written = 0
    with torch.no_grad():
        for start in tqdm(range(0, len(captions), args.batch_size), desc="Precomputing prompt cache"):
            batch = captions[start : start + args.batch_size]
            prompt_embeds, prompt_embeds_mask = compute_qwen_prompt_embeddings(
                batch, tokenizer, text_encoder, device, dtype, args.max_sequence_length
            )
            prompt_embeds_np = prompt_embeds.cpu().to(dtype=torch.float16).numpy()
            prompt_embeds_mask_np = prompt_embeds_mask.cpu().numpy().astype(np.uint8, copy=False)

            if embed_mmap is None:
                embed_mmap = np.lib.format.open_memmap(
                    embed_path,
                    mode="w+",
                    dtype=np.float16,
                    shape=(len(captions), prompt_embeds_np.shape[1], prompt_embeds_np.shape[2]),
                )
                mask_mmap = np.lib.format.open_memmap(
                    mask_path,
                    mode="w+",
                    dtype=np.uint8,
                    shape=(len(captions), prompt_embeds_mask_np.shape[1]),
                )

            end = written + prompt_embeds_np.shape[0]
            embed_mmap[written:end] = prompt_embeds_np
            mask_mmap[written:end] = prompt_embeds_mask_np
            written = end

    embed_mmap.flush()
    mask_mmap.flush()
    with open(meta_path, "w") as f:
        json.dump(
            {
                "num_examples": len(captions),
                "captions": captions,
                "model_path": args.model_path,
                "max_sequence_length": args.max_sequence_length,
                "embed_dtype": "float16",
                "mask_dtype": "uint8",
                "embed_path": embed_path,
                "mask_path": mask_path,
            },
            f,
        )


if __name__ == "__main__":
    main()
