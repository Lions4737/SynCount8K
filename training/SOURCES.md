# Recovered training source provenance

The primary training filenames now follow the research workspace. `train_sdxl.py`, `train_flux2_klein.py`, and `train_qwen_image.py` remain compatibility entry points; the shell launchers invoke the research filenames directly.

The research workspace was not versioned. SHA-256 identifies the input source, not an upstream Diffusers commit. Unmodified originals and PBS launch files are archived outside the public Git repository. No weights, images, runtime logs, or paper PDF are included.

| Public implementation | Research source | Original SHA-256 | Reviewable patch |
|---|---|---|---|
| `train_text_to_image_lora_sdxl_fixed.py` | `lora/train_text_to_image_lora_sdxl_fixed.py` | `0a778ed73e9948c59e780a70d21254eae0ddc42af2a931bb4a2b0cc70110a93c` | [train_text_to_image_lora_sdxl_fixed.py.patch](patches/train_text_to_image_lora_sdxl_fixed.py.patch) |
| `train_text_to_image_lora_flux2_klein.py` | `lora/train_text_to_image_lora_flux2_klein.py` | `d002697233bc0f618bc81700d124ed3eb8f90cb6b6b8f3285fc5847424072581` | [train_text_to_image_lora_flux2_klein.py.patch](patches/train_text_to_image_lora_flux2_klein.py.patch) |
| `train_dreambooth_lora_qwen_image_multigpu.py` | `lora/train_dreambooth_lora_qwen_image_multigpu.py` | `2bcfd54f4d5a58e371f48da2a75c9e166febb81f6c9e9b991153c6420e6a3a1e` | [train_dreambooth_lora_qwen_image_multigpu.py.patch](patches/train_dreambooth_lora_qwen_image_multigpu.py.patch) |
| `precompute_qwen_prompt_cache.py` | `lora/precompute_qwen_prompt_cache.py` | `769844b83f7b8a508be30fb97d21e6b730800c1b5f412ff2d8eacc16683594c7` | [precompute_qwen_prompt_cache.py.patch](patches/precompute_qwen_prompt_cache.py.patch) |
| `lora_block_filter.py` | `lora/lora_block_filter.py` | `26ec94c472332f9010a5cfe0ca6fc877915b0cebb8cd74e7db1376348850b5aa` | [lora_block_filter.py.patch](patches/lora_block_filter.py.patch) |
| `train_text_to_image_lora.py` | `lora/official_diffusers/train_text_to_image_lora.py` | `3dcc88d582bb9f20d4e72278f0a76749a1190ed43a6521b2cdb297efa512136a` | [official_train_text_to_image_lora.py.patch](patches/official_train_text_to_image_lora.py.patch) |
| `train_text_to_image_lora_sdxl.py` | `lora/official_diffusers/train_text_to_image_lora_sdxl.py` | `1fb2a6c69d20ec243cce733e9f47109220ba826f5c58682308b0b386c3f8fa5c` | [official_train_text_to_image_lora_sdxl.py.patch](patches/official_train_text_to_image_lora_sdxl.py.patch) |
| `train_text_to_image_lora_sdxl.py` | `lora/train_text_to_image_lora_sdxl.py` | `af84b3d8d9cf843827398b94953f5ed929ed1688b432c9c728ca8b01845d867f` | [research_train_text_to_image_lora_sdxl.py.patch](patches/research_train_text_to_image_lora_sdxl.py.patch) |

## Retained changes requiring review

- The primary three trainers retain the previously documented logging opt-out and omission of automatic generated model-card license metadata.
- Qwen prompt-cache preprocessing uses the same imagefolder ordering as training, and checks the cache model/caption/sequence identity.
- Qwen final saving participates on every rank, gathers the FSDP state before adapter extraction, and casts exported tensors rather than the running model. Adapter resume uses a full-parameter context; native FSDP hooks defer to Accelerate.
- FLUX saving gathers from the wrapped model and extracts adapters from the unwrapped model.
- These checkpoint/cache changes alter the original source and have not been validated in an actual multi-GPU run. The patch files expose the exact changes; the archived originals remain available for comparison.
- SD1.4 and the initial Turbo jobs use the recovered `official_diffusers/` trainers. The alternate Turbo `expG` uses the separate original `train_text_to_image_lora_sdxl.py`. These optional copies only normalize `--report_to none` and omit automatic model-card license assignment.

## Launch settings

Main launchers start from `sdxl_lora.pbs`, `flux2_klein_lora.pbs`, and `train_Qwen_Image_gptimage_8k_lora_regular_mgpu.pbs`. The author selected the corrected learning rate for the release: the main three models now launch at `1e-4`, including Qwen (the original Qwen job used `2e-4`). This is an intentional release configuration change; the original source and job hashes/history remain unchanged.

Original batch settings are retained: SDXL per-process batch 8 × accumulation 4 × one process = 32; FLUX 1 × 4 × one process = 4; Qwen 1 × 4 × two processes = 8. The manuscript's batch-size wording still needs to describe these settings. The historical [audit](../PAPER_SETTINGS_AUDIT.md) records the original configurations and must not be read as the current launch-learning-rate choice.

Qwen's launcher supports both a single machine with at least two GPUs and the original two-machine, one-GPU-per-machine layout. For multiple machines, set total `NUM_PROCESSES`, `NUM_MACHINES`, a distinct `MACHINE_RANK`, and shared `MAIN_PROCESS_IP` / `MAIN_PROCESS_PORT` on each machine. The prompt cache must be precomputed once in shared `OUTPUT_DIR` and all machines must launch with `PRECOMPUTE_PROMPTS=0`; the wrapper does not race to create a cache or wait indefinitely for another rank. Its original two-process batch remains 8 in either topology.

The SD1.4 wrapper preserves `sd14_lora_first.pbs`. Turbo has two explicit, differently configured research profiles: `initial` and `expG`. `TURBO_PROFILE` is required so no experiment is silently labeled as the paper result. The initial rank16/10000-step run and the expG rank8/1000-step, LR1e-5, mid-block run do not establish which checkpoint produced the appendix table.
