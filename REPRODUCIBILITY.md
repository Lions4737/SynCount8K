# Reproducibility notes

The code was recovered from the existing SynCount8K experiment workspace. This preparation removes machine-specific launch requirements and supplies explicit command-line entry points. The exact upstream Diffusers example revision from which each trainer was originally adapted is unknown. The installed Diffusers revisions are recorded in the dependency files.

## Author-selected release training settings

| Setting | SDXL | FLUX.2 Klein Base 9B | Qwen-Image |
|---|---|---|---|
| Model ID | `stabilityai/stable-diffusion-xl-base-1.0` | `black-forest-labs/FLUX.2-klein-base-9B` | `Qwen/Qwen-Image` |
| Trainable weights | UNet attention LoRA | Transformer attention LoRA | Transformer attention LoRA |
| Rank | 16 | 16 | 16 |
| Resolution | 1024 | 1024 | 1024 |
| Batch per process | 8 | 1 | 1 |
| Gradient accumulation | 4 | 4 | 4 |
| Maximum steps | 10,000 | 10,000 | 10,000 |
| Learning rate | `1e-4` | `1e-4` | `1e-4` (corrected release choice) |
| LR scheduler | cosine | constant with warmup | constant |
| Warmup steps | 1,000 | 1,000 | 0 |
| Precision | fp16 | bf16 | bf16 |
| Seed | 42 | 42 | 0 |
| Wrapper processes | 1 | 1 | 2, FSDP |

The author chose to retain the original batches and use the corrected main-model learning rate. Comparison with the supplied manuscript and historical jobs is recorded in [the audit](PAPER_SETTINGS_AUDIT.md). The exact checkpoints used for the reported tables are not established. Text encoders and base model weights remain frozen. SDXL block-selection support is retained from the research implementation; the wrapper selects the default full attention scope. SD1.4 and Turbo have separate explicit research entry points; their historical variants are not silently relabeled as the main models.

The supplied manuscript's Appendix B.2 specifies learning rate `1e-4` and batch size 16. The release now uses `1e-4` for SDXL, FLUX, and Qwen. The historical Qwen jobs used `2e-4`; changing the launcher does not change those existing weights or establish their use in the reported tables. The retained effective global batches are SDXL 32, FLUX 4, and Qwen 8. The manuscript's batch-size description must be updated to distinguish per-device batch, accumulation, and process count.

The original training logs confirm the historical effective batches and Qwen `2e-4` rate; the release rate correction is an explicit author decision. FLUX uses a base-9B model and fused attention/MLP projection adapters that need a more precise description in the paper.

Qwen's original job launched two processes across two nodes. The release wrapper supports multiple GPUs on one node and multiple nodes through `NUM_MACHINES`, `MACHINE_RANK`, `MAIN_PROCESS_IP`, and `MAIN_PROCESS_PORT`. `NUM_PROCESSES` is the total world size. Miyabi-G has one GPU per node, so its two-process launch uses two nodes. For multiple nodes, precompute caption embeddings once in shared `OUTPUT_DIR` and set `PRECOMPUTE_PROMPTS=0` for each machine; the launcher requires the cache metadata and both arrays before distributed startup. This avoids concurrent cache creation.

The original job passed a quantization configuration, but the FSDP trainer disables quantization for that mode; the wrapper follows the non-quantized loading path. It uses memory-mapped per-caption embeddings. Recompute caches after changing the dataset, row order, model, or sequence length. Set `MAX_SEQUENCE_LENGTH` through the wrapper environment so cache preparation and training agree; forwarded arguments that would change shared cache settings are rejected. Each rank loads a full transformer on its GPU before FSDP partitions it, so initial GPU memory remains a constraint.

Qwen's checkpoint resume restores adapter weights and the step number. It does not restore optimizer, scheduler, or random-number-generator state, so it is not an exact continuation of an interrupted run.

The preparation fixes Qwen's final-save rank participation and gathers FSDP state before extracting adapters. It casts exported tensors rather than modifying the running model at checkpoint time. Qwen adapter resume enters a full-parameter FSDP context, and FLUX checkpoint gathering uses the wrapped model. These changes have been reviewed statically; distributed save/load must still be exercised on GPUs. Source-file hashes and modification notes are recorded in [training/SOURCES.md](training/SOURCES.md).

## Environments

The experiment environments used Python 3.12.3. SDXL used Diffusers 0.35.1, Transformers 4.46.2, Accelerate 1.10.1, PEFT 0.17.1, and Datasets 4.2.0. SDXL and FLUX accessed PyTorch from an NVIDIA container via system site packages, so their old virtual environments alone are not complete reproductions.

FLUX used Diffusers commit `ed0711878cfed79aba2e4cf0712b2fcd8bead577`. Qwen used commit `4c77dcdbac6c75c8a1fdfaa1657c70f8930c8f3e` and PyTorch 2.8.0 with CUDA 12.9. The per-model requirements preserve available package versions and pin these Diffusers commits. A portable PyTorch 2.8.0 / Torchvision 0.23.0 pair is proposed for SDXL and FLUX; it has not been checked against the original container runs.

## Generation and evaluation from the original research code

The main generation paths are the original per-model files in `generation/`, with their sampling loops, random-state handling, batches, and default hyperparameters retained. Portable changes expose machine-specific paths and offline loading through environment/configuration helpers. The previously introduced common inference CLI and its new seed schedule have been removed. See [generation provenance](generation/PROVENANCE.json) for the actual source mapping and changes.

No external counting network is added to the LoRA inference method. Steps, guidance, seed handling, model revision, and timing conventions must be selected from the specific original script and recorded with a result; these were not fully specified in the manuscript. Some original entry points default to ablation checkpoints, so explicit model/adapter/manifest paths are required for the main comparison. GenEval and CompBench have their own preserved generation entry points and formats.

The selected evaluation inputs are the original 16,000-row seen manifest and 16,000-row prefix-free zero-shot park/table/street manifest under `generation/prompts/`. Both contain 20 classes × eight counts × 100 image jobs; their exact text, order, labels, and image paths are preserved. [CSV sheets and the manifest index](evaluation/prompts/) record source hashes and distributions. The selected zero-shot file has 2,721 `on the street` rows, differing from the manuscript's `in the street`; no replacement wording is generated. The 1,600-row files remain legacy records, not the selected release evaluation.

GenEval scoring and the CompBench integration/preparation code, original timing drivers, and a legacy YOLOv8 evaluator are included. Model assets and original detector environments remain external dependencies. The author confirmed that CountGD at threshold 0.40, YOLOv11 comparison, GPT-5.2 judging, and quality metrics are on another PC and pending transfer; no newly invented replacement scorer is supplied. Full evaluation coverage and the exact Table 1 result mapping remain unresolved.

The historical [paper settings audit](PAPER_SETTINGS_AUDIT.md) examined commit `9bec182`, which still had the common CLI and no benchmark scorers. Read its concrete numerical/protocol findings together with the current evaluation inventory rather than treating that old inventory as the current file list.

## Validation boundary

The preparation provides CPU tests for the exact 16k prompt sheets, selected launch settings, and dataset validation, plus Python and shell syntax checks. Dataset structure is checked against the existing 8,000-image folder. Imports and all three trainer help commands pass in the existing research container. See [GPU readiness checks](GPU_READINESS.md) for the bounded diagnostics and their status. Training, fresh dependency installation, distributed save/resume, and regenerated counting scores remain separate requirements before declaring a reproducible release.
