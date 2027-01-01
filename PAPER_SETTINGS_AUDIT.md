# Paper settings audit

## Result

**Inventory update:** this audit describes code at `9bec182`. The subsequent release preparation restores original per-model generation entry points, removes the common inference CLI, and includes original GenEval, CompBench, and timing sources. CountGD and quality sources are confirmed to be on the author's other PC and pending transfer. The numerical training and prompt discrepancies below remain unresolved. See [the current review list](REVIEW_ISSUES_JA.md) and evaluation subdirectories for current coverage.

**Author decisions after that audit:** use 16,000 original image jobs each for seen and zero-shot evaluation, retain the original effective training batches 32/4/8, and use learning rate `1e-4` for the three main release launchers. Qwen's launcher is corrected from historical `2e-4`; existing historical checkpoints are not thereby changed. The tables below are the audit's historical observations, not the current selected launcher values. The selected 16k prompt sheets and exact source hashes are in [evaluation/prompts/](evaluation/prompts/).

**The current release is not yet verified to match the supplied manuscript.** The audit found substantive training and zero-shot prompt differences. Original experiment settings and prompt records have been preserved so that the differences can be reconciled with the checkpoints and reported scores.

The reference is the user-supplied 15-page manuscript, especially Sections 2, 3.1–3.4 and Appendices B.2–B.5 and C. The code inspected was commit `9bec182`, before this audit's documentation changes. This report distinguishes explicit disagreements, unspecified settings, and evaluation code not included in the release. It does not establish which checkpoints produced Table 1.

Reference PDF SHA-256: `78c7fea04fdbee8ea2233e1fb7cd82ca48c047929f7231ed79473a57d131635d`. The PDF itself is not included in the release.

## Training differences

Appendix B.2 (p.6, manuscript lines 419–424) specifies rank 16, AdamW, learning rate `1e-4`, 10,000 steps, and batch size 16 for the main models. The manuscript does not define whether its batch size is per device or effective across gradient accumulation and processes.

| Setting | Manuscript | SDXL wrapper | FLUX wrapper | Qwen wrapper |
|---|---|---|---|---|
| Learning rate | `1e-4` | `1e-4` | `1e-4` | **`2e-4`** |
| Batch per process | Batch size 16; scope unspecified | 8 | 1 | 1 |
| Gradient accumulation | Unspecified | 4 | 4 | 4 |
| Processes by default | Unspecified | 1 | 1 | 2 |
| Effective global batch | 16 if this is what B.2 means | **32** | **4** | **8** |
| Rank | 16 | 16 | 16 | 16 |
| Optimizer steps | 10,000 | 10,000 | 10,000 | 10,000 |

Effective batch is `batch per process × accumulation × processes`. The per-process values also do not equal the manuscript's 16, so the batch-size wording must be resolved rather than treating the discrepancy as a documented convention.

Wrapper evidence: [SDXL](scripts/train_sdxl.sh), [FLUX](scripts/train_flux2_klein.sh), and [Qwen](scripts/train_qwen_image.sh).

The original research jobs and actual training logs corroborate these defaults:

| Research log basename | Observed settings |
|---|---|
| SDXL `run_1279118.opbs.log`, lines 33–36 | Per-device batch 8, total batch 32, accumulation 4, 10,000 steps |
| FLUX `run_2088817.opbs.log`, lines 43–46 | Per-device batch 1, total batch 4, accumulation 4, 10,000 steps |
| Qwen `train_Qwen_Image_gptimage_8k_lora_regular_mgpu_2103389.opbs.log`, lines 184 and 576–579 | LR `2e-4`, per-device batch 1, total batch 8, accumulation 4, 10,000 steps |
| Qwen regular runs `2104179` and `2107459`, lines 28 and 420–423 | Same LR, batch, accumulation, and steps |

These logs are research-workspace evidence, not files shipped in this release. Their output directories correspond to the candidate weight locations. This still does not prove their relationship to every number in Table 1. Changing the public wrapper values alone would create a different training run, not establish reproduction of the existing weights.

### FLUX model and LoRA scope

The release explicitly selects `black-forest-labs/FLUX.2-klein-base-9B`. Appendix B.4 (p.7, line 463) names FLUX.2 [klein] 9B without distinguishing the base and distilled variants. The exact model ID should be documented in the paper/protocol.

The FLUX trainer targets the usual attention projections and the single-stream fused projections `to_qkv_mlp_proj` and `single_transformer_blocks.*.attn.to_out`. In the research runtime, these combine QKV and MLP input, and attention and MLP output, respectively. The LoRA therefore updates fused projections that include an MLP component. This needs a more precise explanation than a strict reading of the paper's attention-only wording. Removing these targets would alter the trained architecture and compatibility with the existing adapter. See [the FLUX trainer](training/train_flux2_klein.py).

## Evaluation prompt differences

Appendix B.3 (p.6, lines 428–450) describes:

- Seen: `a photo of {number} {class}`, with optional `on the grass`, `on the ground`, or `on the road`.
- Zero-shot: `{number} {class}`, with optional `in the street`, `on the table`, or `in the park`.

| Manifest | Rows | Finding |
|---|---:|---|
| `seen.json` | 1,600 | Seen prefix, categories, count range, and background vocabulary agree with B.3. |
| `unseen.json` | 1,600 | **All rows retain `a photo of` and use seen backgrounds.** This legacy manifest uses unseen categories but does not implement the manuscript's zero-shot wording. |
| `unseen_context.json` | 1,600 | Prefix-free and uses unseen backgrounds, but **280 rows say `on the street` rather than B.3's `in the street`**. |

All three contain 20 classes × eight counts × ten rows. The backgrounds are absent in 784 rows and present in 816 (51%), which is compatible with sampling at probability 0.5. Seen background counts are grass 262, ground 274, and road 280. The context variant maps them to park 262, table 274, and street 280.

The manifests are image-job lists with ten rows per class/count cell, not 1,600 independent templates to each expand tenfold. The generation CLI's default `--samples 1` produces 1,600 images. Adding `--samples 10` produces 16,000. The paper's phrase “10 images for each prompt” should be made precise about this unit: the manifests have 558 distinct caption strings because backgrounds vary between rows.

No original prompt records were modified by this audit. A manuscript-conforming replacement would be a new protocol variant until the Table 1 source manifests are identified and the results checked.

## Evaluation and result provenance gaps

- Section 3.4 specifies CountGD with threshold 0.40 and image-averaged accuracy/MAE. The release currently supplies image generation, not this scorer.
- Appendix B.5 specifies the official T2I-CompBench++ detection/count score and Single/Multi aggregation. Its evaluator and output adapter are not included.
- GenEval, GPT-5.2 pairwise quality judgments, and the Appendix I quality metrics are not implemented in this release.
- The CLI's `images.jsonl` field `seconds` includes generation and image-file saving. It has no explicit benchmark warmup/synchronization protocol and must not be used as Table 1 inference latency.
- Local generation records include SDXL zero-shot timing CSVs with 16,000 rows, FLUX CSVs with 1,600 rows, and Qwen checkpoint-10,000 records using grass backgrounds. These do not establish one common Table 1 evaluation protocol.
- Existing timing averages do not uniformly reproduce the table: one SDXL base log averages about 3.115 seconds, while one SDXL LoRA log averages about 5.314 seconds, compared with Table 1's 3.1 and 5.1. These observations are not a substitute for identifying the exact source logs and rerunning the benchmark.

The manuscript's Section C.6 plans to release training and evaluation code openly. The current GitHub preparation is the training/general-generation subset of that plan, not the complete evaluation release.

## Confirmed matches

| Item | Check |
|---|---|
| Dataset | 8,000 images; 20 classes × counts 2–9 × 50 images; caption/path/count labels agree. |
| Image size | All 8,000 PNG headers are 1024 × 1024. |
| Public annotations draft | All source filenames, captions, and counts preserved; singular class mapping agrees with Appendix C.2. |
| LoRA rank and main-run step count | Rank 16 and 10,000 optimizer steps in all three wrappers. |
| Optimizer | AdamW in all three wrapper configurations. |
| Frozen components | Base weights, VAE, and text encoders frozen; adapters are optimized. |
| Native objectives | SDXL epsilon noise prediction/MSE; FLUX and Qwen flow matching. |
| Inference method | Base diffusion pipeline plus optional LoRA, without an added counting network or count optimization loop. |

The retained dataset has scene descriptions in 3,876 captions (48.45%). The manuscript's probability of 0.5 applies to candidate generation before manual filtering and balancing, so this retained proportion is not itself a settings contradiction.

## Settings the manuscript does not specify

Schedulers, warmup, seeds, precision, LoRA alpha, Adam betas, weight decay, detailed augmentation, inference steps, guidance, sequence length, and an exact package lock are not specified in the inspected sections. The release defaults for them come from research code and environment metadata. They should be recorded as additional reproducibility details rather than called manuscript-matching defaults. GPU model is given in the manuscript; an explicit device/process count is not.

## Required resolution before claiming paper parity

1. Identify the exact checkpoints, generation manifests, counting results, and timing logs used in the reported tables.
2. Reconcile the manuscript's learning rate and batch-size definition with the actual training runs. Decide whether the manuscript needs correction or a separate explicitly named manuscript-parameter training profile is wanted.
3. Confirm the exact FLUX model and explain its fused attention/MLP LoRA projections.
4. Resolve the zero-shot caption/background differences against the source results; do not relabel an altered manifest as the already reported experiment.
5. Add the required counting/benchmark evaluation entry points and verify generated scores and latency on the intended GPU environment.

This audit used source inspection, captured wrapper command lines without running ML dependencies, prompt statistics, all-image header validation, public-annotation comparison, and research-log inspection. GPU training, model loading, distributed execution, and score regeneration were not performed.

The 13 CPU utility tests, Python compilation, shell syntax checks, and three-model generation dry-runs passed. The dry-runs each planned 1,600 seen-image jobs with the default sample count. Original prompt-manifest SHA-256 values were checked before and after the audit and were unchanged.
