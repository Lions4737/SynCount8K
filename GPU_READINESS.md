# GPU readiness checks

## Selected release configuration

- Seen and zero-shot evaluation: the original 16,000 image jobs per split, recorded in `evaluation/prompts/index_16k.json` and CSV sheets.
- Main-model learning rate: `1e-4`, including the explicit Qwen correction from historical `2e-4`.
- Original effective training batches retained: SDXL 32, FLUX 4, Qwen 8.
- Original per-model generation code is used. No replacement sampler is introduced.

The release decision does not change existing checkpoints or establish that historical scores were trained with the corrected Qwen learning rate.

## Runtime imports checked in the existing research container

The host frontend has Python 3.9 and no visible GPU. The existing virtual environments were made with Python 3.12 and must be activated **inside** the existing PyTorch SIF, rather than invoked as host Python environments.

The existing SIF starts with Apptainer 1.6.1. All three environments report Python 3.12.3:

| Research environment | Actual PyTorch / CUDA build | Result |
|---|---|---|
| SDXL | `2.6.0a0+df5bbc09d1.nv24.11` / 12.6 | Pipeline, Transformers, Accelerate, PEFT, Datasets, Torchvision imports and trainer `--help` passed. |
| FLUX Diffusers LoRA | Same PyTorch / CUDA build | Same import checks and trainer `--help` passed. |
| Qwen | `2.8.0+cu129` / 12.9 | Same import checks and trainer `--help` passed with the original isolated environment and torch-library path. |

These checks use the existing container/environments. They do not validate a fresh installation of the proposed pip requirements, which substitute PyTorch 2.8.0 for the older SDXL/FLUX container build.

The referenced SDXL, FLUX, and Qwen cached snapshots have their model-index files, safetensor shards and shard-index targets present, with no broken snapshot symlinks found. No model downloads were needed for these checks.

## Miyabi topology

Miyabi-G has one H100 96 GB GPU per node. Qwen's original two-process FSDP training therefore needs two nodes on this system, rather than two GPUs on a single node.

The Qwen launcher now accepts `NUM_MACHINES`, `MACHINE_RANK`, `MAIN_PROCESS_IP`, and `MAIN_PROCESS_PORT`. Use total `NUM_PROCESSES=2`, `NUM_MACHINES=2`, one distinct rank per machine, and shared output/cache files. Caption embeddings must be precomputed once; distributed launches require `PRECOMPUTE_PROMPTS=0` and the cache metadata plus both arrays to exist.

Each Qwen rank loads the complete non-quantized transformer before FSDP sharding. The original large-memory hardware is relevant even during initialization; this is not a claim that the run fits a small GPU. Multi-node command construction is CPU-tested, but actual distributed training/save/resume remains to be tested.

## GPU smoke scope

A separate, bounded scheduler diagnostic uses the original three LoRA generation entry points with existing local snapshots/adapters, the first selected seen prompt, one image, and one inference step. It requires CUDA, records a small CUDA matrix multiplication, and runs each model with a timeout. Offline loading is enforced; results and images stay outside this Git repository.

Until the scheduler diagnostics finish, **GPU model loading and inference are pending**. Even a successful one-step image smoke test would not verify training/backward, FSDP checkpoint save/resume, full 16k generation, or paper counting scores. Native FLUX baseline and detector evaluation have separate dependency/runtime paths and are not covered by this three-model LoRA smoke.

Two bounded jobs were submitted on 2027-01-01 and are waiting for allocation: `4757628.opbs` (one node, ten-minute limit, three original LoRA generators) and `4757633.opbs` (two nodes, three-minute limit, CUDA/NCCL communication only). The second test checks GPU matrix multiplication and an NCCL all-reduce across two distinct hosts; it does not load Qwen or exercise FSDP. Logs and outputs are kept outside this repository under the local `SynCount8K-gpu-validation` directory. Submission is not a successful GPU result.

## CPU contract checks

Eight utility/configuration tests pass, including exact 16k CSV-to-source round trips, main learning rates and retained effective batches, and Qwen two-node argument construction. Original generation entry-point help and source compilation pass without loading models. No Git commit, staging, branch update, or push is required or performed for this validation.

## Remaining non-default paths

- Qwen validation prompts require a positive validation epoch interval; the main launcher disables validation by default.
- FLUX multi-rank checkpoint pruning and FSDP resume retain older research hook paths and need explicit distributed validation. The default FLUX launcher uses one GPU.
- GenEval, CompBench, CountGD, and quality metrics require their own models/backends; CountGD and quality source transfer remains pending.
