# GPU validation

## Release configuration

- Seen and zero-shot evaluation: 16,000 image jobs per split.
- Main-model learning rate: `1e-4`, including the correction from historical Qwen `2e-4`.
- Effective training batches: SDXL 32, FLUX 4, Qwen 8.
- Generation uses the original model-specific sampling implementations.

These settings do not change existing checkpoints or establish their correspondence to historical scores.

## Verified checks

Fourteen CPU utility/configuration tests pass, including exact CSV-to-source round trips for both 16k splits, learning rates, effective batches, distributed Qwen launch arguments, fresh-cache model resolution, and scheduler-independent CountGen inputs. Python and shell syntax checks pass.

Model-library imports and the three trainer help commands have passed in development environments. These checks do not establish that a clean installation of the published requirements can complete a GPU workload.

## GPU checks still required

GPU model loading, inference, training forward/backward, memory use, and checkpoint save/resume remain unverified for the portable setup. A one-step inference check would not verify training, full 16k generation, or the paper's evaluation scores. Native FLUX baseline and detector evaluation use separate runtime dependencies.

## Distributed Qwen training

The default Qwen configuration uses two GPU processes. The launcher supports GPUs on one machine or across multiple machines through `NUM_MACHINES`, `MACHINE_RANK`, `MAIN_PROCESS_IP`, and `MAIN_PROCESS_PORT`; `NUM_PROCESSES` is the total process count.

For multiple machines, precompute caption embeddings once in shared `OUTPUT_DIR`, then set `PRECOMPUTE_PROMPTS=0` on each machine. Cache metadata and both embedding arrays must exist before launch.

Each rank loads the complete non-quantized transformer before FSDP sharding. Sufficient GPU memory is therefore required during initialization as well as training. Exact memory requirements and distributed save/resume must be measured on the target hardware.

## Additional paths

- Qwen validation prompts require a positive validation epoch interval; the main launcher disables validation by default.
- FLUX multi-rank checkpoint pruning and FSDP resume need explicit distributed validation. The default FLUX launcher uses one GPU.
- GenEval, CompBench, CountGD, and quality metrics require their own models/backends; some evaluation sources are still forthcoming.
